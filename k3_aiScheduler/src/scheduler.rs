//! K3 AI 计算图调度器。`run_graph` 注册图，`dispatch_ready` 按执行路径发布节点：
//! - KernelScheduled：内核 worker 取出节点，在队列锁外调用 `k3_run_kernel`。
//! - DirectInline：用户执行器按 PID 领取节点并回报，内核只负责调度。
//!
//! 两条路径成功后都通过 `complete_task` 推进依赖并派发后继。不同节点并行
//! 执行时的输入输出不冲突，由用户态 lowering 保证。
//!
//! JOBS 串行化图注册、发布、回报校验与取消。需要同时持锁时先锁 JOBS，再锁
//! DIRECT_SCHEDULER。持调度锁时不获取图状态锁；推进依赖、唤醒和执行均在锁外。

use crate::{K3SchedulerOps, kd_kring::TaskLink};
use alloc::{boxed::Box, collections::VecDeque, sync::Arc, vec, vec::Vec};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use k3_aiUabi::error::SchedulerErr;
use k3_aiUabi::{AiExecPath, AiGraphNode, AiTargetHint};
use k3_kernel_backend::k3_run_kernel;
use log::error;
use ov_channels::{Message, Sender};
use spin::Mutex;

/// ov-channels has one write cursor, not a multi-producer reservation.
/// All jobs targeting the same completion ring must share this gate.
pub type CompletionGate = Arc<Mutex<()>>;

/// 内核 worker 数；不限制 DirectInline 用户执行器数量。
pub const WORKER_COUNT: usize = 4;

/// DirectInline 节点的默认超时（2 秒）。超时后整张图按失败结束。
pub const DIRECT_INLINE_TIMEOUT_NS: u64 = 2_000_000_000;

// StarryOS maps public S13 to these internal selectors before calling take.
const FCFS_X100: u32 = 14;
const FCFS_GENERIC: u32 = 15;
const FCFS_A100: u32 = 16;

// ── 图和任务 ────────────────────────────────────────────────────

/// 一张图执行期间的共享状态，所有 worker 通过 `GraphJob::state` 竞争它。
struct GraphState {
    /// `remaining[node_id]`：该节点还有多少未满足的前驱。
    remaining: Vec<usize>,
    // XOR of unfinished predecessor IDs. At 2 -> 1 this names the last one.
    pending_xor: Vec<u32>,
    /// 已完成节点数。
    done: usize,
    /// completion 是否已经回写过（保证只回写一次）。
    notified: bool,
}

/// 一张图的执行上下文，被多个 worker 共享。
struct GraphJob {
    // Assigned under JOBS at admission; survives gaps with no ready nodes.
    submit_seq: usize,
    /// 用户态提交时携带的 token，completion 时原样带回。
    user_token: u32,
    /// 提交该图的进程 pid（DirectInline 派发与回报按 pid 归属）。
    pid: u32,
    /// 按 node id 索引的节点副本；`None` 表示该 id 没有节点（正常不会出现）。
    nodes: Vec<Option<AiGraphNode>>,
    /// `succ[node_id]`：该节点的后继节点。
    succ: Vec<Vec<u32>>,
    /// 每个节点的执行路径（按 node id 索引）。
    exec_paths: Vec<AiExecPath>,
    /// 每个节点的关键路径长度（节点数），越大越优先派发。
    priority: Vec<u32>,
    // Advisory only. Queue selection must never acquire the graph state lock.
    unlocks: Box<[AtomicUsize]>,
    /// 运行期状态。
    state: Mutex<GraphState>,
    /// completion 发送器，发出后置空，避免重复通知。
    complete_sender: Mutex<Option<Sender<'static>>>,
    completion_gate: CompletionGate,
    // Drop after sender and after the last queued/running worker releases its Arc.
    _resources: Box<dyn Send + Sync>,
}

/// 已就绪、等待内核 worker 执行的节点。
struct KernelTask {
    job: Arc<GraphJob>,
    node_id: u32,
    /// 关键路径长度（越大越先执行）。
    priority: u32,
}

/// 一个已就绪、等待用户态执行线程来取的 DirectInline 节点。
struct DirectTask {
    job: Arc<GraphJob>,
    node_id: u32,
    /// 与 KernelTask 一样缓存排序键；选核提示也在扫描就绪队列时频繁读取。
    priority: u32,
    target: AiTargetHint,
    /// 该节点允许的最晚完成时刻（单调纳秒；0 表示不设超时）。
    deadline_ns: u64,
}

/// 用户执行器的领取凭据。资源由注册表保活，不再持有图的强引用。
struct InFlight {
    pid: u32,
    user_token: u32,
    node_id: u32,
    deadline_ns: u64,
}

// ── 调度器状态 ────────────────────────────────────────────────────

struct KernelScheduler {
    ready: Mutex<Vec<KernelTask>>,
    // 仅用于估计并行需求，不参与正确性判断。
    waiting_workers: AtomicUsize,
    workers_started: AtomicBool,
}

/// 一把锁保护三张表，出队、计数更新和登记领取凭据不可分割。
struct DirectScheduler {
    /// 就绪队列的图级索引，仅包含尚有节点可领取的图。
    jobs: Vec<DirectJobStatus>,
    /// 按实际入队顺序排列，允许不同进程和图交错。
    ready: Vec<DirectTask>,
    /// 已领取但尚未回报的凭据。
    inflight: Vec<InFlight>,
}

/// 每个 (pid, token) 一条记录。重新就绪时从 GraphJob 恢复原提交序号。
struct DirectJobStatus {
    /// 图注册时分配的序号，越小越早。
    submit_seq: usize,
    /// 提交图的进程。
    pid: u32,
    /// 进程内的图标识。
    token: u32,
    /// 尚未领取的节点总数，不含在飞节点。
    ready: usize,
    /// 就绪节点中偏好 X100 的数量。
    x100: usize,
    /// 就绪节点中偏好 A100 的数量，其余非两类偏好的节点可通用。
    a100: usize,
}

// ── 全局对象 ────────────────────────────────────────────────────

/// 正在执行中的图：`(pid, user_token, job)`，供用户态回报完成时按 token 找回 job。
static JOBS: Mutex<Vec<(u32, u32, Arc<GraphJob>)>> = Mutex::new(Vec::new());

/// 启动 worker 用的平台操作对象（在第一次提交时保存，worker 用它的等待/唤醒接口）。
static SCHED_OPS: Mutex<Option<Arc<dyn K3SchedulerOps>>> = Mutex::new(None);

static KERNEL_SCHEDULER: KernelScheduler = KernelScheduler::new();
static DIRECT_SCHEDULER: Mutex<DirectScheduler> = Mutex::new(DirectScheduler::new());

// ── DAG 拓扑、依赖与完成通知 ────────────────────────────────────────────────────

/// 计算每个节点的关键路径长度（从该节点到任一 sink 的最长路径，按节点数计）。
///
/// `priority[node] = 1 + max(priority[succ])`，sink 为 1。用 Kahn 拓扑序反向 DP；
/// 有环则返回 InvalidGraph。
fn compute_priority(succ: &[Vec<u32>]) -> Result<Vec<u32>, SchedulerErr> {
    let n = succ.len();
    let mut indegree = vec![0usize; n];
    for edges in succ {
        for &to in edges {
            let to = to as usize;
            if to >= n {
                return Err(SchedulerErr::InvalidGraph);
            }
            indegree[to] += 1;
        }
    }

    let mut queue: VecDeque<usize> = indegree
        .iter()
        .enumerate()
        .filter(|(_, degree)| **degree == 0)
        .map(|(node, _)| node)
        .collect();
    let mut order = Vec::with_capacity(n);
    while let Some(node) = queue.pop_front() {
        order.push(node);
        for &to in &succ[node] {
            let to = to as usize;
            indegree[to] -= 1;
            if indegree[to] == 0 {
                queue.push_back(to);
            }
        }
    }
    if order.len() != n {
        return Err(SchedulerErr::InvalidGraph);
    }

    let mut priority = vec![0u32; n];
    for &node in order.iter().rev() {
        let mut depth = 1u32;
        for &to in &succ[node] {
            depth = depth.max(priority[to as usize].saturating_add(1));
        }
        priority[node] = depth;
    }
    Ok(priority)
}

/// 对一批就绪节点排序：关键路径长度大的优先；同长度按后继数、node_id。
fn order_ready(job: &GraphJob, mut ready: Vec<u32>) -> Vec<u32> {
    ready.sort_by(|&a, &b| {
        let pa = job.priority.get(a as usize).copied().unwrap_or(0);
        let pb = job.priority.get(b as usize).copied().unwrap_or(0);
        let sa = job.succ.get(a as usize).map_or(0, |s| s.len());
        let sb = job.succ.get(b as usize).map_or(0, |s| s.len());
        pb.cmp(&pa).then(sb.cmp(&sa)).then(a.cmp(&b))
    });
    ready
}

/// 初始 ready 集合：所有入度为 0 的节点。
fn initial_ready(indegree: &[usize]) -> Vec<u32> {
    indegree
        .iter()
        .enumerate()
        .filter(|(_, degree)| **degree == 0)
        .map(|(node_id, _)| node_id as u32)
        .collect()
}

/// O(V+E) once. Each successor contributes once, initially or on 2 -> 1.
fn unlock_index(succ: &[Vec<u32>], indegree: &[usize]) -> (Vec<u32>, Box<[AtomicUsize]>) {
    let mut pending = vec![0; succ.len()];
    let gains: Box<[AtomicUsize]> = (0..succ.len()).map(|_| AtomicUsize::new(0)).collect();
    for (from, edges) in succ.iter().enumerate() {
        for &to in edges {
            pending[to as usize] ^= from as u32;
            if indegree[to as usize] == 1 {
                gains[from].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    (pending, gains)
}

// When there are fewer ready nodes than consumers, expose more parallelism.
// Otherwise protect the longest remaining chain. Ties use the queue index.
fn rank(depth: u32, gain: usize, scarce: bool) -> (usize, usize) {
    if scarce {
        (gain, depth as usize)
    } else {
        (depth as usize, gain)
    }
}

impl GraphJob {
    /// 回写 completion；重复调用只会生效一次。
    fn notify(&self, state: &mut GraphState, success: bool) {
        if state.notified {
            return;
        }
        state.notified = true;

        let Some(sender) = self.complete_sender.lock().take() else {
            return;
        };
        // completion 携带 token + status：status 0 成功，非 0 失败。
        let mut payload = [0u8; 8];
        payload[0..4].copy_from_slice(&self.user_token.to_le_bytes());
        payload[4..8].copy_from_slice(&if success { 0u32 } else { 1u32 }.to_le_bytes());
        let message = Message::data(&payload);
        let result = {
            let _producer = self.completion_gate.lock();
            sender.try_send(&message)
        };
        if result.is_err() {
            error!("Can't notificate caller! token={}", self.user_token);
        } else if !success || !cfg!(feature = "bench-quiet") {
            error!(
                "task completed, token={}, success={}",
                self.user_token, success
            );
        }
    }

    /// 节点成功完成：推进后继节点的依赖计数，返回新就绪的后继节点。
    ///
    /// 全部节点完成时会在这里回写 completion。
    fn complete_node(&self, node_id: u32) -> Vec<u32> {
        let mut state = self.state.lock();
        state.done += 1;

        let mut newly_ready = Vec::new();
        for &next in &self.succ[node_id as usize] {
            let i = next as usize;
            state.pending_xor[i] ^= node_id;
            state.remaining[i] -= 1;
            match state.remaining[i] {
                0 => newly_ready.push(next),
                1 => {
                    let last = state.pending_xor[i] as usize;
                    self.unlocks[last].fetch_add(1, Ordering::Relaxed);
                }
                _ => {}
            }
        }

        if state.done == self.nodes.len() {
            self.notify(&mut state, true);
        }

        newly_ready
    }

    /// 节点/图失败：立即回写一次失败的 completion。
    fn fail(&self) {
        let mut state = self.state.lock();
        self.notify(&mut state, false);
    }

    /// 这张图是否已经回写过 completion。
    fn is_notified(&self) -> bool {
        self.state.lock().notified
    }
}

// ── 图注册、派发与完成 ────────────────────────────────────────────────────

/// 取当前保存的平台操作对象。
fn current_ops() -> Option<Arc<dyn K3SchedulerOps>> {
    SCHED_OPS.lock().clone()
}

/// 内核提交入口：把一张图拆成节点级任务，投递到全局 ready 队列。
///
/// `'k_graph'` 为内核 vdso 里的图数据；这里只使用已经内核私有化的 `TaskLink`。
pub fn run_graph(
    user_token: u32,
    caller: Box<dyn K3SchedulerOps>,
    complete_sender: Sender<'static>,
    completion_gate: CompletionGate,
    tasklink: TaskLink,
    resources: Box<dyn Send + Sync>,
) -> Result<(), SchedulerErr> {
    let ops: Arc<dyn K3SchedulerOps> = Arc::from(caller);
    KERNEL_SCHEDULER.ensure_workers(&ops);

    let node_count = tasklink.ordered_nodes.len();
    let mut nodes: Vec<Option<AiGraphNode>> = vec![None; node_count];
    let mut exec_paths = vec![AiExecPath::KERNEL_SCHEDULED; node_count];
    for node in tasklink.iter() {
        let id = node.node_id as usize;
        if id >= node_count {
            return Err(SchedulerErr::InvalidGraph);
        }
        if !node.desc.exec_path.is_known() {
            return Err(SchedulerErr::InvalidGraph);
        }
        nodes[id] = Some(*node);
        exec_paths[id] = node.desc.exec_path;
    }

    let priority = compute_priority(&tasklink.succ)?;
    let (pending_xor, unlocks) = unlock_index(&tasklink.succ, &tasklink.indegree);
    let mut job = Arc::new(GraphJob {
        submit_seq: 0,
        user_token,
        pid: tasklink.pid,
        nodes,
        succ: tasklink.succ.clone(),
        exec_paths,
        priority,
        unlocks,
        state: Mutex::new(GraphState {
            remaining: tasklink.indegree.clone(),
            pending_xor,
            done: 0,
            notified: false,
        }),
        complete_sender: Mutex::new(Some(complete_sender)),
        completion_gate,
        _resources: resources,
    });

    // 空图：直接回写完成，不需要 worker。
    if node_count == 0 {
        let mut state = job.state.lock();
        job.notify(&mut state, true);
        return Ok(());
    }

    // 注册到 JOBS，供用户态执行线程按 token 回报完成。
    {
        let mut jobs = JOBS.lock();
        // 同一进程的 token 可复用：先清掉同 key 且已经结束（已通知）的旧 job；
        // 若还有未结束的同 key job，则拒绝重复提交，避免完成回报串到旧 job。
        jobs.retain(|(p, t, old_job)| {
            !(*p == job.pid && *t == job.user_token) || !old_job.is_notified()
        });
        if jobs
            .iter()
            .any(|(p, t, _)| *p == job.pid && *t == job.user_token)
        {
            return Err(SchedulerErr::InvalidGraph);
        }
        static NEXT_SUBMIT: AtomicUsize = AtomicUsize::new(0);
        Arc::get_mut(&mut job).unwrap().submit_seq = NEXT_SUBMIT.fetch_add(1, Ordering::Relaxed);
        jobs.push((job.pid, job.user_token, job.clone()));
    }

    // 把所有入度为 0 的节点按执行路径派发。
    dispatch_ready(&job, initial_ready(&tasklink.indegree));

    Ok(())
}

/// 按执行路径派发就绪节点：KernelScheduled 进内核 worker 队列，DirectInline 进用户执行队列。
fn dispatch_ready(job: &Arc<GraphJob>, ready: Vec<u32>) {
    if ready.is_empty() {
        return;
    }
    // Serialize publication with teardown. A worker may finish after cancellation.
    let jobs = JOBS.lock();
    if !jobs.iter().any(|(_, _, current)| Arc::ptr_eq(current, job)) || job.is_notified() {
        return;
    }
    // DirectInline 节点从派发时刻开始计时；没有时钟就退化成不设超时。
    let deadline_ns = current_ops()
        .map(|ops| ops.now_ns().saturating_add(DIRECT_INLINE_TIMEOUT_NS))
        .unwrap_or(0);
    let mut kernel = false;
    let mut direct = false;
    for node_id in order_ready(job, ready) {
        let path = job.exec_paths[node_id as usize];
        if path == AiExecPath::DIRECT_INLINE {
            direct = true;
            DIRECT_SCHEDULER.lock().enqueue(job, node_id, deadline_ns);
        } else {
            kernel = true;
            KERNEL_SCHEDULER.enqueue(job, node_id);
        }
    }
    drop(jobs);
    if let Some(ops) = current_ops() {
        ops.notify_ready(kernel, direct);
    }
}

/// 图结束后从注册表移除（按 Arc 身份，避免误删同 token 的新图）。
fn unregister_job(job: &Arc<GraphJob>) {
    let mut jobs = JOBS.lock();
    jobs.retain(|(_, _, entry)| !Arc::ptr_eq(entry, job));
}

/// 按 `(pid, token)` 查找进行中的图。
#[cfg(test)]
fn find_job(pid: u32, user_token: u32) -> Option<Arc<GraphJob>> {
    JOBS.lock()
        .iter()
        .find(|(p, t, _)| *p == pid && *t == user_token)
        .map(|(_, _, job)| job.clone())
}

fn complete_task(job: &Arc<GraphJob>, node_id: u32) {
    let newly_ready = job.complete_node(node_id);
    dispatch_ready(job, newly_ready);
    if job.is_notified() {
        unregister_job(job);
    }
}

// ── KernelScheduled：领取、等待与内核执行 ────────────────────────────────────────────────────

pub fn worker(worker_id: usize) {
    KERNEL_SCHEDULER.worker(worker_id);
}

impl KernelScheduler {
    const fn new() -> Self {
        Self {
            ready: Mutex::new(Vec::new()),
            waiting_workers: AtomicUsize::new(0),
            workers_started: AtomicBool::new(false),
        }
    }

    fn enqueue(&self, job: &Arc<GraphJob>, node_id: u32) {
        self.ready.lock().push(KernelTask {
            job: job.clone(),
            node_id,
            priority: job.priority[node_id as usize],
        });
    }

    fn cancel_job(&self, job: &Arc<GraphJob>) {
        self.ready
            .lock()
            .retain(|task| !Arc::ptr_eq(&task.job, job));
    }

    /// 启动调度 worker（只启动一次）。
    fn ensure_workers(&self, ops: &Arc<dyn K3SchedulerOps>) {
        if self.workers_started.swap(true, Ordering::AcqRel) {
            return;
        }
        *SCHED_OPS.lock() = Some(ops.clone());
        for worker_id in 0..WORKER_COUNT {
            ops.spawn_thread(worker, worker_id);
        }
        error!("scheduler initialized: {} worker(s) started", WORKER_COUNT);
    }

    /// 从内核 ready 队列取优先级最高的任务（同优先级按入队先后）。
    fn take(&self) -> Option<KernelTask> {
        let mut queue = self.ready.lock();
        let scarce = queue.len() < self.waiting_workers.load(Ordering::Relaxed) + 1;
        let pos = queue
            .iter()
            .enumerate()
            .max_by_key(|(i, task)| {
                let gain = task.job.unlocks[task.node_id as usize].load(Ordering::Relaxed);
                (rank(task.priority, gain, scarce), core::cmp::Reverse(*i))
            })
            .map(|(i, _)| i)?;
        Some(queue.remove(pos))
    }

    fn has_ready(&self) -> bool {
        !self.ready.lock().is_empty()
    }

    fn wait_for_work(&self) {
        let Some(ops) = current_ops() else {
            return core::hint::spin_loop();
        };
        self.waiting_workers.fetch_add(1, Ordering::Relaxed);
        ops.wait_for_work(&|| self.has_ready());
        self.waiting_workers.fetch_sub(1, Ordering::Relaxed);
    }

    fn worker(&self, worker_id: usize) {
        loop {
            match self.take() {
                Some(task) => self.execute(worker_id, task),
                None => self.wait_for_work(),
            }
        }
    }

    /// 执行单个节点，并在完成后推进后继节点的依赖计数。
    fn execute(&self, worker_id: usize, task: KernelTask) {
        let job = task.job;
        if job.is_notified() {
            return;
        }
        let node_id = task.node_id;

        let Some(node) = job.nodes[node_id as usize] else {
            error!(
                "scheduler: node_id={} 不在图里，丢弃 token={}",
                node_id, job.user_token
            );
            fail_job(&job);
            return;
        };

        #[cfg(not(feature = "bench-quiet"))]
        error!(
            "run node: worker={}, node_id={}, op={:?}",
            worker_id, node_id, node.desc.op
        );
        let ret = unsafe { k3_run_kernel(&node) };
        if ret != 0 {
            error!(
                "k3_run_kernel failed: worker={}, node_id={}, ret={}",
                worker_id, node_id, ret
            );
            fail_job(&job);
            return;
        }

        #[cfg(not(feature = "bench-quiet"))]
        error!(
            "k3_run_kernel success: worker={}, node_id={}",
            worker_id, node_id
        );

        complete_task(&job, node_id);
    }
}

// ── DirectInline：队列、领取与回报 ────────────────────────────────────────────────────

impl DirectJobStatus {
    /// 返回本批次的偏好过滤条件与候选数。None 不过滤，AUTO 包含所有通用节点。
    fn select_tier(&self, policy: u32) -> (Option<AiTargetHint>, usize) {
        match policy {
            FCFS_X100 if self.x100 > 0 => (Some(AiTargetHint::PREFER_X100), self.x100),
            FCFS_A100 if self.a100 > 0 => (Some(AiTargetHint::PREFER_A100), self.a100),
            FCFS_GENERIC => (None, self.ready),
            _ => {
                let portable = self.ready - self.x100 - self.a100;
                if portable > 0 {
                    (Some(AiTargetHint::AUTO), portable)
                } else {
                    // 只剩异核节点。评分仍按全部候选计算，领取上限由调用方限制。
                    (None, self.ready)
                }
            }
        }
    }
}

impl DirectScheduler {
    const fn new() -> Self {
        Self {
            jobs: Vec::new(),
            ready: Vec::new(),
            inflight: Vec::new(),
        }
    }

    fn enqueue(&mut self, job: &Arc<GraphJob>, node_id: u32, deadline_ns: u64) {
        let idx = node_id as usize;
        let target = job.nodes[idx]
            .as_ref()
            .map_or(AiTargetHint::AUTO, |n| n.desc.target_hint);
        let status = match self
            .jobs
            .iter_mut()
            .find(|j| j.pid == job.pid && j.token == job.user_token)
        {
            Some(status) => status,
            None => {
                self.jobs.push(DirectJobStatus {
                    submit_seq: job.submit_seq,
                    pid: job.pid,
                    token: job.user_token,
                    ready: 0,
                    x100: 0,
                    a100: 0,
                });
                self.jobs.last_mut().unwrap()
            }
        };
        status.ready += 1;
        status.x100 += usize::from(target == AiTargetHint::PREFER_X100);
        status.a100 += usize::from(target == AiTargetHint::PREFER_A100);
        self.ready.push(DirectTask {
            job: Arc::clone(job),
            node_id,
            priority: job.priority[idx],
            target,
            deadline_ns,
        });
    }

    /// 保持其余节点的 FIFO 次序；图暂时无就绪节点时从索引移除。
    fn claim(&mut self, pos: usize) -> (u32, u32) {
        let task = self.ready.remove(pos);
        let token = task.job.user_token;
        let index = self
            .jobs
            .iter()
            .position(|j| j.pid == task.job.pid && j.token == token)
            .expect("ready task must have a job status");
        let status = &mut self.jobs[index];
        status.ready -= 1;
        status.x100 -= usize::from(task.target == AiTargetHint::PREFER_X100);
        status.a100 -= usize::from(task.target == AiTargetHint::PREFER_A100);
        if status.ready == 0 {
            self.jobs.swap_remove(index);
        }
        self.inflight.push(task.receipt());
        (token, task.node_id)
    }

    fn ready_count(&self, pid: u32) -> usize {
        self.jobs
            .iter()
            .filter(|j| j.pid == pid)
            .map(|j| j.ready)
            .sum()
    }

    fn has_ready(&self, pid: u32) -> bool {
        self.jobs.iter().any(|j| j.pid == pid)
    }

    // 只消费领取凭据，释放调度锁后再推进 DAG。
    fn finish(&mut self, job: &GraphJob, node_id: u32) -> Result<(), SchedulerErr> {
        let index = self
            .inflight
            .iter()
            .position(|t| {
                t.pid == job.pid && t.user_token == job.user_token && t.node_id == node_id
            })
            .ok_or(SchedulerErr::InvalidGraph)?;
        self.inflight.swap_remove(index);
        Ok(())
    }

    fn cancel_job(&mut self, job: &GraphJob) {
        let key = (job.pid, job.user_token);
        self.jobs.retain(|j| (j.pid, j.token) != key);
        self.ready.retain(|t| (t.job.pid, t.job.user_token) != key);
        self.inflight.retain(|t| (t.pid, t.user_token) != key);
    }

    fn expired_nodes(&self, now_ns: u64) -> Vec<(u32, u32)> {
        let ready = self
            .ready
            .iter()
            .map(|t| (t.job.pid, t.job.user_token, t.deadline_ns));
        let inflight = self
            .inflight
            .iter()
            .map(|t| (t.pid, t.user_token, t.deadline_ns));
        ready
            .chain(inflight)
            .filter(|&(_, _, deadline)| deadline != 0 && deadline <= now_ns)
            .map(|(pid, token, _)| (pid, token))
            .collect()
    }

    fn take(&mut self, pid: u32, max: usize, consumers: usize, policy: u32) -> Vec<(u32, u32)> {
        if max == 0 {
            return Vec::new();
        }
        let consumers = consumers.max(1);
        match policy {
            0 => self.take_fifo(pid, 1),
            9 => self.take_fifo(pid, max.min(8)),

            1 => self.take_ranked(pid, max.min(8)),
            2 => {
                let fair = (self.ready_count(pid) / consumers).max(1);
                self.take_ranked(pid, max.min(fair))
            }
            4 => self.take_ranked(pid, max.min(2)),
            5 => self.take_ranked(pid, max.min(4)),
            6 => self.take_ranked(pid, max.min(16)),
            8 => self.take_ranked(pid, 1),

            FCFS_X100 | FCFS_GENERIC | FCFS_A100 => self.take_fcfs(pid, max, consumers, policy),
            // 旧 P1 系列编号（3、7、10～13）和未知编号统一使用通用 FCFS。
            _ => self.take_fcfs(pid, max, consumers, FCFS_GENERIC),
        }
    }

    fn take_fifo(&mut self, pid: u32, limit: usize) -> Vec<(u32, u32)> {
        // 按实际入队顺序领取；同一次发布的节点已按关键路径预排序。
        let mut taken = Vec::new();
        while taken.len() < limit {
            let Some(pos) = self.ready.iter().position(|t| t.job.pid == pid) else {
                break;
            };
            taken.push(self.claim(pos));
        }
        taken
    }

    /// 在当前进程的所有图中优先领取静态关键路径最长的节点，同分按入队顺序。
    fn take_ranked(&mut self, pid: u32, limit: usize) -> Vec<(u32, u32)> {
        let mut taken = Vec::new();
        while taken.len() < limit {
            let best = self
                .ready
                .iter()
                .enumerate()
                .filter(|(_, t)| t.job.pid == pid)
                .max_by_key(|(i, t)| (t.priority, core::cmp::Reverse(*i)));
            let Some((pos, _)) = best else { break };
            taken.push(self.claim(pos));
        }
        taken
    }

    /// 只从最早提交的可运行图领取，不跨图或跨偏好层补齐批次。
    fn take_fcfs(
        &mut self,
        pid: u32,
        max: usize,
        consumers: usize,
        policy: u32,
    ) -> Vec<(u32, u32)> {
        let Some(job) = self
            .jobs
            .iter()
            .filter(|j| j.pid == pid)
            .min_by_key(|j| j.submit_seq)
        else {
            return Vec::new();
        };
        let token = job.token;
        let (tier, ready) = job.select_tier(policy);
        let steal = policy != FCFS_GENERIC && tier.is_none();
        let limit = if steal {
            1 // 不得不违反声明偏好跨异构核运行，最多只给一个node
        } else {
            max.min((ready / consumers).max(1)) // 根据等待中worker的动态batch，避免一个worker吃掉所有ready node
        };
        let eligible = |t: &DirectTask| {
            t.job.pid == pid
                && t.job.user_token == token
                && match tier {
                    None => true,
                    Some(AiTargetHint::AUTO) => !matches!(
                        t.target,
                        AiTargetHint::PREFER_X100 | AiTargetHint::PREFER_A100
                    ),
                    Some(local) => t.target == local,
                }
        };

        // 候选不足时单取，优先解锁更多后继；同收益时先看关键路径，再看入队顺序。
        if ready < consumers {
            let best = self
                .ready
                .iter()
                .enumerate()
                .filter(|(_, t)| eligible(t))
                .max_by_key(|(i, t)| {
                    let gain = t.job.unlocks[t.node_id as usize].load(Ordering::Relaxed);
                    (gain, t.priority, core::cmp::Reverse(*i))
                });
            return match best {
                Some((pos, _)) => vec![self.claim(pos)],
                None => Vec::new(),
            };
        }

        // 候选充足时只比较关键路径，同深度按入队顺序混批，不读取解锁收益。
        // 队列并非全局有序，选满后仍须检查是否有更长的路径。
        let mut best_depth = 0;
        let mut selected = Vec::with_capacity(limit);
        for (pos, task) in self.ready.iter().enumerate().filter(|(_, t)| eligible(t)) {
            if task.priority > best_depth {
                best_depth = task.priority;
                selected.clear();
            }
            if task.priority == best_depth && selected.len() < limit {
                selected.push(pos);
            }
        }

        // 按入队顺序领取，每次删除都会将后续下标左移一位。
        selected
            .into_iter()
            .enumerate()
            .map(|(removed, pos)| self.claim(pos - removed))
            .collect()
    }
}

impl DirectTask {
    fn receipt(&self) -> InFlight {
        InFlight {
            pid: self.job.pid,
            user_token: self.job.user_token,
            node_id: self.node_id,
            deadline_ns: self.deadline_ns,
        }
    }
}

// ── DirectInline 对外接口 ───────────────────────────────────────────

/// Compatibility entry for a single requesting executor.
pub fn take_direct_ready_batch(pid: u32, max: usize) -> Vec<(u32, u32)> {
    take_direct_for_consumers(pid, max, 1)
}

/// `consumers` includes this requester. Count and claim under the same lock.
pub fn take_direct_for_consumers(pid: u32, max: usize, consumers: usize) -> Vec<(u32, u32)> {
    take_direct_policy(pid, max, consumers, FCFS_GENERIC)
}

/// DirectInline 内部编号（StarryOS 已完成硬件映射），批量上限不要求凑满。
/// 0/9：FIFO 单取或最多 8 个；1/4/5/6/8：静态关键路径，最多 8/2/4/16/1 个；
/// 2：静态关键路径公平分配；14/15/16：X100、通用、A100 图级 FCFS。
/// 3、7、10～13 仅兼容编号，和未知编号一样按 15 执行，不再复现旧实验策略。
pub fn take_direct_policy(pid: u32, max: usize, consumers: usize, policy: u32) -> Vec<(u32, u32)> {
    DIRECT_SCHEDULER.lock().take(pid, max, consumers, policy)
}

/// 当前 pid 就绪的 DirectInline 节点数（供自适应批量/预测使用）。
pub fn direct_ready_count(pid: u32) -> usize {
    DIRECT_SCHEDULER.lock().ready_count(pid)
}

/// 用户执行线程取一个就绪的 DirectInline 节点（按 pid 归属）。
///
/// 返回 `(user_token, node_id)`；没有就绪节点时返回 `None`。
pub fn take_direct_ready(pid: u32) -> Option<(u32, u32)> {
    take_direct_ready_batch(pid, 1).into_iter().next()
}

/// 当前 pid 是否有就绪的 DirectInline 节点（供阻塞等待的条件使用）。
pub fn has_direct_ready(pid: u32) -> bool {
    DIRECT_SCHEDULER.lock().has_ready(pid)
}

/// 用户执行线程回报一个 DirectInline 节点完成（`success=false` 表示失败）。
pub fn complete_direct_node(
    pid: u32,
    user_token: u32,
    node_id: u32,
    success: bool,
) -> Result<(), SchedulerErr> {
    let jobs = JOBS.lock();
    let job = jobs
        .iter()
        .find(|(p, t, _)| *p == pid && *t == user_token)
        .map(|(_, _, job)| job.clone())
        .ok_or(SchedulerErr::InvalidGraph)?;
    DIRECT_SCHEDULER.lock().finish(&job, node_id)?;
    drop(jobs);

    if job
        .nodes
        .get(node_id as usize)
        .and_then(|n| n.as_ref())
        .is_none()
    {
        return Err(SchedulerErr::InvalidGraph);
    }
    if job.exec_paths.get(node_id as usize) != Some(&AiExecPath::DIRECT_INLINE) {
        return Err(SchedulerErr::InvalidGraph);
    }

    if success {
        complete_task(&job, node_id);
    } else {
        fail_job(&job);
        if job.is_notified() {
            unregister_job(&job);
        }
    }
    Ok(())
}

// ── 取消、进程退出与超时回收 ────────────────────────────────────────────────────

/// 让一张图按失败结束，并清理它残留的 DirectInline 任务 / in-flight 记录。
fn fail_job(job: &Arc<GraphJob>) {
    // A snapshot may outlive its token. Keep the registry stable until old
    // queue entries are removed, before publishing the failure to the caller.
    let mut jobs = JOBS.lock();
    let Some(index) = jobs
        .iter()
        .position(|(_, _, current)| Arc::ptr_eq(current, job))
    else {
        return;
    };
    jobs.swap_remove(index);

    KERNEL_SCHEDULER.cancel_job(job);
    DIRECT_SCHEDULER.lock().cancel_job(job);
    drop(jobs);
    job.fail();
}

/// Called after the last submitting thread has exited or committed exec.
pub fn retire_process(pid: u32) {
    let jobs: Vec<_> = JOBS
        .lock()
        .iter()
        .filter(|(p, _, _)| *p == pid)
        .map(|(_, _, job)| job.clone())
        .collect();
    for job in jobs {
        fail_job(&job);
    }
}

/// 持锁只收集超时节点所属的图，在锁外排序去重。
fn expired_jobs(now_ns: u64) -> Vec<(u32, u32)> {
    let mut expired = DIRECT_SCHEDULER.lock().expired_nodes(now_ns);
    expired.sort_unstable();
    expired.dedup();
    expired
}

/// 回收超时 / 进程已退出的图。由内核周期调用（约 50ms 一次）。
///
/// - 图所属进程已不存在 → 按失败结束；
/// - DirectInline 节点超时（排队中或执行中）→ 整张图按失败结束并清理残留任务。
pub fn reap(now_ns: u64, pid_alive: &dyn Fn(u32) -> bool) {
    // Never invoke platform process lookup while holding the registry lock.
    let snapshot = JOBS.lock().clone();
    for (pid, _, job) in &snapshot {
        if !pid_alive(*pid) {
            fail_job(job);
        }
    }

    // 2) 排队中 / 执行中超时的 DirectInline 节点
    let expired = expired_jobs(now_ns);
    for (pid, token, job) in snapshot {
        if expired.binary_search(&(pid, token)).is_ok() {
            fail_job(&job);
        }
    }
}

// ── 回归测试 ────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    static REGISTRY_TEST: Mutex<()> = Mutex::new(());

    fn enqueue_direct(indegree: Vec<usize>, succ: Vec<Vec<u32>>) -> Arc<GraphJob> {
        let roots = initial_ready(&indegree);
        let mut job = job_with(indegree, succ);
        Arc::get_mut(&mut job)
            .unwrap()
            .exec_paths
            .fill(AiExecPath::DIRECT_INLINE);
        JOBS.lock().push((job.pid, job.user_token, job.clone()));
        dispatch_ready(&job, roots);
        job
    }

    #[test]
    fn fcfs_prefers_local_then_portable_then_single_remote() {
        let _serial = REGISTRY_TEST.lock();
        for (policy, local, remote) in [(14, 0, 1), (16, 1, 0)] {
            let job = enqueue_direct(vec![0; 5], vec![vec![]; 5]);
            {
                let mut q = DIRECT_SCHEDULER.lock();
                for (t, target) in q.ready.iter_mut().zip([
                    AiTargetHint::PREFER_X100,
                    AiTargetHint::PREFER_A100,
                    AiTargetHint::PREFER_X100,
                    AiTargetHint::PREFER_A100,
                    AiTargetHint::PREFER_CPU,
                ]) {
                    t.target = target;
                }
                q.jobs[0].x100 = 2;
                q.jobs[0].a100 = 2;
            }
            let take = || take_direct_policy(job.pid, 16, 1, policy);
            assert_eq!(take(), vec![(7, local), (7, local + 2)]);
            assert_eq!(take(), vec![(7, 4)]);
            assert_eq!(take(), vec![(7, remote)]);
            assert_eq!(take(), vec![(7, remote + 2)]);
            retire_process(job.pid);
        }
    }

    #[test]
    fn fcfs_replaces_full_batch_and_preserves_interleaved_fifo_order() {
        let _serial = REGISTRY_TEST.lock();
        let job = enqueue_direct(vec![0; 8], vec![vec![]; 8]);
        let mut q = DIRECT_SCHEDULER.lock();
        for (task, depth) in q.ready.iter_mut().zip([1, 1, 3, 2, 3, 1, 3, 2]) {
            task.priority = depth;
        }
        assert_eq!(q.take(job.pid, 2, 1, FCFS_GENERIC), vec![(7, 2), (7, 4)]);
        // 收益再高也不能抢在更长的路径之前；同深度允许有收益的节点混批。
        for id in [3, 7] {
            job.unlocks[id].store(2, Ordering::Relaxed);
        }
        assert_eq!(q.take(job.pid, 4, 1, FCFS_GENERIC), vec![(7, 6)]);
        assert_eq!(q.take(job.pid, 4, 1, FCFS_GENERIC), vec![(7, 3), (7, 7)]);
        assert_eq!(q.take(job.pid, 8, 1, 9), vec![(7, 0), (7, 1), (7, 5)]);
        drop(q);
        retire_process(job.pid);
    }

    #[test]
    fn fcfs_skips_blocked_graph_then_restores_admission_order() {
        let _serial = REGISTRY_TEST.lock();
        // 旧编号也不能跨图补齐批次。
        for policy in [3, 7, 10, 11, 12, 13, 14, 15, 16, u32::MAX] {
            let old = enqueue_direct(vec![0, 1], vec![vec![1], vec![]]);
            let mut young = job_with(vec![0; 8], vec![vec![]; 8]);
            let j = Arc::get_mut(&mut young).unwrap();
            j.user_token = 2; // smaller token does not mean earlier admission
            j.submit_seq = 1;
            j.exec_paths.fill(AiExecPath::DIRECT_INLINE);
            JOBS.lock().push((young.pid, 2, young.clone()));
            dispatch_ready(&young, (0..8).collect());
            let take = |n| take_direct_policy(old.pid, n, 1, policy);
            assert_eq!(take(16), vec![(7, 0)]);
            assert_eq!(take(2), vec![(2, 0), (2, 1)]);
            DIRECT_SCHEDULER.lock().finish(&old, 0).unwrap();
            dispatch_ready(&old, old.complete_node(0));
            // Old sink queued *after* younger leaves; no batch mixing.
            assert_eq!(take(16), vec![(7, 1)]);
            assert_eq!(take(16).len(), 6);
            retire_process(old.pid);
        }
    }

    #[test]
    fn job_status_tracks_ready_nodes_across_depths_and_inflight() {
        let _serial = REGISTRY_TEST.lock();
        let job = enqueue_direct(vec![0, 0, 1], vec![vec![2], vec![], vec![]]);
        {
            let q = DIRECT_SCHEDULER.lock();
            assert_eq!(q.jobs.len(), 1);
            assert_eq!(q.jobs[0].ready, 2);
        }
        assert_eq!(
            take_direct_policy(job.pid, 16, 1, FCFS_GENERIC),
            vec![(7, 0)]
        );
        assert_eq!(direct_ready_count(job.pid), 1);
        assert_eq!(take_direct_ready(job.pid), Some((7, 1)));
        {
            let q = DIRECT_SCHEDULER.lock();
            assert!(q.jobs.is_empty());
            assert_eq!(q.inflight.len(), 2);
        }
        DIRECT_SCHEDULER.lock().finish(&job, 0).unwrap();
        dispatch_ready(&job, job.complete_node(0));
        assert_eq!(direct_ready_count(job.pid), 1);
        retire_process(job.pid);
        let q = DIRECT_SCHEDULER.lock();
        assert!(q.jobs.is_empty() && q.ready.is_empty() && q.inflight.is_empty());
    }

    #[test]
    fn same_token_in_two_processes_has_independent_status() {
        let mut scheduler = DirectScheduler::new();
        let first = job_with(vec![0], vec![vec![]]);
        let mut second = job_with(vec![0], vec![vec![]]);
        Arc::get_mut(&mut second).unwrap().pid = first.pid + 1;
        scheduler.enqueue(&first, 0, 0);
        scheduler.enqueue(&second, 0, 0);
        assert_eq!(scheduler.jobs.len(), 2);
        assert_eq!(scheduler.take(second.pid, 1, 1, FCFS_GENERIC), vec![(7, 0)]);
        scheduler.cancel_job(&first);
        assert!(scheduler.jobs.is_empty() && scheduler.ready.is_empty());
        scheduler.finish(&second, 0).unwrap();
        assert!(scheduler.inflight.is_empty());
    }

    #[test]
    fn fifo_crosses_jobs_but_fcfs_stays_with_oldest_ready_job() {
        let _serial = REGISTRY_TEST.lock();
        let old = enqueue_direct(vec![0; 2], vec![vec![]; 2]);
        let mut young = job_with(vec![0; 16], vec![vec![]; 16]);
        let j = Arc::get_mut(&mut young).unwrap();
        j.user_token = 8;
        j.submit_seq = 1;
        j.exec_paths.fill(AiExecPath::DIRECT_INLINE);
        JOBS.lock().push((young.pid, 8, young.clone()));
        dispatch_ready(&young, (0..16).collect());
        assert_eq!(direct_ready_count(old.pid), 18);
        assert!(take_direct_policy(999, 16, 1, FCFS_X100).is_empty());
        assert_eq!(take_direct_policy(old.pid, 16, 2, FCFS_X100), vec![(7, 0)]);
        let batch = take_direct_policy(old.pid, 16, 1, 9);
        assert_eq!(batch.len(), 8);
        assert_eq!(batch[0], (7, 1));
        assert_eq!(batch[1], (8, 0));
        assert_eq!(direct_ready_count(old.pid), 9);
        assert_eq!(take_direct_policy(old.pid, 16, 3, FCFS_X100).len(), 3);
        retire_process(old.pid);
    }

    #[test]
    fn policy_10_uses_fair_batches_and_is_cancel_safe() {
        let _serial = REGISTRY_TEST.lock();
        let job = enqueue_direct(vec![0; 16], vec![vec![]; 16]);
        assert!(take_direct_policy(999, 16, 1, 10).is_empty());
        assert!(take_direct_policy(job.pid, 0, 1, 10).is_empty());
        assert_eq!(take_direct_policy(job.pid, 16, 4, 10).len(), 4);
        assert_eq!(direct_ready_count(job.pid), 12);
        assert!(
            DIRECT_SCHEDULER
                .lock()
                .inflight
                .iter()
                .any(|t| t.pid == job.pid && t.node_id == 0)
        );
        retire_process(job.pid);
        assert!(!has_direct_ready(job.pid));
        assert!(
            !DIRECT_SCHEDULER
                .lock()
                .inflight
                .iter()
                .any(|t| t.pid == job.pid)
        );
    }

    #[test]
    fn policy_caps_and_fair_shares_never_exceed_request() {
        let _serial = REGISTRY_TEST.lock();
        for (policy, expected) in [1, 8, 5, 5, 2, 4, 16, 5, 1, 8].into_iter().enumerate() {
            let job = enqueue_direct(vec![0; 21], vec![vec![]; 21]);
            let take = |pid, max| take_direct_policy(pid, max, 4, policy as u32);
            assert!(take(job.pid, 0).is_empty());
            assert!(take(999, 16).is_empty());
            let batch = take(job.pid, 16);
            assert_eq!(batch.len(), expected, "policy={policy}");
            assert_eq!(batch[0], (7, 0));
            assert_eq!(take(job.pid, 1), vec![(7, expected as u32)]);
            retire_process(job.pid);
        }
    }

    #[test]
    fn policy_fifo_preserves_earlier_enqueue_over_new_long_chain() {
        let _serial = REGISTRY_TEST.lock();
        for policy in 0..=9 {
            let job = enqueue_direct(vec![0, 0, 1, 1], vec![vec![2], vec![], vec![3], vec![]]);
            assert_eq!(take_direct_ready(job.pid), Some((7, 0)));
            dispatch_ready(&job, job.complete_node(0));
            let expected = if matches!(policy, 0 | 9) { 1 } else { 2 };
            assert_eq!(
                take_direct_policy(job.pid, 1, 1, policy),
                vec![(7, expected)]
            );
            retire_process(job.pid);
        }
    }

    #[test]
    fn fcfs_switches_at_candidate_count_and_batches_mixed_gains() {
        let _serial = REGISTRY_TEST.lock();
        // 0,1 -> 3; 2 -> 4. Same depth, only 2 immediately unlocks a successor.
        for policy in [3, 7, FCFS_GENERIC, FCFS_X100, FCFS_A100, u32::MAX] {
            for (consumers, expected) in [
                (1, vec![(7, 0), (7, 1), (7, 2)]),
                (3, vec![(7, 0)]),
                (4, vec![(7, 2)]),
            ] {
                let job = enqueue_direct(
                    vec![0, 0, 0, 2, 1],
                    vec![vec![3], vec![3], vec![4], vec![], vec![]],
                );
                assert_eq!(take_direct_policy(job.pid, 16, consumers, policy), expected);
                retire_process(job.pid);
            }
        }
    }

    #[test]
    fn short_supply_prefers_fanout_otherwise_long_chain() {
        let _serial = REGISTRY_TEST.lock();
        for (consumers, first) in [(3, 1), (2, 0)] {
            let job = enqueue_direct(
                vec![0, 0, 1, 1, 1, 1],
                vec![vec![2], vec![3, 4], vec![5], vec![], vec![], vec![]],
            );
            assert_eq!(
                take_direct_for_consumers(job.pid, 16, consumers),
                vec![(7, first)]
            );
            retire_process(job.pid);
        }
    }

    #[test]
    fn queued_last_predecessor_becomes_urgent() {
        let _serial = REGISTRY_TEST.lock();
        let job = enqueue_direct(vec![0, 0, 0, 2], vec![vec![3], vec![3], vec![], vec![]]);
        assert_eq!(take_direct_ready(job.pid), Some((7, 0)));
        assert_eq!(job.unlocks[1].load(Ordering::Relaxed), 0);
        assert!(job.complete_node(0).is_empty());
        assert_eq!(job.unlocks[1].load(Ordering::Relaxed), 1);
        assert_eq!(take_direct_ready_batch(job.pid, 16), vec![(7, 1)]);
        retire_process(job.pid);
    }

    #[test]
    fn shared_join_batches_but_does_not_absorb_shorter_work() {
        let _serial = REGISTRY_TEST.lock();
        let job = enqueue_direct(vec![0, 0, 0, 2], vec![vec![3], vec![3], vec![], vec![]]);
        assert_eq!(take_direct_ready_batch(job.pid, 16), vec![(7, 0), (7, 1)]);
        assert_eq!(take_direct_ready(job.pid), Some((7, 2)));
        retire_process(job.pid);
    }

    #[test]
    fn leaves_share_capacity_and_obey_request_limit() {
        let _serial = REGISTRY_TEST.lock();
        let job = enqueue_direct(vec![0; 8], vec![vec![]; 8]);
        assert!(take_direct_for_consumers(999, 16, 1).is_empty());
        assert!(take_direct_for_consumers(job.pid, 0, 1).is_empty());
        assert_eq!(
            take_direct_for_consumers(job.pid, 16, 3),
            vec![(7, 0), (7, 1)]
        );
        assert_eq!(take_direct_for_consumers(job.pid, 3, 1).len(), 3);
        assert_eq!(take_direct_for_consumers(job.pid, 16, 4).len(), 1);
        retire_process(job.pid);
    }

    #[test]
    fn kernel_workers_use_the_same_scarcity_rule() {
        let _serial = REGISTRY_TEST.lock();
        let job = job_with(
            vec![0, 0, 1, 1, 1, 1],
            vec![vec![2], vec![3, 4], vec![5], vec![], vec![], vec![]],
        );
        JOBS.lock().push((job.pid, job.user_token, job.clone()));
        dispatch_ready(&job, vec![0, 1]);
        KERNEL_SCHEDULER.waiting_workers.store(2, Ordering::Relaxed);
        let first = KERNEL_SCHEDULER.take().unwrap();
        KERNEL_SCHEDULER.waiting_workers.store(0, Ordering::Relaxed);
        assert_eq!(first.node_id, 1);
        retire_process(job.pid);
    }

    fn job_with(indegree: Vec<usize>, succ: Vec<Vec<u32>>) -> Arc<GraphJob> {
        let node_count = indegree.len();
        let priority = compute_priority(&succ).expect("test graph should be a DAG");
        let (pending_xor, unlocks) = unlock_index(&succ, &indegree);
        Arc::new(GraphJob {
            submit_seq: 0,
            user_token: 7,
            pid: 1,
            nodes: vec![None; node_count],
            succ,
            exec_paths: vec![AiExecPath::KERNEL_SCHEDULED; node_count],
            priority,
            unlocks,
            state: Mutex::new(GraphState {
                remaining: indegree,
                pending_xor,
                done: 0,
                notified: false,
            }),
            complete_sender: Mutex::new(None),
            completion_gate: CompletionGate::default(),
            _resources: alloc::boxed::Box::new(()),
        })
    }

    #[test]
    fn expired_receipts_and_ready_nodes_share_one_cleanup() {
        let _serial = REGISTRY_TEST.lock();
        let mut job = job_with(vec![0; 2], vec![vec![]; 2]);
        Arc::get_mut(&mut job)
            .unwrap()
            .exec_paths
            .fill(AiExecPath::DIRECT_INLINE);
        JOBS.lock().push((job.pid, job.user_token, job.clone()));
        DIRECT_SCHEDULER.lock().enqueue(&job, 0, 10);
        DIRECT_SCHEDULER.lock().enqueue(&job, 1, 20);
        assert_eq!(take_direct_ready(job.pid), Some((7, 0)));
        assert!(expired_jobs(9).is_empty());
        assert_eq!(expired_jobs(20), vec![(job.pid, 7)]);
        reap(10, &|_| true);
        assert!(job.is_notified());
        assert!(!has_direct_ready(job.pid));
        assert!(expired_jobs(20).is_empty());
        assert!(DIRECT_SCHEDULER.lock().jobs.is_empty());
        assert_eq!(Arc::strong_count(&job), 1);
    }

    #[test]
    fn stale_unlock_does_not_mark_reused_token_urgent() {
        let _serial = REGISTRY_TEST.lock();
        let old = enqueue_direct(vec![0, 0, 2], vec![vec![2], vec![2], vec![]]);
        fail_job(&old);
        let new = enqueue_direct(vec![0, 0, 2], vec![vec![2], vec![2], vec![]]);
        old.complete_node(0);
        assert_eq!(new.unlocks[1].load(Ordering::Relaxed), 0);
        assert_eq!(direct_ready_count(new.pid), 2);
        retire_process(new.pid);
    }

    #[test]
    fn direct_queue_owns_job_but_inflight_is_only_a_receipt() {
        let _serial = REGISTRY_TEST.lock();
        let job = enqueue_direct(vec![0, 0], vec![vec![], vec![]]);
        let weak = Arc::downgrade(&job);
        // Local handle, registry and two ready nodes.
        assert_eq!(Arc::strong_count(&job), 4);
        assert_eq!(take_direct_ready(job.pid), Some((7, 0)));
        assert_eq!(Arc::strong_count(&job), 3);
        retire_process(job.pid);
        assert_eq!(Arc::strong_count(&job), 1);
        drop(job);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn retiring_process_keeps_resources_until_running_worker_drops() {
        let _serial = REGISTRY_TEST.lock();
        let mut job = job_with(vec![0, 0, 0], vec![vec![], vec![], vec![]]);
        let owner = Arc::new(());
        let inner = Arc::get_mut(&mut job).unwrap();
        inner.pid = 101;
        inner.exec_paths[1] = AiExecPath::DIRECT_INLINE;
        inner.exec_paths[2] = AiExecPath::DIRECT_INLINE;
        inner._resources = alloc::boxed::Box::new(owner.clone());
        JOBS.lock().push((job.pid, job.user_token, job.clone()));
        dispatch_ready(&job, vec![0, 1, 2]);
        assert_eq!(take_direct_ready(job.pid), Some((7, 1)));
        retire_process(job.pid);
        assert!(job.is_notified());
        dispatch_ready(&job, vec![0, 1]);
        assert!(!has_direct_ready(job.pid));
        assert!(
            !KERNEL_SCHEDULER
                .ready
                .lock()
                .iter()
                .any(|t| Arc::ptr_eq(&t.job, &job))
        );
        assert!(
            !DIRECT_SCHEDULER
                .lock()
                .inflight
                .iter()
                .any(|t| t.pid == job.pid)
        );
        assert_eq!(Arc::strong_count(&owner), 2);
        drop(job);
        assert_eq!(Arc::strong_count(&owner), 1);
    }

    #[test]
    fn reap_checks_liveness_unlocked_and_skips_reused_token() {
        let _serial = REGISTRY_TEST.lock();
        let old = job_with(vec![0], vec![vec![]]);
        let new = job_with(vec![0], vec![vec![]]);
        JOBS.lock().push((old.pid, old.user_token, old.clone()));
        reap(0, &|pid| {
            assert_eq!(pid, old.pid);
            let mut jobs = JOBS.try_lock().expect("pid lookup under JOBS");
            let entry = jobs.iter_mut().find(|e| Arc::ptr_eq(&e.2, &old)).unwrap();
            entry.2 = new.clone();
            false
        });
        assert!(!new.is_notified());
        assert!(find_job(new.pid, new.user_token).is_some());
        reap(0, &|pid| pid != new.pid);
        assert!(new.is_notified());
        assert!(find_job(new.pid, new.user_token).is_none());
    }

    #[test]
    fn order_ready_prefers_more_successors() {
        // node0 -> [2,3]（2 个后继）；node1 -> [2]（1 个）；node2/3 -> []
        let job = job_with(vec![0, 0, 2, 2], vec![vec![2, 3], vec![2], vec![], vec![]]);
        let ordered = order_ready(&job, vec![2, 1, 3, 0]);
        assert_eq!(ordered, vec![0, 1, 2, 3]);
    }

    #[test]
    fn critical_path_priority_prefers_longer_chain() {
        // 0 -> 4 -> 5（长链）；1 -> 2,3（两条短链）。
        // priority: 0=3, 4=2, 1=2, 2=1, 3=1, 5=1
        let succ = vec![vec![4], vec![2, 3], vec![], vec![], vec![5], vec![]];
        let priority = compute_priority(&succ).unwrap();
        assert_eq!(priority, vec![3, 2, 1, 1, 2, 1]);
    }

    #[test]
    fn order_ready_prefers_longer_critical_path() {
        // 1 后继更多（2 个）但路径短；0 后继少但关键路径长，应优先。
        let job = job_with(
            vec![0, 0, 2, 1, 1, 1],
            vec![vec![4], vec![2, 3], vec![], vec![], vec![5], vec![]],
        );
        let ordered = order_ready(&job, vec![1, 0]);
        assert_eq!(ordered, vec![0, 1]);
    }

    #[test]
    fn initial_ready_only_zero_indegree() {
        assert_eq!(initial_ready(&[0, 0, 2, 1]), vec![0, 1]);
        assert!(initial_ready(&[]).is_empty());
    }

    #[test]
    fn diamond_advances_only_when_all_deps_done() {
        // 0、1 并行 -> 2 -> 3
        let job = job_with(vec![0, 0, 2, 1], vec![vec![2], vec![2], vec![3], vec![]]);

        assert!(job.complete_node(0).is_empty());
        assert_eq!(job.complete_node(1), vec![2]);
        assert_eq!(job.complete_node(2), vec![3]);
        assert!(job.complete_node(3).is_empty());

        let state = job.state.lock();
        assert_eq!(state.done, 4);
        assert!(state.notified, "last node must notify completion");
        assert!(state.remaining.iter().all(|r| *r == 0));
    }

    #[test]
    fn completion_is_notified_at_most_once() {
        let job = job_with(vec![0], vec![vec![]]);
        assert!(job.complete_node(0).is_empty());
        assert!(job.state.lock().notified);

        // 已经通知过之后，失败路径再次触发 notify 也不应重复发送。
        job.fail();
        assert!(job.state.lock().notified);
    }

    #[test]
    fn failure_notifies_once_without_advancing_deps() {
        let job = job_with(vec![0, 0, 2], vec![vec![2], vec![2], vec![]]);
        job.fail();

        let state = job.state.lock();
        assert!(state.notified);
        assert_eq!(state.done, 0);
        assert_eq!(state.remaining[2], 2, "deps must not advance on failure");
    }

    #[test]
    fn out_of_order_completion_still_respects_deps() {
        // 2 依赖 0、1，无论谁先完成，2 只能在两者之后进入 ready。
        let job = job_with(vec![0, 0, 2], vec![vec![2], vec![2], vec![]]);
        assert!(job.complete_node(1).is_empty());
        assert_eq!(job.complete_node(0), vec![2]);
        assert!(job.complete_node(2).is_empty());
        assert!(job.state.lock().notified);
    }
}
