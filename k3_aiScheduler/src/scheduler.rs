//! K3 AI 计算图调度器。`run_graph` 注册图，`dispatch_ready` 按执行路径发布节点：
//! - KernelScheduled：内核 worker 取出节点，在队列锁外调用 `k3_run_kernel`。
//! - DirectInline：用户执行器按 PID 领取节点并回报，内核只负责调度。
//!
//! 两条路径成功后都通过 `complete_task` 推进依赖并派发后继。不同节点并行
//! 执行时的输入输出不冲突，由用户态 lowering 保证。
//!
//! 锁约束：JOBS 串行化发布、回报校验与取消。图状态锁内允许更新 Direct
//! 的紧急度，但持队列锁时不可反向获取图状态锁。领取和回报均先锁派发
//! 状态再锁在飞表；释放后才能推进图。等待、唤醒及算子执行不持队列锁。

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

// Cover gaps between submit bursts. Not tied to a task ID or graph shape.
const PRESSURE_WAVES: usize = 64;
const PRESSURE_PIDS: usize = 64;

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
    wide: bool,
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

struct DirectScheduler {
    // 就绪队列和调度索引必须在同一临界区内更新。
    dispatch: Mutex<DispatchState>,
    inflight: Mutex<Vec<InFlight>>,
}

struct DispatchState {
    ready: Vec<DirectTask>,
    frontier: FrontierState,
}

struct FrontierState {
    waves: Vec<Wave>,
    pressure: Vec<ProcessPressure>,
}

struct ProcessPressure {
    pid: u32,
    remaining_waves: usize,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct FrontierInfo {
    ready: usize,
    uniform: bool,
    contention: bool,
}

// A sparse histogram of the live DirectInline frontier. Keep it under the
// queue lock, not GraphState: selection must never lock a graph. A running
// longer chain is still critical even while its next node is not ready.
struct Wave {
    submit_seq: usize,
    pid: u32,
    token: u32,
    depth: u32,
    ready: usize,
    running: usize,
    urgent: usize,
    peak: usize,
    // Ready nodes only; AUTO and PREFER_CPU are portable.
    x100: usize,
    a100: usize,
}

// ── 全局对象 ────────────────────────────────────────────────────

/// 正在执行中的图：`(pid, user_token, job)`，供用户态回报完成时按 token 找回 job。
static JOBS: Mutex<Vec<(u32, u32, Arc<GraphJob>)>> = Mutex::new(Vec::new());

/// 启动 worker 用的平台操作对象（在第一次提交时保存，worker 用它的等待/唤醒接口）。
static SCHED_OPS: Mutex<Option<Arc<dyn K3SchedulerOps>>> = Mutex::new(None);

static KERNEL_SCHEDULER: KernelScheduler = KernelScheduler::new();
static DIRECT_SCHEDULER: DirectScheduler = DirectScheduler::new();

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
                    if self.exec_paths[last] == AiExecPath::DIRECT_INLINE {
                        DIRECT_SCHEDULER.mark_urgent(self, last);
                    } else {
                        self.unlocks[last].fetch_add(1, Ordering::Relaxed);
                    }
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

// Width threshold is one full ABI batch. Never alter mixed paths or long chains.
fn wide_frontier(indegree: &[usize], depth: &[u32], paths: &[AiExecPath]) -> bool {
    indegree.iter().filter(|&&d| d == 0).count() >= k3_aiUabi::K3_AI_MAX_TAKE
        && depth.iter().all(|&d| d <= 2)
        && paths.iter().all(|&p| p == AiExecPath::DIRECT_INLINE)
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
        wide: wide_frontier(&tasklink.indegree, &priority, &exec_paths),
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
            DIRECT_SCHEDULER.enqueue(job, node_id, deadline_ns);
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

impl DirectScheduler {
    const fn new() -> Self {
        Self {
            dispatch: Mutex::new(DispatchState {
                ready: Vec::new(),
                frontier: FrontierState {
                    waves: Vec::new(),
                    pressure: Vec::new(),
                },
            }),
            inflight: Mutex::new(Vec::new()),
        }
    }

    fn enqueue(&self, job: &Arc<GraphJob>, node_id: u32, deadline_ns: u64) {
        let idx = node_id as usize;
        self.dispatch.lock().push(DirectTask {
            job: Arc::clone(job),
            node_id,
            priority: job.priority[idx],
            target: job.nodes[idx]
                .as_ref()
                .map_or(AiTargetHint::AUTO, |n| n.desc.target_hint),
            deadline_ns,
        });
    }

    fn ready_count(&self, pid: u32) -> usize {
        self.dispatch
            .lock()
            .ready
            .iter()
            .filter(|t| t.job.pid == pid)
            .count()
    }

    fn has_ready(&self, pid: u32) -> bool {
        self.dispatch.lock().ready.iter().any(|t| t.job.pid == pid)
    }

    // Serialize zero -> positive with publication and claim. A late completion
    // must not update a newer graph with the same PID and token.
    fn mark_urgent(&self, job: &GraphJob, last: usize) {
        let mut queue = self.dispatch.lock();
        if job.unlocks[last].fetch_add(1, Ordering::Relaxed) == 0
            && queue
                .ready
                .iter()
                .any(|t| t.node_id as usize == last && core::ptr::eq(t.job.as_ref(), job))
        {
            queue.frontier.wave_mut(job, job.priority[last]).urgent += 1;
        }
    }

    // Caller holds JOBS. Consume only the receipt; DAG advancement is external.
    fn finish(&self, job: &GraphJob, node_id: u32) -> Result<(), SchedulerErr> {
        let (pid, user_token) = (job.pid, job.user_token);
        let mut queue = self.dispatch.lock();
        let mut inflight = self.inflight.lock();
        let index = inflight
            .iter()
            .position(|t| t.pid == pid && t.user_token == user_token && t.node_id == node_id)
            .ok_or(SchedulerErr::InvalidGraph)?;
        inflight.swap_remove(index);
        queue
            .frontier
            .finish(pid, user_token, job.priority[node_id as usize]);
        drop(inflight);
        drop(queue);
        Ok(())
    }

    fn cancel_job(&self, job: &GraphJob) {
        let (pid, user_token) = (job.pid, job.user_token);
        {
            let mut q = self.dispatch.lock();
            q.ready
                .retain(|t| !(t.job.pid == pid && t.job.user_token == user_token));
            q.frontier
                .waves
                .retain(|w| !(w.pid == pid && w.token == user_token));
        }
        self.inflight
            .lock()
            .retain(|t| !(t.pid == pid && t.user_token == user_token));
    }

    fn retire_process(&self, pid: u32) {
        self.dispatch
            .lock()
            .frontier
            .pressure
            .retain(|p| p.pid != pid);
    }

    fn expired_jobs(&self, now_ns: u64) -> Vec<(u32, u32)> {
        let mut expired: Vec<(u32, u32)> = {
            let queue = self.dispatch.lock();
            queue
                .ready
                .iter()
                .filter(|t| t.deadline_ns != 0 && t.deadline_ns <= now_ns)
                .map(|t| (t.job.pid, t.job.user_token))
                .collect()
        };
        {
            let inflight = self.inflight.lock();
            expired.extend(
                inflight
                    .iter()
                    .filter(|t| t.deadline_ns != 0 && t.deadline_ns <= now_ns)
                    .map(|t| (t.pid, t.user_token)),
            );
        }
        expired.sort_unstable();
        expired.dedup();
        expired
    }

    /// S13 先选图和核偏好层，再按竞争状态决定批量，最后登记在飞节点。
    fn take(&self, pid: u32, max: usize, consumers: usize, policy: u32) -> Vec<(u32, u32)> {
        let mut taken = Vec::new();
        if max == 0 {
            return taken;
        }

        let mut tasks = Vec::new();
        // Keep the queue locked across transfer so cancellation cannot miss a node.
        let mut queue = self.dispatch.lock();
        // Avoid scanning/removing a whole batch before any other executor can
        // participate. Honor the oldest per-PID task; never index by user token.
        // Only consider runnable graphs. A running-only older graph keeps its
        // sequence but cannot stall other work. Never mix tokens in an S13 batch.
        let graph = if matches!(policy, FCFS_X100 | FCFS_GENERIC | FCFS_A100) {
            let Some(token) = queue.frontier.oldest_ready(pid) else {
                return taken;
            };
            Some(token)
        } else {
            None
        };
        let FrontierInfo {
            mut ready,
            uniform,
            contention,
        } = if matches!(policy, 12..=16) {
            queue.frontier.query(pid, graph)
        } else {
            FrontierInfo::default()
        };
        // Restrict a batch to one tier: local, portable, then one remote node.
        // Unknown cores have no preference. Never treat a hint as ISA permission.
        let local = match policy {
            FCFS_X100 => AiTargetHint::PREFER_X100,
            FCFS_A100 => AiTargetHint::PREFER_A100,
            _ => AiTargetHint::AUTO,
        };
        let mut tier = None;
        let mut steal = false;
        if local != AiTargetHint::AUTO {
            let (x, a) = queue.frontier.preferred_counts(pid, graph);
            let matched = if policy == FCFS_X100 { x } else { a };
            if matched != 0 {
                tier = Some(local);
                ready = matched;
            } else if x + a != 0 {
                if ready == x + a {
                    steal = true;
                } else {
                    tier = Some(AiTargetHint::AUTO);
                    ready -= x + a;
                }
            }
        }
        let eligible = |t: &DirectTask| {
            t.job.pid == pid
                && graph.is_none_or(|token| t.job.user_token == token)
                && tier.is_none_or(|hint| {
                    if hint == AiTargetHint::AUTO {
                        !matches!(
                            t.target,
                            AiTargetHint::PREFER_X100 | AiTargetHint::PREFER_A100
                        )
                    } else {
                        t.target == hint
                    }
                })
        };
        let single = steal || (matches!(policy, 12 | FCFS_X100) && contention);
        if policy == 10 || (uniform && (single || ready == 1)) {
            let Some(i) = queue.ready.iter().position(eligible) else {
                return taken;
            };
            if uniform || queue.ready[i].job.wide {
                let task = queue.remove(i);
                self.inflight.lock().push(task.receipt());
                return vec![(task.job.user_token, task.node_id)];
            }
        }
        let ready = if matches!(policy, 12..=16) {
            ready
        } else {
            queue.ready.iter().filter(|t| t.job.pid == pid).count()
        };
        let consumers = consumers.max(1);
        let cap = match policy {
            _ if single => 1,
            0 | 8 => 1,
            1 | 9 => 8,
            4 => 2,
            5 => 4,
            6 => 16,
            _ => (ready / consumers).max(1),
        };
        let limit = max.min(cap).min(ready);
        let dynamic = !matches!(policy, 0..=2 | 4..=6 | 8 | 9);
        let cut_batch = dynamic && policy != 7;
        let scarce = ready < consumers;
        let mut batch_depth = None;
        while tasks.len() < limit {
            if uniform {
                if let Some(i) = queue.ready.iter().position(eligible) {
                    tasks.push(queue.remove(i));
                } else {
                    break;
                }
                continue;
            }
            let best = queue
                .ready
                .iter()
                .enumerate()
                .filter(|(_, t)| eligible(t))
                .map(|(i, t)| {
                    let (score, gain) = if dynamic {
                        let gain = t.job.unlocks[t.node_id as usize].load(Ordering::Relaxed);
                        (rank(t.priority, gain, scarce), gain)
                    } else {
                        let depth = if matches!(policy, 0 | 9) {
                            0
                        } else {
                            t.priority
                        };
                        ((depth as usize, 0), 0)
                    };
                    (score, core::cmp::Reverse(i), gain)
                })
                .max();
            let Some((_, core::cmp::Reverse(pos), gain)) = best else {
                break;
            };
            let depth = queue.ready[pos].priority;
            // The runtime reports only after the whole batch. Never bury an
            // immediate unlock behind other work or mix shorter paths into it.
            if cut_batch && batch_depth.is_some_and(|d| d != depth || gain != 0) {
                break;
            }
            batch_depth = Some(depth);
            tasks.push(queue.remove(pos));
            if cut_batch && gain != 0 {
                break;
            }
        }

        if tasks.is_empty() {
            return taken;
        }

        let mut inflight = self.inflight.lock();
        for task in tasks {
            taken.push((task.job.user_token, task.node_id));
            inflight.push(task.receipt());
        }
        taken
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

impl DispatchState {
    fn push(&mut self, task: DirectTask) {
        self.frontier.on_ready(&task);
        self.ready.push(task);
    }

    fn remove(&mut self, i: usize) -> DirectTask {
        let task = self.ready.remove(i);
        self.frontier.on_take(&task);
        task
    }
}

// ── DirectInline 调度索引：活跃层和进程竞争历史 ─────────────────────────

impl FrontierState {
    fn wave_mut(&mut self, job: &GraphJob, depth: u32) -> &mut Wave {
        self.waves
            .iter_mut()
            .find(|w| w.pid == job.pid && w.token == job.user_token && w.depth == depth)
            .expect("ready node must have a live wave")
    }

    fn observe_pressure(&mut self, pid: u32, overlap: bool) {
        if let Some(i) = self.pressure.iter().position(|p| p.pid == pid) {
            if overlap {
                self.pressure[i].remaining_waves = PRESSURE_WAVES;
            } else {
                self.pressure[i].remaining_waves -= 1;
                if self.pressure[i].remaining_waves == 0 {
                    self.pressure.swap_remove(i);
                }
            }
        } else if overlap {
            // Advisory only: bound history even if a PID vanishes
            // through timeout rather than explicit retirement.
            if self.pressure.len() == PRESSURE_PIDS {
                self.pressure.remove(0);
            }
            self.pressure.push(ProcessPressure {
                pid,
                remaining_waves: PRESSURE_WAVES,
            });
        }
    }

    fn oldest_ready(&self, pid: u32) -> Option<u32> {
        self.waves
            .iter()
            .filter(|w| w.pid == pid && w.ready != 0)
            .min_by_key(|w| w.submit_seq)
            .map(|w| w.token)
    }

    fn preferred_counts(&self, pid: u32, graph: Option<u32>) -> (usize, usize) {
        self.waves
            .iter()
            .filter(|w| w.pid == pid && Some(w.token) == graph)
            .fold((0, 0), |(x, a), w| (x + w.x100, a + w.a100))
    }

    fn on_ready(&mut self, task: &DirectTask) {
        let wave = match self.waves.iter_mut().find(|w| {
            w.pid == task.job.pid && w.token == task.job.user_token && w.depth == task.priority
        }) {
            Some(w) => w,
            None => {
                // Observe overlap at publication, before the first take.
                // Age by new waves (not by polling rate or wall time).
                let overlap = self
                    .waves
                    .iter()
                    .any(|w| w.pid == task.job.pid && w.token != task.job.user_token);
                self.observe_pressure(task.job.pid, overlap);
                self.waves.push(Wave {
                    submit_seq: task.job.submit_seq,
                    pid: task.job.pid,
                    token: task.job.user_token,
                    depth: task.priority,
                    ready: 0,
                    running: 0,
                    urgent: 0,
                    peak: 0,
                    x100: 0,
                    a100: 0,
                });
                self.waves.last_mut().unwrap()
            }
        };
        wave.ready += 1;
        wave.x100 += usize::from(task.target == AiTargetHint::PREFER_X100);
        wave.a100 += usize::from(task.target == AiTargetHint::PREFER_A100);
        wave.peak = wave.peak.max(wave.ready);
        wave.urgent +=
            usize::from(task.job.unlocks[task.node_id as usize].load(Ordering::Relaxed) != 0);
    }

    fn on_take(&mut self, task: &DirectTask) {
        let w = self.wave_mut(&task.job, task.priority);
        w.ready -= 1;
        w.x100 -= usize::from(task.target == AiTargetHint::PREFER_X100);
        w.a100 -= usize::from(task.target == AiTargetHint::PREFER_A100);
        w.running += 1;
        w.urgent -=
            usize::from(task.job.unlocks[task.node_id as usize].load(Ordering::Relaxed) != 0);
    }

    fn finish(&mut self, pid: u32, token: u32, depth: u32) {
        let i = self
            .waves
            .iter()
            .position(|w| w.pid == pid && w.token == token && w.depth == depth)
            .unwrap();
        let w = &mut self.waves[i];
        w.running -= 1;
        if w.ready + w.running == 0 {
            self.waves.swap_remove(i);
        }
    }

    // Fast FIFO is equivalent to the P1 ranking only for tied, zero-gain
    // candidates across *all* graphs of this PID. Separate the cost of
    // ranking from the grain decision: a single graph can still batch.
    fn query(&self, pid: u32, graph: Option<u32>) -> FrontierInfo {
        let mut ready = 0;
        let mut depth = 0;
        let mut running_depth = 0;
        let mut uniform = true;
        let mut wide = false;
        let competing = self.pressure.iter().any(|p| p.pid == pid);
        for w in self
            .waves
            .iter()
            .filter(|w| w.pid == pid && graph.is_none_or(|token| w.token == token))
        {
            if w.running != 0 {
                running_depth = running_depth.max(w.depth);
            }
            if w.ready == 0 {
                continue;
            }
            uniform &= w.urgent == 0 && (ready == 0 || depth == w.depth);
            depth = w.depth;
            ready += w.ready;
            wide |= w.peak >= k3_aiUabi::K3_AI_MAX_TAKE;
        }
        FrontierInfo {
            ready,
            uniform: uniform && (wide || graph.is_some()) && running_depth <= depth,
            contention: competing && wide,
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
    take_direct_policy(pid, max, consumers, 3)
}

/// Per-request DirectInline selection; no global policy or changes to kernel workers.
/// 0: FIFO/1 (actual enqueue order); 1/4/5/6: static CP capped at 8/2/4/16;
/// 2: static CP with fair share; 3: P1; 7: P1 ranking and fair share only.
/// 8: static CP/1; 9: FIFO/8; 10: P1 with a single-claim fast path for wide waves.
/// 12/13: dynamic frontier on X100/A100 (internal IDs after hardware selection).
/// 14/15/16: graph FCFS on X100/unknown/A100. Hints require portable fallback.
/// Unknown selectors retain P1. Fixed caps never wait for a full batch.
/// FIFO refers to dequeue order: all policies share `order_ready`'s static
/// pre-sort of simultaneously ready nodes, not the original graph ID order.
pub fn take_direct_policy(pid: u32, max: usize, consumers: usize, policy: u32) -> Vec<(u32, u32)> {
    DIRECT_SCHEDULER.take(pid, max, consumers, policy)
}

/// 当前 pid 就绪的 DirectInline 节点数（供自适应批量/预测使用）。
pub fn direct_ready_count(pid: u32) -> usize {
    DIRECT_SCHEDULER.ready_count(pid)
}

/// 用户执行线程取一个就绪的 DirectInline 节点（按 pid 归属）。
///
/// 返回 `(user_token, node_id)`；没有就绪节点时返回 `None`。
pub fn take_direct_ready(pid: u32) -> Option<(u32, u32)> {
    take_direct_ready_batch(pid, 1).into_iter().next()
}

/// 当前 pid 是否有就绪的 DirectInline 节点（供阻塞等待的条件使用）。
pub fn has_direct_ready(pid: u32) -> bool {
    DIRECT_SCHEDULER.has_ready(pid)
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
    DIRECT_SCHEDULER.finish(&job, node_id)?;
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
    DIRECT_SCHEDULER.cancel_job(job);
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
    DIRECT_SCHEDULER.retire_process(pid);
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
    let expired = DIRECT_SCHEDULER.expired_jobs(now_ns);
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
                let mut q = DIRECT_SCHEDULER.dispatch.lock();
                for (t, target) in q.ready.iter_mut().zip([
                    AiTargetHint::PREFER_X100,
                    AiTargetHint::PREFER_A100,
                    AiTargetHint::PREFER_X100,
                    AiTargetHint::PREFER_A100,
                    AiTargetHint::PREFER_CPU,
                ]) {
                    t.target = target;
                }
                q.frontier.waves[0].x100 = 2;
                q.frontier.waves[0].a100 = 2;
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
    fn fcfs_skips_blocked_graph_then_restores_admission_order() {
        let _serial = REGISTRY_TEST.lock();
        for policy in [14, 15] {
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
            DIRECT_SCHEDULER.finish(&old, 0).unwrap();
            dispatch_ready(&old, old.complete_node(0));
            // Old sink queued *after* younger leaves; no batch mixing.
            assert_eq!(take(16), vec![(7, 1)]);
            assert_eq!(take(16).len(), 6);
            retire_process(old.pid);
        }
    }

    #[test]
    fn frontier_enters_mid_chain_and_forgets_after_drain() {
        let _serial = REGISTRY_TEST.lock();
        // One root -> 16 parallel nodes -> join -> sink. No static wide flag.
        let mut succ = vec![vec![17]; 19];
        succ[0] = (1..17).collect();
        succ[17] = vec![18];
        succ[18].clear();
        let mut deg = vec![1; 19];
        deg[0] = 0;
        deg[17] = 16;
        let job = enqueue_direct(deg, succ);
        assert_eq!(
            DIRECT_SCHEDULER
                .dispatch
                .lock()
                .frontier
                .query(job.pid, None),
            FrontierInfo {
                ready: 1,
                uniform: false,
                contention: false
            }
        );
        assert_eq!(take_direct_policy(job.pid, 16, 1, 12), vec![(7, 0)]);
        let finish = |id| {
            DIRECT_SCHEDULER.finish(&job, id).unwrap();
            dispatch_ready(&job, job.complete_node(id));
        };
        finish(0);
        assert_eq!(
            DIRECT_SCHEDULER
                .dispatch
                .lock()
                .frontier
                .query(job.pid, None),
            FrontierInfo {
                ready: 16,
                uniform: true,
                contention: false
            }
        );
        assert_eq!(take_direct_policy(job.pid, 1, 1, 12), vec![(7, 1)]);
        finish(1);
        assert_eq!(take_direct_policy(job.pid, 16, 3, 13).len(), 5);
        for id in 2..=6 {
            finish(id);
        }
        for id in 7..=15 {
            assert_eq!(take_direct_policy(job.pid, 1, 1, 12), vec![(7, id)]);
            finish(id);
        }
        assert_eq!(
            DIRECT_SCHEDULER
                .dispatch
                .lock()
                .frontier
                .query(job.pid, None),
            FrontierInfo {
                ready: 1,
                uniform: false,
                contention: false
            }
        ); // last pred urgent
        assert_eq!(take_direct_policy(job.pid, 16, 1, 12), vec![(7, 16)]);
        finish(16);
        assert_eq!(
            DIRECT_SCHEDULER
                .dispatch
                .lock()
                .frontier
                .query(job.pid, None),
            FrontierInfo {
                ready: 1,
                uniform: false,
                contention: false
            }
        );
        retire_process(job.pid);
        assert!(DIRECT_SCHEDULER.dispatch.lock().frontier.waves.is_empty());
    }

    #[test]
    fn frontier_respects_other_graph_critical_work_and_pid_isolation() {
        let _serial = REGISTRY_TEST.lock();
        let wave = enqueue_direct(vec![0; 32], vec![vec![]; 32]);
        let mut chain = job_with(vec![0, 1, 1], vec![vec![1], vec![2], vec![]]);
        let inner = Arc::get_mut(&mut chain).unwrap();
        inner.user_token = 8;
        inner.exec_paths.fill(AiExecPath::DIRECT_INLINE);
        JOBS.lock().push((chain.pid, 8, chain.clone()));
        dispatch_ready(&chain, vec![0]);
        assert!(take_direct_policy(999, 16, 1, 12).is_empty());
        assert_eq!(take_direct_policy(wave.pid, 16, 1, 12), vec![(8, 0)]);
        assert_eq!(
            DIRECT_SCHEDULER
                .dispatch
                .lock()
                .frontier
                .query(wave.pid, None),
            FrontierInfo {
                ready: 32,
                uniform: false,
                contention: true
            }
        );
        assert_eq!(take_direct_policy(wave.pid, 16, 1, 12), vec![(7, 0)]);
        fail_job(&chain);
        assert_eq!(
            DIRECT_SCHEDULER
                .dispatch
                .lock()
                .frontier
                .query(wave.pid, None),
            FrontierInfo {
                ready: 31,
                uniform: true,
                contention: true
            }
        );
        assert_eq!(take_direct_policy(wave.pid, 16, 1, 12).len(), 1);
        fail_job(&wave);
        for i in 1..=PRESSURE_WAVES {
            let next = enqueue_direct(vec![0; 32], vec![vec![]; 32]);
            let expected = if i == PRESSURE_WAVES { 16 } else { 1 };
            assert_eq!(take_direct_policy(next.pid, 16, 1, 12).len(), expected);
            fail_job(&next);
        }
        retire_process(wave.pid);
        assert!(DIRECT_SCHEDULER.dispatch.lock().frontier.waves.is_empty());
    }

    #[test]
    fn wide_wave_is_scoped_to_shallow_direct_graphs() {
        let mut paths = vec![AiExecPath::DIRECT_INLINE; 17];
        let mut degrees = vec![0; 17];
        degrees[16] = 16;
        let mut depths = vec![2; 17];
        depths[16] = 1;
        assert!(wide_frontier(&degrees, &depths, &paths));
        depths[0] = 3;
        assert!(!wide_frontier(&degrees, &depths, &paths));
        depths[0] = 2;
        paths[16] = AiExecPath::KERNEL_SCHEDULED;
        assert!(!wide_frontier(&degrees, &depths, &paths));
        paths[16] = AiExecPath::DIRECT_INLINE;
        degrees[0] = 1;
        assert!(!wide_frontier(&degrees, &depths, &paths));
    }

    #[test]
    fn wide_single_claim_is_pid_local_and_cancel_safe() {
        let _serial = REGISTRY_TEST.lock();
        let mut job = job_with(vec![0; 16], vec![vec![]; 16]);
        let inner = Arc::get_mut(&mut job).unwrap();
        inner.exec_paths.fill(AiExecPath::DIRECT_INLINE);
        inner.wide = true;
        JOBS.lock().push((job.pid, job.user_token, job.clone()));
        dispatch_ready(&job, (0..16).collect());
        assert!(take_direct_policy(999, 16, 1, 10).is_empty());
        assert!(take_direct_policy(job.pid, 0, 1, 10).is_empty());
        assert_eq!(take_direct_policy(job.pid, 16, 1, 10), vec![(7, 0)]);
        assert_eq!(direct_ready_count(job.pid), 15);
        assert!(
            DIRECT_SCHEDULER
                .inflight
                .lock()
                .iter()
                .any(|t| t.pid == job.pid && t.node_id == 0)
        );
        retire_process(job.pid);
        assert!(!has_direct_ready(job.pid));
        assert!(
            !DIRECT_SCHEDULER
                .inflight
                .lock()
                .iter()
                .any(|t| t.pid == job.pid)
        );
    }

    #[test]
    fn policy_caps_and_fair_shares_never_exceed_request() {
        let _serial = REGISTRY_TEST.lock();
        for (policy, expected) in [1, 8, 5, 5, 2, 4, 16, 5].into_iter().enumerate() {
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
        for policy in 0..=7 {
            let job = enqueue_direct(vec![0, 0, 1, 1], vec![vec![2], vec![], vec![3], vec![]]);
            assert_eq!(take_direct_ready(job.pid), Some((7, 0)));
            dispatch_ready(&job, job.complete_node(0));
            let expected = if policy == 0 { 1 } else { 2 };
            assert_eq!(
                take_direct_policy(job.pid, 1, 1, policy),
                vec![(7, expected)]
            );
            retire_process(job.pid);
        }
    }

    #[test]
    fn policy_ablation_separates_unlock_ranking_from_batch_cut() {
        let _serial = REGISTRY_TEST.lock();
        // 0,1 -> 3; 2 -> 4. Same depth, only 2 immediately unlocks a successor.
        for (policy, expected) in [
            (2, vec![(7, 0), (7, 1), (7, 2)]),
            (3, vec![(7, 2)]),
            (7, vec![(7, 2), (7, 0), (7, 1)]),
            (u32::MAX, vec![(7, 2)]),
        ] {
            let job = enqueue_direct(
                vec![0, 0, 0, 2, 1],
                vec![vec![3], vec![3], vec![4], vec![], vec![]],
            );
            assert_eq!(take_direct_policy(job.pid, 16, 1, policy), expected);
            retire_process(job.pid);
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
            wide: false,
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
        DIRECT_SCHEDULER.enqueue(&job, 0, 10);
        DIRECT_SCHEDULER.enqueue(&job, 1, 20);
        assert_eq!(take_direct_ready(job.pid), Some((7, 0)));
        assert!(DIRECT_SCHEDULER.expired_jobs(9).is_empty());
        assert_eq!(DIRECT_SCHEDULER.expired_jobs(20), vec![(job.pid, 7)]);
        reap(10, &|_| true);
        assert!(job.is_notified());
        assert!(!has_direct_ready(job.pid));
        assert!(DIRECT_SCHEDULER.expired_jobs(20).is_empty());
        assert!(DIRECT_SCHEDULER.dispatch.lock().frontier.waves.is_empty());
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
        assert_eq!(DIRECT_SCHEDULER.dispatch.lock().frontier.waves[0].urgent, 0);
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
                .inflight
                .lock()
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
