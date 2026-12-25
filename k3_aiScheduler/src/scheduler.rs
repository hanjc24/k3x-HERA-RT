//! AI graph 调度器：依赖计数 + 全局 ready 队列 + 多 worker 并行。
//!
//! 原实现把整张图当成一条直链，由单个 worker 顺序跑完，`(a || b) -> d` 里的
//! 并行分支实际是串行的。这里改成按 DAG 语义执行：
//!
//! - 每个节点维护「剩余依赖数」；
//! - 依赖数为 0 的节点进入全局 ready 队列；
//! - `WORKER_COUNT` 个 worker 并发抢节点执行，绑定到不同 CPU（见内核侧
//!   `spawn_thread` 的亲和性选择）；
//! - 节点完成后递减后继的剩余依赖，依赖清零的后继入队；
//! - 全部节点完成、或任一节点失败时，回写 completion token（只回写一次）；
//! - 队列为空时 worker 阻塞等待（通过 `K3SchedulerOps::wait_for_work`），不再空转占 CPU。
//!
//! 后端（`k3_run_kernel`）被要求对「不同节点并发执行」是安全的：同一张图里
//! 并行节点的输入输出 buffer 互不重叠，这一点由用户态 lowering 保证。

use crate::{K3SchedulerOps, kd_kring::TaskLink};
use alloc::sync::Arc;
use alloc::{collections::vec_deque::VecDeque, vec, vec::Vec};
use core::sync::atomic::{AtomicBool, Ordering};
use k3_aiUabi::error::SchedulerErr;
use k3_aiUabi::{AiExecPath, AiGraphNode};
use k3_kernel_backend::k3_run_kernel;
use log::error;
use ov_channels::{Message, Sender};
use spin::Mutex;

/// 同时运行的调度 worker 数量。
///
/// 每个 worker 会被内核绑到不同的 CPU（K3 上优先用 A100 核），所以这个数也是
/// 一张图最多能并行执行多少个节点。
pub const WORKER_COUNT: usize = 4;

/// 一张图执行期间的共享状态，所有 worker 通过 `GraphJob::state` 竞争它。
struct GraphState {
    /// `remaining[node_id]`：该节点还有多少未满足的前驱。
    remaining: Vec<usize>,
    /// 已完成节点数。
    done: usize,
    /// completion 是否已经回写过（保证只回写一次）。
    notified: bool,
}

/// 一张图的执行上下文，被多个 worker 共享。
struct GraphJob {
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
    /// 运行期状态。
    state: Mutex<GraphState>,
    /// completion 发送器，发出后置空，避免重复通知。
    complete_sender: Mutex<Option<Sender<'static>>>,
}

/// 全局 ready 队列里的一项：某个图的某个节点已就绪。
struct NodeTask {
    job: Arc<GraphJob>,
    node_id: u32,
    /// 关键路径长度（越大越先执行）。
    priority: u32,
}

/// 全局节点级 ready 队列，所有 worker 共享（只放 KernelScheduled 节点）。
/// 用 Vec 保存，出队时按 priority 取最大（同优先级按入队先后）。
static NODE_QUEUE: Mutex<Vec<NodeTask>> = Mutex::new(Vec::new());

/// 一个已就绪、等待用户态执行线程来取的 DirectInline 节点。
struct DirectTask {
    pid: u32,
    user_token: u32,
    node_id: u32,
    /// 关键路径长度（越大越先派发）。
    priority: u32,
    /// 该节点允许的最晚完成时刻（单调纳秒；0 表示不设超时）。
    deadline_ns: u64,
}

/// 已被用户执行线程取走、但还没回报完成的 DirectInline 节点。
struct InFlight {
    pid: u32,
    user_token: u32,
    node_id: u32,
    deadline_ns: u64,
}

/// 就绪的 DirectInline 节点队列（照提交进程 pid 归属）。
/// 出队时按 priority 取最大（同优先级按入队先后）。
static DIRECT_QUEUE: Mutex<Vec<DirectTask>> = Mutex::new(Vec::new());

/// 已被用户线程取走、尚未回报完成的 DirectInline 节点。
static INFLIGHT: Mutex<Vec<InFlight>> = Mutex::new(Vec::new());

/// DirectInline 节点的默认超时（2 秒）。超时后整张图按失败结束。
pub const DIRECT_INLINE_TIMEOUT_NS: u64 = 2_000_000_000;

/// 正在执行中的图：`(pid, user_token, job)`，供用户态回报完成时按 token 找回 job。
static JOBS: Mutex<Vec<(u32, u32, Arc<GraphJob>)>> = Mutex::new(Vec::new());

/// 启动 worker 用的平台操作对象（在第一次提交时保存，worker 用它的等待/唤醒接口）。
static SCHED_OPS: Mutex<Option<Arc<dyn K3SchedulerOps>>> = Mutex::new(None);

/// worker 是否已经启动。
static WORKERS_STARTED: AtomicBool = AtomicBool::new(false);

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
        if sender.try_send(&Message::data(&payload)).is_ok() {
            error!(
                "task completed, token={}, success={}",
                self.user_token, success
            );
        } else {
            error!("Can't notificate caller! token={}", self.user_token);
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
            let remaining = &mut state.remaining[next as usize];
            *remaining -= 1;
            if *remaining == 0 {
                newly_ready.push(next);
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

/// 初始 ready 集合：所有入度为 0 的节点。
fn initial_ready(indegree: &[usize]) -> Vec<u32> {
    indegree
        .iter()
        .enumerate()
        .filter(|(_, degree)| **degree == 0)
        .map(|(node_id, _)| node_id as u32)
        .collect()
}

/// 取当前保存的平台操作对象。
fn current_ops() -> Option<Arc<dyn K3SchedulerOps>> {
    SCHED_OPS.lock().clone()
}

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

/// 按执行路径派发就绪节点：KernelScheduled 进内核 worker 队列，DirectInline 进用户执行队列。
fn dispatch_ready(job: &Arc<GraphJob>, ready: Vec<u32>) {
    if ready.is_empty() {
        return;
    }
    // DirectInline 节点从派发时刻开始计时；没有时钟就退化成不设超时。
    let deadline_ns = current_ops()
        .map(|ops| ops.now_ns().saturating_add(DIRECT_INLINE_TIMEOUT_NS))
        .unwrap_or(0);
    for node_id in order_ready(job, ready) {
        let path = job.exec_paths[node_id as usize];
        let priority = job.priority.get(node_id as usize).copied().unwrap_or(0);
        if path == AiExecPath::DIRECT_INLINE {
            DIRECT_QUEUE.lock().push(DirectTask {
                pid: job.pid,
                user_token: job.user_token,
                node_id,
                priority,
                deadline_ns,
            });
        } else {
            NODE_QUEUE.lock().push(NodeTask {
                job: job.clone(),
                node_id,
                priority,
            });
        }
    }
    if let Some(ops) = current_ops() {
        ops.notify_workers();
    }
}

/// 图结束后从注册表移除（按 Arc 身份，避免误删同 token 的新图）。
fn unregister_job(job: &Arc<GraphJob>) {
    let mut jobs = JOBS.lock();
    jobs.retain(|(_, _, entry)| !Arc::ptr_eq(entry, job));
}

/// 启动调度 worker（只启动一次）。
fn ensure_workers(ops: &Arc<dyn K3SchedulerOps>) {
    if WORKERS_STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    *SCHED_OPS.lock() = Some(ops.clone());
    for worker_id in 0..WORKER_COUNT {
        ops.spawn_thread(worker, worker_id);
    }
    error!("scheduler initialized: {} worker(s) started", WORKER_COUNT);
}

/// 内核提交入口：把一张图拆成节点级任务，投递到全局 ready 队列。
///
/// `'k_graph'` 为内核 vdso 里的图数据；这里只使用已经内核私有化的 `TaskLink`。
pub fn run_graph(
    user_token: u32,
    caller: alloc::boxed::Box<dyn K3SchedulerOps>,
    complete_sender: Sender<'static>,
    tasklink: TaskLink,
) -> Result<(), SchedulerErr> {
    let ops: Arc<dyn K3SchedulerOps> = Arc::from(caller);
    ensure_workers(&ops);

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
    let job = Arc::new(GraphJob {
        user_token,
        pid: tasklink.pid,
        nodes,
        succ: tasklink.succ.clone(),
        exec_paths,
        priority,
        state: Mutex::new(GraphState {
            remaining: tasklink.indegree.clone(),
            done: 0,
            notified: false,
        }),
        complete_sender: Mutex::new(Some(complete_sender)),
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
        jobs.push((job.pid, job.user_token, job.clone()));
    }

    // 把所有入度为 0 的节点按执行路径派发。
    dispatch_ready(&job, initial_ready(&tasklink.indegree));

    Ok(())
}

/// 从内核 ready 队列取优先级最高的任务（同优先级按入队先后）。
fn pop_kernel_task() -> Option<NodeTask> {
    let mut queue = NODE_QUEUE.lock();
    let pos = queue
        .iter()
        .enumerate()
        .max_by_key(|(i, task)| (task.priority, core::cmp::Reverse(*i)))
        .map(|(i, _)| i)?;
    Some(queue.remove(pos))
}

/// 常驻 worker：不断从全局 ready 队列取节点执行。
pub fn worker(worker_id: usize) {
    loop {
        let task = pop_kernel_task();
        match task {
            Some(task) => execute_node(worker_id, task),
            // 队列为空：阻塞等待新节点入队，不再空转占用 CPU。
            None => match current_ops() {
                Some(ops) => ops.wait_for_work(&|| !NODE_QUEUE.lock().is_empty()),
                None => core::hint::spin_loop(),
            },
        }
    }
}

/// 执行单个节点，并在完成后推进后继节点的依赖计数。
fn execute_node(worker_id: usize, task: NodeTask) {
    let job = task.job;
    let node_id = task.node_id;

    let Some(node) = job.nodes[node_id as usize] else {
        error!(
            "scheduler: node_id={} 不在图里，丢弃 token={}",
            node_id, job.user_token
        );
        job.fail();
        if job.is_notified() {
            unregister_job(&job);
        }
        return;
    };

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
        job.fail();
        if job.is_notified() {
            unregister_job(&job);
        }
        return;
    }

    error!(
        "k3_run_kernel success: worker={}, node_id={}",
        worker_id, node_id
    );

    // 推进后继依赖，并按执行路径派发新就绪的节点。
    let newly_ready = job.complete_node(node_id);
    dispatch_ready(&job, newly_ready);

    if job.is_notified() {
        unregister_job(&job);
    }
}

/// 按 `(pid, token)` 查找进行中的图。
fn find_job(pid: u32, user_token: u32) -> Option<Arc<GraphJob>> {
    JOBS.lock()
        .iter()
        .find(|(p, t, _)| *p == pid && *t == user_token)
        .map(|(_, _, job)| job.clone())
}

/// 让一张图按失败结束，并清理它残留的 DirectInline 任务 / in-flight 记录。
fn fail_job(job: &Arc<GraphJob>) {
    let (pid, user_token) = (job.pid, job.user_token);
    // A snapshot may outlive its token. Keep the registry stable until old
    // queue entries are removed, before publishing the failure to the caller.
    let jobs = JOBS.lock();
    if !jobs.iter().any(|(_, _, current)| Arc::ptr_eq(current, job)) {
        return;
    }
    DIRECT_QUEUE
        .lock()
        .retain(|t| !(t.pid == pid && t.user_token == user_token));
    INFLIGHT
        .lock()
        .retain(|t| !(t.pid == pid && t.user_token == user_token));
    drop(jobs);
    job.fail();
    unregister_job(job);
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
    let mut expired: Vec<(u32, u32)> = {
        let queue = DIRECT_QUEUE.lock();
        queue
            .iter()
            .filter(|t| t.deadline_ns != 0 && t.deadline_ns <= now_ns)
            .map(|t| (t.pid, t.user_token))
            .collect()
    };
    {
        let inflight = INFLIGHT.lock();
        expired.extend(
            inflight
                .iter()
                .filter(|t| t.deadline_ns != 0 && t.deadline_ns <= now_ns)
                .map(|t| (t.pid, t.user_token)),
        );
    }
    expired.sort_unstable();
    expired.dedup();
    for (pid, token, job) in snapshot {
        if expired.binary_search(&(pid, token)).is_ok() {
            fail_job(&job);
        }
    }
}

/// 取至多 `max` 个当前 pid 的就绪 DirectInline 节点（FIFO）。
pub fn take_direct_ready_batch(pid: u32, max: usize) -> Vec<(u32, u32)> {
    let mut taken = Vec::new();
    if max == 0 {
        return taken;
    }

    let mut tasks = Vec::new();
    {
        let mut queue = DIRECT_QUEUE.lock();
        while tasks.len() < max {
            // 该 pid 下优先级最高者；同优先级取最早入队的（Reverse(index) 取 max）。
            let pos = queue
                .iter()
                .enumerate()
                .filter(|(_, task)| task.pid == pid)
                .max_by_key(|(i, task)| (task.priority, core::cmp::Reverse(*i)))
                .map(|(i, _)| i);
            let Some(pos) = pos else {
                break;
            };
            tasks.push(queue.remove(pos));
        }
    }

    if tasks.is_empty() {
        return taken;
    }

    let mut inflight = INFLIGHT.lock();
    for task in tasks {
        taken.push((task.user_token, task.node_id));
        inflight.push(InFlight {
            pid: task.pid,
            user_token: task.user_token,
            node_id: task.node_id,
            deadline_ns: task.deadline_ns,
        });
    }
    taken
}

/// 当前 pid 就绪的 DirectInline 节点数（供自适应批量/预测使用）。
pub fn direct_ready_count(pid: u32) -> usize {
    DIRECT_QUEUE.lock().iter().filter(|t| t.pid == pid).count()
}

/// 用户执行线程取一个就绪的 DirectInline 节点（按 pid 归属）。
///
/// 返回 `(user_token, node_id)`；没有就绪节点时返回 `None`。
pub fn take_direct_ready(pid: u32) -> Option<(u32, u32)> {
    take_direct_ready_batch(pid, 1).into_iter().next()
}

/// 当前 pid 是否有就绪的 DirectInline 节点（供阻塞等待的条件使用）。
pub fn has_direct_ready(pid: u32) -> bool {
    DIRECT_QUEUE.lock().iter().any(|t| t.pid == pid)
}

/// 用户执行线程回报一个 DirectInline 节点完成（`success=false` 表示失败）。
pub fn complete_direct_node(
    pid: u32,
    user_token: u32,
    node_id: u32,
    success: bool,
) -> Result<(), SchedulerErr> {
    let job = find_job(pid, user_token).ok_or(SchedulerErr::InvalidGraph)?;

    // 节点已经被用户线程取走并开始执行：从 INFLIGHT 中移除。
    INFLIGHT
        .lock()
        .retain(|t| !(t.pid == pid && t.user_token == user_token && t.node_id == node_id));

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
        let newly_ready = job.complete_node(node_id);
        dispatch_ready(&job, newly_ready);
    } else {
        job.fail();
    }

    if job.is_notified() {
        unregister_job(&job);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job_with(indegree: Vec<usize>, succ: Vec<Vec<u32>>) -> Arc<GraphJob> {
        let node_count = indegree.len();
        let priority = compute_priority(&succ).expect("test graph should be a DAG");
        Arc::new(GraphJob {
            user_token: 7,
            pid: 1,
            nodes: vec![None; node_count],
            succ,
            exec_paths: vec![AiExecPath::KERNEL_SCHEDULED; node_count],
            priority,
            state: Mutex::new(GraphState {
                remaining: indegree,
                done: 0,
                notified: false,
            }),
            complete_sender: Mutex::new(None),
        })
    }

    #[test]
    fn reap_checks_liveness_unlocked_and_skips_reused_token() {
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
        reap(0, &|_| false);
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
