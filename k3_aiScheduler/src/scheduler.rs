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
//! - 全部节点完成、或任一节点失败时，回写 completion token（只回写一次）。
//!
//! 后端（`k3_run_kernel`）被要求对「不同节点并发执行」是安全的：同一张图里
//! 并行节点的输入输出 buffer 互不重叠，这一点由用户态 lowering 保证。

use crate::{K3SchedulerOps, kd_kring::TaskLink};
use alloc::sync::Arc;
use alloc::{collections::vec_deque::VecDeque, vec, vec::Vec};
use core::sync::atomic::{AtomicBool, Ordering};
use k3_aiUabi::AiGraphNode;
use k3_aiUabi::error::SchedulerErr;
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
    /// 按 node id 索引的节点副本；`None` 表示该 id 没有节点（正常不会出现）。
    nodes: Vec<Option<AiGraphNode>>,
    /// `succ[node_id]`：该节点的后继节点。
    succ: Vec<Vec<u32>>,
    /// 运行期状态。
    state: Mutex<GraphState>,
    /// completion 发送器，发出后置空，避免重复通知。
    complete_sender: Mutex<Option<Sender<'static>>>,
}

/// 全局 ready 队列里的一项：某个图的某个节点已就绪。
struct NodeTask {
    job: Arc<GraphJob>,
    node_id: u32,
}

/// 全局节点级 ready 队列，所有 worker 共享。
static NODE_QUEUE: Mutex<VecDeque<NodeTask>> = Mutex::new(VecDeque::new());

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
        if sender
            .try_send(&Message::notification(self.user_token))
            .is_ok()
        {
            error!(
                "task completed, token={}, success={}",
                self.user_token, success
            );
        } else {
            error!("Can't notificate caller! token={}", self.user_token);
        }
    }
}

/// 启动调度 worker（只启动一次）。
fn ensure_workers(caller: &dyn K3SchedulerOps) {
    if WORKERS_STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    for worker_id in 0..WORKER_COUNT {
        caller.spawn_thread(worker, worker_id);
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
    ensure_workers(caller.as_ref());

    let node_count = tasklink.ordered_nodes.len();
    let mut nodes: Vec<Option<AiGraphNode>> = vec![None; node_count];
    for node in tasklink.iter() {
        let id = node.node_id as usize;
        if id >= node_count {
            return Err(SchedulerErr::InvalidGraph);
        }
        nodes[id] = Some(*node);
    }

    let job = Arc::new(GraphJob {
        user_token,
        nodes,
        succ: tasklink.succ.clone(),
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

    // 收集所有入度为 0 的节点作为初始 ready 集合。
    let mut queue = NODE_QUEUE.lock();
    for (node_id, degree) in tasklink.indegree.iter().enumerate() {
        if *degree == 0 {
            queue.push_back(NodeTask {
                job: job.clone(),
                node_id: node_id as u32,
            });
        }
    }
    drop(queue);

    Ok(())
}

/// 常驻 worker：不断从全局 ready 队列取节点执行。
pub fn worker(worker_id: usize) {
    loop {
        let task = NODE_QUEUE.lock().pop_front();
        match task {
            Some(task) => execute_node(worker_id, task),
            // 队列为空时让出流水线；worker 数量固定，暂不做等待队列。
            None => core::hint::spin_loop(),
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
        let mut state = job.state.lock();
        job.notify(&mut state, false);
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
        let mut state = job.state.lock();
        job.notify(&mut state, false);
        return;
    }

    // 推进后继依赖；新就绪的节点先收在本地，放锁后再入全局队列，
    // 避免 state 锁与 NODE_QUEUE 锁嵌套。
    let mut newly_ready: Vec<u32> = Vec::new();
    {
        let mut state = job.state.lock();
        state.done += 1;
        for &next in &job.succ[node_id as usize] {
            let remaining = &mut state.remaining[next as usize];
            *remaining -= 1;
            if *remaining == 0 {
                newly_ready.push(next);
            }
        }
        if state.done == job.nodes.len() {
            job.notify(&mut state, true);
            return;
        }
    }

    error!(
        "k3_run_kernel success: worker={}, node_id={}",
        worker_id, node_id
    );

    if !newly_ready.is_empty() {
        let mut queue = NODE_QUEUE.lock();
        for next in newly_ready {
            queue.push_back(NodeTask {
                job: job.clone(),
                node_id: next,
            });
        }
    }
}
