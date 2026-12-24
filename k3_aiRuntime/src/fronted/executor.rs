//! DirectInline 用户态执行器。
//!
//! 把“取节点 → 执行 → 批量回报”的循环和自适应批量策略收进 runtime，调用者只需要
//! 提供“怎么执行一个节点”（`run_node(user_token, node_id) -> success`）。
//!
//! 循环基于 `NODE_STEP`：一次系统调用里先回报上一批完成、再取下一批节点；没有节点时
//! 阻塞在内核 `WaitQueue` 里，不产生空闲轮询。

use std::{
    fs::File,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::Duration,
};

use k3_aiUabi::K3_AI_MAX_TAKE;
use k3_aiUabi::error::AiRuntimeErr;

use super::kd_uring::{node_step, start_executors, stop_executors};

/// DirectInline 执行器的批量策略。
#[derive(Clone, Copy, Debug)]
pub struct ExecutorPolicy {
    /// 单线程执行器：总是尽量取满 `max_batch`。
    greedy: bool,
    /// 单次 `NODE_STEP` 最多取回的节点数（1..=K3_AI_MAX_TAKE）。
    max_batch: usize,
}

impl ExecutorPolicy {
    /// 多线程执行器：默认一次只取 1 个；上一轮看到还有剩余就绪节点且没有其它
    /// 等待者时，才把批量提高到 `max_batch`（节点多、没人等 → 大 batch）。
    pub fn multi_thread() -> Self {
        Self {
            greedy: false,
            max_batch: K3_AI_MAX_TAKE,
        }
    }

    /// 单线程执行器：总是尽量取满 `max_batch`（高吞吐）。
    pub fn single_thread() -> Self {
        Self {
            greedy: true,
            max_batch: K3_AI_MAX_TAKE,
        }
    }

    /// 设置单次最多取回的节点数（会被截断到 `1..=K3_AI_MAX_TAKE`）。
    pub fn with_max_batch(mut self, max_batch: usize) -> Self {
        self.max_batch = max_batch.clamp(1, K3_AI_MAX_TAKE);
        self
    }

    /// 根据上一轮内核给出的提示决定这一轮最多取几个。
    fn max_take(self, ready_hint: u32, waiters_hint: u32) -> usize {
        if self.greedy || (ready_hint > 0 && waiters_hint == 0) {
            self.max_batch
        } else {
            1
        }
    }
}

/// 一个执行线程运行期间的统计。
#[derive(Clone, Copy, Debug, Default)]
pub struct ExecutorStats {
    /// 单次 `NODE_STEP` 最多取回的节点数。
    pub max_taken: usize,
    /// `NODE_STEP` 调用次数。
    pub steps: u64,
    /// 执行过的节点数。
    pub nodes: u64,
}

/// 运行一个 DirectInline 执行循环，直到收到停止（`stopped` 置位并被
/// `stop_executors` 唤醒）。
///
/// `run_node(user_token, node_id)` 在用户态执行一个节点，返回 `true` 表示成功。
/// 完成结果会在下一次 `NODE_STEP` 里批量回报。
pub fn run_executor<F>(
    dev: &File,
    stopped: &AtomicBool,
    policy: ExecutorPolicy,
    mut run_node: F,
) -> ExecutorStats
where
    F: FnMut(u32, u32) -> bool,
{
    let mut stats = ExecutorStats::default();
    let mut pending: Vec<(u32, u32, bool)> = Vec::new();
    let mut ready_hint: u32 = 0;
    let mut waiters_hint: u32 = 0;

    loop {
        let stopping = stopped.load(Ordering::Relaxed);
        let max_take = if stopping {
            0
        } else {
            policy.max_take(ready_hint, waiters_hint)
        };
        let timeout = if stopping { Some(Duration::ZERO) } else { None };

        let res = match node_step(dev, &pending, max_take, timeout) {
            Ok(res) => res,
            Err(_) => {
                if stopping {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
        };
        stats.steps += 1;
        pending.clear();
        ready_hint = res.ready_hint;
        waiters_hint = res.waiters_hint;

        if res.taken.is_empty() {
            if stopping {
                break;
            }
            continue;
        }

        stats.max_taken = stats.max_taken.max(res.taken.len());
        for (user_token, node_id) in res.taken {
            let ok = run_node(user_token, node_id);
            stats.nodes += 1;
            pending.push((user_token, node_id, ok));
        }
    }

    stats
}

/// 在后台启动 `threads` 个执行线程；每个线程各自调用 [`run_executor`]。
///
/// 会先调用 `start_executors` 清除当前进程的停止标志。用 [`shutdown_executors`]
/// 停止并回收它们。
pub fn spawn_executors<F>(
    dev: &File,
    threads: usize,
    policy: ExecutorPolicy,
    stopped: Arc<AtomicBool>,
    run_node: F,
) -> Result<Vec<JoinHandle<ExecutorStats>>, AiRuntimeErr>
where
    F: Fn(u32, u32) -> bool + Send + Sync + 'static,
{
    start_executors(dev)?;
    let run_node: Arc<dyn Fn(u32, u32) -> bool + Send + Sync> = Arc::new(run_node);
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let dev = dev
            .try_clone()
            .map_err(|_| AiRuntimeErr::DeviceOpenFailed)?;
        let stopped = stopped.clone();
        let run_node = run_node.clone();
        handles.push(std::thread::spawn(move || {
            run_executor(&dev, &stopped, policy, move |token, node_id| {
                run_node(token, node_id)
            })
        }));
    }
    Ok(handles)
}

/// 停止执行线程并等待它们退出，返回每个线程的统计。
pub fn shutdown_executors(
    dev: &File,
    stopped: &AtomicBool,
    handles: Vec<JoinHandle<ExecutorStats>>,
) -> Vec<ExecutorStats> {
    stopped.store(true, Ordering::Relaxed);
    let _ = stop_executors(dev);
    handles
        .into_iter()
        .filter_map(|handle| handle.join().ok())
        .collect()
}
