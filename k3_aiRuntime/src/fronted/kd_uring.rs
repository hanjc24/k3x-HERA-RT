//! k3 ai runtime 的最小 channel 建立与 graph 提交通路。
//!
//! 当前约定：
//! - channel 共享内存由用户态用 `mmap(MAP_SHARED | MAP_ANONYMOUS)` 建立
//! - `/dev/k3_airunner` 的 `BUILD_CHANNEL` 负责让内核验证并保活这块共享区
//! - graph submit 仍然走单独的 ioctl

use std::collections::VecDeque;
use std::{
    fs::{File, OpenOptions},
    io,
    mem::size_of,
    os::{
        fd::AsRawFd,
        raw::{c_int, c_ulong, c_void},
    },
    ptr,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use crate::fronted::{AI_ABI_VERSION, AiGraphSubmitEntry};
use k3_aiUabi::error::AiRuntimeErr;
use k3_aiUabi::*;
use lazy_static::lazy_static;
use ov_channels::{ChannelId, Message, Receiver, Sender, SharedMemory};

// 共享内存请求/返回参数。
// 用户传入自己 mmap 出来的共享区地址和大小，内核校验它是否是 shared backend，
// 然后把对应 SharedPages 保活并回填 pid / flags 等元信息。
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct K3AiChannelBuildParam {
    pub user_va: u64,
    pub size_bytes: u64,
    pub channel_count: u32,
    pub flags: u32,
    pub owner_pid: u32,
    pub reserved0: u32,
    pub reserved1: u64,
}

const _: () = assert!(core::mem::size_of::<K3AiChannelBuildParam>() == 40);

// 用户态保存下来的共享区句柄。
// `memory` 持有这段 mmap，避免 build_channel 返回后就丢失。
pub struct ChannelMemory {
    pub user_va: usize,
    pub size_bytes: usize,
    _memory: Arc<MmapMemory>,
}

pub struct UringChannel {
    dev: File,
    pub shared: ChannelMemory,
    graph_sender: Option<Sender<'static>>,
    complete_reciver: Option<Receiver<'static>>,
}

impl UringChannel {
    /// 复制一份设备 fd，供多线程执行器（DirectInline 的 TAKE_READY / COMPLETE_NODE）使用。
    pub fn try_clone_dev(&self) -> Result<File, AiRuntimeErr> {
        self.dev
            .try_clone()
            .map_err(|_| AiRuntimeErr::DeviceOpenFailed)
    }
}

// 当前进程先只允许建立一个 channel，共享区一直保留到进程退出。
lazy_static! {
    static ref CHANNEL_MEMORY: Mutex<Option<Arc<MmapMemory>>> = Mutex::new(None);
    /// 已被某个 `wait_graph_complete` 读到、但属于其它 token 的 completion。
    /// 留着等对应等待者来取，避免多个图同时在飞时丢通知。
    static ref PENDING_COMPLETIONS: Mutex<VecDeque<(u32, u32)>> = Mutex::new(VecDeque::new());
}

/// 从一条 completion 消息里解析 `(token, status)`。
fn completion_from_message(msg: &Message) -> Option<(u32, u32)> {
    if let Some(token) = msg.as_notification() {
        return Some((token, 0));
    }
    let payload = msg.as_data()?;
    if payload.len() < 8 {
        return None;
    }
    let token = u32::from_le_bytes(payload[0..4].try_into().unwrap());
    let status = u32::from_le_bytes(payload[4..8].try_into().unwrap());
    Some((token, status))
}

/// 取走已经缓存的某个 token 的 completion。
fn take_pending_completion(user_token: u32) -> Option<u32> {
    let mut pending = PENDING_COMPLETIONS
        .lock()
        .expect("pending completion mutex poisoned");
    let pos = pending.iter().position(|(token, _)| *token == user_token)?;
    pending.remove(pos).map(|(_, status)| status)
}

unsafe extern "C" {
    fn ioctl(fd: c_int, request: c_ulong, arg: usize) -> c_int;
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: isize,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
}

const PROT_READ: c_int = 0x1;
const PROT_WRITE: c_int = 0x2;
const MAP_SHARED: c_int = 0x01;
const MAP_ANONYMOUS: c_int = 0x20;
const MAP_FAILED: *mut c_void = !0 as *mut c_void;

// 持有 mmap 映射，Drop 时自动 munmap。
pub(crate) struct MmapMemory {
    pub(crate) ptr: *mut u8,
    pub(crate) len: usize,
}

unsafe impl Send for MmapMemory {}
unsafe impl Sync for MmapMemory {}

impl Drop for MmapMemory {
    fn drop(&mut self) {
        unsafe {
            let _ = munmap(self.ptr.cast::<c_void>(), self.len);
        }
    }
}

impl MmapMemory {
    /// 建立一段 MAP_SHARED anonymous 内存，供 channel/tensor 交给内核保活和映射。
    pub(crate) fn new_shared(len: usize) -> io::Result<Self> {
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "mmap length is zero",
            ));
        }

        let ptr = unsafe {
            mmap(
                ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == MAP_FAILED {
            return Err(io::Error::last_os_error());
        }

        Ok(Self {
            ptr: ptr.cast::<u8>(),
            len,
        })
    }

    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.ptr.cast_const()
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

/// 打开 `/dev/k3_airunner`，mmap 共享内存并通过 `BUILD_CHANNEL` ioctl 让内核保活。
pub fn build_channel() -> Result<UringChannel, AiRuntimeErr> {
    let dev = OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/k3_airunner")
        .map_err(|_| AiRuntimeErr::DeviceOpenFailed)?;

    let shared_size = size_of::<SharedMemory<K3_CHANNEL_COUNT>>();
    let mut memory = MmapMemory::new_shared(shared_size).map_err(|_| AiRuntimeErr::MmapFailed)?;
    let shared_ptr = memory.as_mut_ptr().cast::<c_void>();

    let shm = unsafe { &*(shared_ptr as *const SharedMemory<K3_CHANNEL_COUNT>) };
    shm.init();

    let mut build_param = K3AiChannelBuildParam {
        user_va: shared_ptr as usize as u64,
        size_bytes: shared_size as u64,
        channel_count: K3_CHANNEL_COUNT as u32,
        flags: 0,
        owner_pid: 0,
        reserved0: 0,
        reserved1: 0,
    };

    let ret = unsafe {
        ioctl(
            dev.as_raw_fd(),
            K3_AI_IOC_BUILD_CHANNEL as c_ulong,
            (&mut build_param as *mut K3AiChannelBuildParam) as usize,
        )
    };
    if ret < 0 {
        return Err(AiRuntimeErr::IoctlFailed);
    }

    let memory = Arc::new(memory);

    let shared = ChannelMemory {
        user_va: shared_ptr as usize,
        size_bytes: shared_size,
        _memory: memory.clone(),
    };

    {
        let mut slot = CHANNEL_MEMORY
            .lock()
            .expect("channel memory mutex poisoned");
        *slot = Some(memory);
    }

    let shm = unsafe { ov_channels::SharedMemory::<K3_CHANNEL_COUNT>::at(shared_ptr as usize) };
    let sender_channel_0 = shm
        .sender(ChannelId::new(K3_CHANNEL_SNEDERID))
        .map_err(|_| AiRuntimeErr::ChannelNotInitialized)?;
    let reciver_channel_1 = shm
        .receiver(ChannelId::new(K3_CHANNEL_RECIVERID))
        .map_err(|_| AiRuntimeErr::ChannelNotInitialized)?;

    Ok(UringChannel {
        dev,
        shared,
        graph_sender: Some(sender_channel_0),
        complete_reciver: Some(reciver_channel_1),
    })
}

/// 用户接口
/// 提交 graph 描述。当前仍然只通过 ioctl 把 `AiGraphSubmitEntry` 指针传给内核。
pub fn submit_graph(
    channel: &UringChannel,
    graph_entry: &AiGraphSubmitEntry,
) -> Result<(), AiRuntimeErr> {
    let va = channel.shared.user_va;

    if va == 0
        || channel.shared.size_bytes == 0
        || channel.shared._memory.len == 0
        || channel.shared._memory.ptr.is_null()
    {
        return Err(AiRuntimeErr::InvalidInput);
    }

    if graph_entry.abi_version != AI_ABI_VERSION {
        return Err(AiRuntimeErr::InvalidAbiVersion);
    }

    let sender = channel
        .graph_sender
        .ok_or(AiRuntimeErr::ChannelNotInitialized)?;

    let data = graph_entry
        .to_le_byte()
        .ok_or(AiRuntimeErr::SerializeFailed)?;
    sender
        .try_send(&Message::data(data))
        .map_err(|_| AiRuntimeErr::SendFailed)?;

    let ret = unsafe {
        ioctl(
            channel.dev.as_raw_fd(),
            K3_AI_IOC_SUBMIT_GRAPH as c_ulong,
            graph_entry as *const _ as usize,
        )
    };
    if ret < 0 {
        return Err(AiRuntimeErr::IoctlFailed);
    }

    Ok(())
}

/// 等待 completion 时默认的超时时间。
pub const DEFAULT_COMPLETION_TIMEOUT: Duration = Duration::from_secs(30);

/// 轮询 completion ring 的间隔。
///
/// ov-channels 只提供 `try_recv`，没有阻塞式接收，所以这里只能轮询；但不再用
/// `yield_now()` 空转（那会把 CPU 占满），而是短睡眠，CPU 占用接近 0。
const COMPLETION_POLL_INTERVAL: Duration = Duration::from_millis(1);

/// 等待 graph 完成，使用默认超时 [`DEFAULT_COMPLETION_TIMEOUT`]。
///
/// 超时返回 [`AiRuntimeErr::Timeout`]，而不是永久挂起。
pub fn wait_graph_complete(
    graph_entry: &AiGraphSubmitEntry,
    channel: &UringChannel,
) -> Result<(), AiRuntimeErr> {
    wait_graph_complete_timeout(graph_entry, channel, DEFAULT_COMPLETION_TIMEOUT)
}

/// 等待 graph 完成，最多等 `timeout`。
///
/// 语义：
/// - 在 completion ring 里匹配到 `user_token` 的 notification 就返回 `Ok(())`；
/// - 其他 token 的通知会被消费掉（当前不支持多个图并发等待，先保持原有行为）；
/// - 到时间还没等到就返回 [`AiRuntimeErr::Timeout`]，不会无限挂起。
pub fn wait_graph_complete_timeout(
    graph_entry: &AiGraphSubmitEntry,
    channel: &UringChannel,
    timeout: Duration,
) -> Result<(), AiRuntimeErr> {
    let reciver = channel
        .complete_reciver
        .ok_or(AiRuntimeErr::ChannelNotInitialized)?;

    let deadline = Instant::now() + timeout;
    loop {
        // 先看有没有之前被别的等待者缓存下来的 completion。
        if let Some(status) = take_pending_completion(graph_entry.user_token) {
            return if status == 0 {
                Ok(())
            } else {
                Err(AiRuntimeErr::ExecutionFailed)
            };
        }

        // 一次把 ring 里现有的消息都看一遍，避免每条通知都睡一次。
        while let Some(msg) = reciver.try_recv() {
            let Some((token, status)) = completion_from_message(&msg) else {
                continue;
            };
            if token == graph_entry.user_token {
                return if status == 0 {
                    Ok(())
                } else {
                    Err(AiRuntimeErr::ExecutionFailed)
                };
            }
            // 其它图的 completion：缓存起来，别丢。
            PENDING_COMPLETIONS
                .lock()
                .expect("pending completion mutex poisoned")
                .push_back((token, status));
        }

        let now = Instant::now();
        if now >= deadline {
            return Err(AiRuntimeErr::Timeout);
        }
        let remaining = deadline - now;
        std::thread::sleep(COMPLETION_POLL_INTERVAL.min(remaining));
    }
}

/// DirectInline：用户执行线程取一个就绪节点。
///
/// 内核 `TAKE_READY` 在 `timeout` 内没有就绪节点时返回 `WouldBlock`，这里映射成
/// `Ok(None)`；其他错误也先按"没取到"处理（v1 原型）。
pub fn take_ready(dev: &File, timeout: Duration) -> Result<Option<(u32, u32)>, AiRuntimeErr> {
    let mut param = K3AiTakeReadyParam {
        timeout_us: timeout.as_micros().min(u32::MAX as u128) as u32,
        ..Default::default()
    };
    let ret = unsafe {
        ioctl(
            dev.as_raw_fd(),
            K3_AI_IOC_TAKE_READY as c_ulong,
            (&mut param as *mut K3AiTakeReadyParam) as usize,
        )
    };
    if ret < 0 {
        return Ok(None);
    }
    Ok(Some((param.user_token, param.node_id)))
}

/// DirectInline：用户执行线程阻塞等一个就绪节点，直到有新节点或被 `wake_executors` 唤醒。
///
/// 没有节点时线程睡在内核 WaitQueue 里，不产生周期性 syscall。
pub fn take_ready_block(dev: &File) -> Result<Option<(u32, u32)>, AiRuntimeErr> {
    let mut param = K3AiTakeReadyParam {
        timeout_us: K3_AI_TAKE_READY_WAIT_FOREVER,
        ..Default::default()
    };
    let ret = unsafe {
        ioctl(
            dev.as_raw_fd(),
            K3_AI_IOC_TAKE_READY as c_ulong,
            (&mut param as *mut K3AiTakeReadyParam) as usize,
        )
    };
    if ret < 0 {
        return Ok(None);
    }
    Ok(Some((param.user_token, param.node_id)))
}

/// DirectInline：用户执行线程回报一个节点完成/失败。
pub fn complete_node(
    dev: &File,
    user_token: u32,
    node_id: u32,
    success: bool,
) -> Result<(), AiRuntimeErr> {
    let param = K3AiCompleteNodeParam {
        user_token,
        node_id,
        status: if success { 0 } else { 1 },
        reserved0: 0,
    };
    let ret = unsafe {
        ioctl(
            dev.as_raw_fd(),
            K3_AI_IOC_COMPLETE_NODE as c_ulong,
            (&param as *const K3AiCompleteNodeParam) as usize,
        )
    };
    if ret < 0 {
        return Err(AiRuntimeErr::IoctlFailed);
    }
    Ok(())
}

/// DirectInline：一次回报多个节点完成/失败（按 `K3_AI_COMPLETE_BATCH_MAX` 分片）。
pub fn complete_nodes(dev: &File, items: &[(u32, u32, bool)]) -> Result<(), AiRuntimeErr> {
    for chunk in items.chunks(K3_AI_COMPLETE_BATCH_MAX) {
        let mut param = K3AiCompleteNodeBatchParam {
            count: chunk.len() as u32,
            ..Default::default()
        };
        for (slot, &(user_token, node_id, success)) in param.items.iter_mut().zip(chunk.iter()) {
            *slot = K3AiCompleteNodeParam {
                user_token,
                node_id,
                status: if success { 0 } else { 1 },
                reserved0: 0,
            };
        }
        let ret = unsafe {
            ioctl(
                dev.as_raw_fd(),
                K3_AI_IOC_COMPLETE_NODE_BATCH as c_ulong,
                (&param as *const K3AiCompleteNodeBatchParam) as usize,
            )
        };
        if ret < 0 {
            return Err(AiRuntimeErr::IoctlFailed);
        }
    }
    Ok(())
}

/// 唤醒所有阻塞在 `take_ready_block` 里的用户执行线程（用于收尾）。
pub fn wake_executors(dev: &File) -> Result<(), AiRuntimeErr> {
    let ret = unsafe { ioctl(dev.as_raw_fd(), K3_AI_IOC_WAKE_EXECUTORS as c_ulong, 0) };
    if ret < 0 {
        return Err(AiRuntimeErr::IoctlFailed);
    }
    Ok(())
}

/// `NODE_STEP` 返回的结果。
#[derive(Debug, Clone, Default)]
pub struct NodeStepResult {
    /// 本次取回的 `(user_token, node_id)`。
    pub taken: Vec<(u32, u32)>,
    /// 取完后该进程还剩多少就绪 DirectInline 节点（自适应批量用）。
    pub ready_hint: u32,
    /// 调用时阻塞等待该进程节点的线程数（公平性/自适应批量用）。
    pub waiters_hint: u32,
}

/// 一次系统调用：回报上一批完成，并取下一批就绪节点。
///
/// `timeout` 为 `None` 表示一直等待；`Some(Duration::ZERO)` 表示不等待。
/// `max_take` 会被截断到 `K3_AI_MAX_TAKE`，`completes` 截断到
/// `K3_AI_COMPLETE_BATCH_MAX`。
pub fn node_step(
    dev: &File,
    completes: &[(u32, u32, bool)],
    max_take: usize,
    timeout: Option<Duration>,
) -> Result<NodeStepResult, AiRuntimeErr> {
    let mut param = K3AiNodeStepParam::default();
    let count = completes.len().min(K3_AI_COMPLETE_BATCH_MAX);
    param.complete_count = count as u32;
    for (slot, &(user_token, node_id, success)) in param.completes.iter_mut().zip(completes) {
        *slot = K3AiCompleteNodeParam {
            user_token,
            node_id,
            status: if success { 0 } else { 1 },
            reserved0: 0,
        };
    }
    param.max_take = max_take.min(K3_AI_MAX_TAKE) as u32;
    param.timeout_us = match timeout {
        None => K3_AI_TAKE_READY_WAIT_FOREVER,
        Some(duration) => duration.as_micros().min((u32::MAX as u128) - 1) as u32,
    };

    let ret = unsafe {
        ioctl(
            dev.as_raw_fd(),
            K3_AI_IOC_NODE_STEP as c_ulong,
            (&mut param as *mut K3AiNodeStepParam) as usize,
        )
    };
    if ret < 0 {
        return Err(AiRuntimeErr::IoctlFailed);
    }

    let taken = (0..param.taken_count as usize)
        .map(|i| (param.taken[i].user_token, param.taken[i].node_id))
        .collect();
    Ok(NodeStepResult {
        taken,
        ready_hint: param.ready_hint,
        waiters_hint: param.waiters_hint,
    })
}

/// 设置当前进程的持久停止标志，并唤醒其阻塞中的执行线程。
pub fn stop_executors(dev: &File) -> Result<(), AiRuntimeErr> {
    let ret = unsafe { ioctl(dev.as_raw_fd(), K3_AI_IOC_STOP_EXECUTORS as c_ulong, 0) };
    if ret < 0 {
        return Err(AiRuntimeErr::IoctlFailed);
    }
    Ok(())
}

/// 清除当前进程的停止标志。
pub fn start_executors(dev: &File) -> Result<(), AiRuntimeErr> {
    let ret = unsafe { ioctl(dev.as_raw_fd(), K3_AI_IOC_START_EXECUTORS as c_ulong, 0) };
    if ret < 0 {
        return Err(AiRuntimeErr::IoctlFailed);
    }
    Ok(())
}
