#![no_std]

extern crate alloc;

pub mod desc;
pub mod error;
pub mod graph;
pub mod kernel;
pub mod kernelattr;

pub use desc::*;
pub use graph::*;
pub use kernel::*;
pub use kernelattr::*;
// ── 常量 ──────────────────────────────────────────────────────

/// 当前 AI runtime UAPI 版本。
///
/// v2: `AiKernelDesc` 增加 `exec_path`（DirectInline 支持），新增 TAKE_READY /
/// COMPLETE_NODE 两个 ioctl。
/// v3: completion 消息改为携带 `token + status` 的 Data 消息（status != 0 表示图失败）。
pub const AI_ABI_VERSION: u32 = 3;

/// 张量最多记录的维度数。
///
/// 第一阶段覆盖 LLM 和 YOLO 的主要路径时
/// 超过该维度的上层张量需要在 frontend lowering 时拒绝提交。
pub const MAX_DIM: usize = 8;

/// 单个维度 stride 的最大字节数 (4GB)
pub const MAX_STRIDE_BYTE: usize = 0x1_0000_0000;

/// 一个 submit entry 最多携带的张量描述数量。
///
/// 约定：`tensors[0..input_count]` 是输入，紧随其后的 `output_count` 个是输出。
pub const MAX_SUBMIT_TENSORS: usize = 8;

/// TODO:注释

pub const K3_AI_IOC_BUILD_CHANNEL: u32 = 0x4B33_0001;
pub const K3_AI_IOC_SUBMIT_GRAPH: u32 = 0x4B33_0002;
/// 用户执行线程取一个就绪的 DirectInline 节点（可阻塞等待）。
pub const K3_AI_IOC_TAKE_READY: u32 = 0x4B33_0003;
/// 用户执行线程回报一个 DirectInline 节点完成/失败。
pub const K3_AI_IOC_COMPLETE_NODE: u32 = 0x4B33_0004;

/// TAKE_READY 的请求/响应结构。
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct K3AiTakeReadyParam {
    /// 最多等待多少微秒；0 表示不等待。
    pub timeout_us: u32,
    /// 返回：节点所属 graph 的 user token。
    pub user_token: u32,
    /// 返回：节点 id。
    pub node_id: u32,
    pub reserved0: u32,
}

/// COMPLETE_NODE 的参数结构。
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct K3AiCompleteNodeParam {
    pub user_token: u32,
    pub node_id: u32,
    /// 0 表示成功，非 0 表示失败。
    pub status: u32,
    pub reserved0: u32,
}

//  2 个 channel 走最小闭环。
pub const K3_CHANNEL_COUNT: usize = 2;

pub const K3_CHANNEL_SNEDERID: u8 = 0;
pub const K3_CHANNEL_RECIVERID: u8 = 1;
