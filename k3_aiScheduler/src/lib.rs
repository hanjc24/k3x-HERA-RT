//! k3 芯片 AI 调度器平台 trait 定义。

#![no_std]

extern crate alloc;

pub mod kd_kring;
pub mod scheduler;

/// 调度器需要的操作系统接口。
pub trait K3SchedulerOps: Send + Sync {
    /// 从用户空间拷贝数据到内核空间。
    ///
    /// # Safety
    /// 调用者需确保 `user_va` 和 `len` 是有效的用户空间地址范围。
    unsafe fn copy_from_user(&self, user_va: u64, buf: &mut [u8]) -> Result<(), ()>;

    /// 从内核空间拷贝数据到用户空间。
    ///
    /// # Safety
    /// 调用者需确保 `user_va` 和 `len` 是有效的用户空间地址范围。
    unsafe fn copy_to_user(&self, user_va: u64, buf: &[u8]) -> Result<(), ()>;

    ///启动新线程
    fn spawn_thread(&self, f: fn(usize), arg: usize);

    /// worker 空闲时调用：阻塞等待，直到 `has_work()` 为 true 或被 [`Self::notify_workers`] 唤醒。
    ///
    /// 实现必须允许虚假唤醒，调用方会重新检查队列；也不应永久阻塞（建议带超时兜底）。
    fn wait_for_work(&self, has_work: &dyn Fn() -> bool);

    /// 有新节点入队后调用，唤醒正在等待的 worker。
    fn notify_workers(&self);

    /// 仅通知本次有新任务入队的路径；旧平台默认仍广播。
    fn notify_ready(&self, _kernel: bool, _direct: bool) {
        self.notify_workers();
    }

    /// 当前单调时钟（纳秒），用于 DirectInline 节点的超时判定。
    fn now_ns(&self) -> u64;
}

pub struct Caller {}
