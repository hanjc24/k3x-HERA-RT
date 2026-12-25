//! k3 AI runtime 集成测试，验证 channel 建立和共享区内存保活。

use core::ptr;
use std::collections::HashMap;
use std::os::raw::{c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use k3_aiRuntime::fronted::{
    AiDtype, AiExecPath, AiGraphBlob, AiGraphNodeId, AiKernelDesc, AiTargetHint, GraphManager,
    MatMulAttr, Tensor, TensorManager,
    error::AiRuntimeErr,
    executor::{ExecutorPolicy, current_thread_cpus, shutdown_executors, spawn_executors_on},
    kd_uring::{
        build_channel, start_executors, stop_executors, submit_graph, take_ready_block,
        wait_graph_complete, wait_graph_complete_timeout,
    },
};

unsafe extern "C" {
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

// ── mmap 常量（来自 Linux asm-generic/mman.h）──────────────────
const PROT_READ: c_int = 0x1;
const PROT_WRITE: c_int = 0x2;
const MAP_SHARED: c_int = 0x01;
const MAP_ANONYMOUS: c_int = 0x20;
const MAP_FAILED: *mut c_void = !0 as *mut c_void;

/// 构造一个行主序 `m x n x k` 的 MatMul 属性（stride 以元素为单位）。
fn mm_attr(m: u32, n: u32, k: u32) -> MatMulAttr {
    MatMulAttr {
        m,
        n,
        k,
        batch: 0,
        lhs_row_stride: k,
        lhs_col_stride: 1,
        lhs_batch_stride: 0,
        rhs_row_stride: n,
        rhs_col_stride: 1,
        rhs_batch_stride: 0,
        out_row_stride: n,
        out_col_stride: 1,
        out_batch_stride: 0,
        flags: 0,
        accum_dtype: AiDtype::F32,
        reserved: [0; 3],
    }
}

/// 用户态朴素 F32 行主序 MatMul：out[m][n] = lhs[m][k] * rhs[k][n]。
///
/// DirectInline 执行线程用它来跑用户态节点。
fn di_matmul(lhs: *const f32, rhs: *const f32, out: *mut f32, m: u32, n: u32, k: u32) {
    unsafe {
        for i in 0..m as usize {
            for j in 0..n as usize {
                let mut acc = 0.0_f32;
                for kk in 0..k as usize {
                    acc += *lhs.add(i * k as usize + kk) * *rhs.add(kk * n as usize + j);
                }
                *out.add(i * n as usize + j) = acc;
            }
        }
    }
}

/// 构造一张「2 个 DIRECT_INLINE 节点 + 1 个内核 join」的图，返回
/// (graph blob, join 输出张量, 需要保活的输入张量, 节点执行规格)。
#[allow(clippy::type_complexity)]
fn build_di_dag(
    mgr: &TensorManager,
    token: u32,
    n: u32,
) -> (
    AiGraphBlob,
    Tensor,
    Vec<Tensor>,
    HashMap<(u32, u32), (usize, usize, usize, u32, u32, u32)>,
) {
    let mut graph = GraphManager::new();
    let mut keep = Vec::new();
    let mut outs: Vec<(AiGraphNodeId, Tensor)> = Vec::new();
    let mut specs = HashMap::new();
    for _ in 0..2 {
        let mut lhs = mgr
            .alloc_tensor(AiDtype::F32, &[n, n])
            .expect("alloc di lhs failed");
        let mut rhs = mgr
            .alloc_tensor(AiDtype::F32, &[n, n])
            .expect("alloc di rhs failed");
        for value in lhs.as_f32_mut_slice() {
            *value = 1.0;
        }
        for value in rhs.as_f32_mut_slice() {
            *value = 1.0;
        }
        let out = mgr
            .alloc_tensor(AiDtype::F32, &[n, n])
            .expect("alloc di out failed");
        let mut desc = AiKernelDesc::new(
            &mm_attr(n, n, n),
            AiTargetHint::PREFER_CPU,
            2,
            1,
            &[lhs.desc(), rhs.desc(), out.desc()],
        );
        desc.exec_path = AiExecPath::DIRECT_INLINE;
        let id = graph
            .push_kernel_no_depend(desc)
            .expect("push di node failed");
        specs.insert(
            (token, id.0),
            (
                lhs.as_f32_slice().as_ptr() as usize,
                rhs.as_f32_slice().as_ptr() as usize,
                out.as_f32_slice().as_ptr() as usize,
                n,
                n,
                n,
            ),
        );
        keep.push(lhs);
        keep.push(rhs);
        outs.push((id, out));
    }
    let join_out = mgr
        .alloc_tensor(AiDtype::F32, &[n, n])
        .expect("alloc di join out failed");
    let deps: Vec<AiGraphNodeId> = outs.iter().map(|(id, _)| *id).collect();
    graph
        .push_kernel_depend_many(
            &deps,
            AiKernelDesc::new(
                &mm_attr(n, n, n),
                AiTargetHint::PREFER_CPU,
                2,
                1,
                &[outs[0].1.desc(), outs[1].1.desc(), join_out.desc()],
            ),
        )
        .expect("push di join failed");
    // out 张量被用户执行线程通过 specs 里的裸指针写入，必须保活到图执行完成。
    for (_, out) in outs {
        keep.push(out);
    }
    let blob = graph.freeze().expect("freeze di graph failed");
    (blob, join_out, keep, specs)
}

/// 给执行器挑选 CPU：QEMU 上内核 worker 被绑到 0..3，尽量把执行器放到 4 及以后。
fn pick_executor_cpus(count: usize) -> Vec<usize> {
    let available = current_thread_cpus();
    if available.is_empty() {
        return Vec::new();
    }
    // 实验：先用已知能调度的前 4 个 CPU（QEMU 上 CPU4+ 疑似唤醒异常）。
    let preferred: Vec<usize> = available.iter().copied().filter(|cpu| *cpu < 4).collect();
    let pool = if preferred.len() >= count {
        preferred
    } else {
        available
    };
    (0..count).map(|i| pool[i % pool.len()]).collect()
}

fn main() {
    let channel = build_channel().expect("failed to build /dev/k3_airunner channel");

    println!(
        "k3_test: channel built, va={:#x}, size={:#x}",
        channel.shared.user_va, channel.shared.size_bytes
    );

    let tensor_mgr = TensorManager::new();
    let mut graph = GraphManager::new();

    // DAG: a 和 b 并行，d 依赖 a 和 b
    // a: 2×3 @ 3×2 = 2×2
    // b: 2×2 @ 2×3 = 2×3
    // d: 2×2 @ 2×3 = 2×3 (使用 a_out 和 b_out)

    // === node a ===
    let mut a_lhs = tensor_mgr
        .alloc_tensor(AiDtype::F32, &[2, 3])
        .expect("alloc a_lhs failed");
    let mut a_rhs = tensor_mgr
        .alloc_tensor(AiDtype::F32, &[3, 2])
        .expect("alloc a_rhs failed");
    let a_out = tensor_mgr
        .alloc_tensor(AiDtype::F32, &[2, 2])
        .expect("alloc a_out failed");

    {
        let lhs = a_lhs.as_f32_mut_slice();
        lhs[0] = 1.0;
        lhs[1] = 2.0;
        lhs[2] = 3.0;
        lhs[3] = 4.0;
        lhs[4] = 5.0;
        lhs[5] = 6.0;

        let rhs = a_rhs.as_f32_mut_slice();
        rhs[0] = 1.0;
        rhs[1] = 0.0;
        rhs[2] = 0.0;
        rhs[3] = 1.0;
        rhs[4] = 0.0;
        rhs[5] = 0.0;
    }

    let a_node = graph
        .push_kernel_no_depend(AiKernelDesc::new(
            &MatMulAttr {
                m: 2,
                n: 2,
                k: 3,
                batch: 0,
                lhs_row_stride: 3,
                lhs_col_stride: 1,
                lhs_batch_stride: 0,
                rhs_row_stride: 2,
                rhs_col_stride: 1,
                rhs_batch_stride: 0,
                out_row_stride: 2,
                out_col_stride: 1,
                out_batch_stride: 0,
                flags: 0,
                accum_dtype: AiDtype::F32,
                reserved: [0; 3],
            },
            AiTargetHint::PREFER_CPU,
            2,
            1,
            &[a_lhs.desc(), a_rhs.desc(), a_out.desc()],
        ))
        .expect("failed to push node a");

    // === node b ===
    let mut b_lhs = tensor_mgr
        .alloc_tensor(AiDtype::F32, &[2, 2])
        .expect("alloc b_lhs failed");
    let mut b_rhs = tensor_mgr
        .alloc_tensor(AiDtype::F32, &[2, 3])
        .expect("alloc b_rhs failed");
    let b_out = tensor_mgr
        .alloc_tensor(AiDtype::F32, &[2, 3])
        .expect("alloc b_out failed");

    {
        let lhs = b_lhs.as_f32_mut_slice();
        lhs[0] = 2.0;
        lhs[1] = 0.0;
        lhs[2] = 0.0;
        lhs[3] = 2.0;

        let rhs = b_rhs.as_f32_mut_slice();
        rhs[0] = 1.0;
        rhs[1] = 2.0;
        rhs[2] = 3.0;
        rhs[3] = 4.0;
        rhs[4] = 5.0;
        rhs[5] = 6.0;
    }

    let b_node = graph
        .push_kernel_no_depend(AiKernelDesc::new(
            &MatMulAttr {
                m: 2,
                n: 3,
                k: 2,
                batch: 0,
                lhs_row_stride: 2,
                lhs_col_stride: 1,
                lhs_batch_stride: 0,
                rhs_row_stride: 3,
                rhs_col_stride: 1,
                rhs_batch_stride: 0,
                out_row_stride: 3,
                out_col_stride: 1,
                out_batch_stride: 0,
                flags: 0,
                accum_dtype: AiDtype::F32,
                reserved: [0; 3],
            },
            AiTargetHint::PREFER_CPU,
            2,
            1,
            &[b_lhs.desc(), b_rhs.desc(), b_out.desc()],
        ))
        .expect("failed to push node b");

    // === node d: 依赖 a 和 b ===
    let d_out = tensor_mgr
        .alloc_tensor(AiDtype::F32, &[2, 3])
        .expect("alloc d_out failed");

    let _d_node = graph
        .push_kernel_depend_many(
            &[a_node, b_node],
            AiKernelDesc::new(
                &MatMulAttr {
                    m: 2,
                    n: 3,
                    k: 2,
                    batch: 0,
                    lhs_row_stride: 2,
                    lhs_col_stride: 1,
                    lhs_batch_stride: 0,
                    rhs_row_stride: 3,
                    rhs_col_stride: 1,
                    rhs_batch_stride: 0,
                    out_row_stride: 3,
                    out_col_stride: 1,
                    out_batch_stride: 0,
                    flags: 0,
                    accum_dtype: AiDtype::F32,
                    reserved: [0; 3],
                },
                AiTargetHint::PREFER_CPU,
                2,
                1,
                &[a_out.desc(), b_out.desc(), d_out.desc()],
            ),
        )
        .expect("failed to push node d");

    let blob = graph.freeze().expect("failed to freeze graph");
    let entry = blob.submit_entry(42);

    println!("k3_test: submitting DAG graph (a || b) -> d");
    submit_graph(&channel, &entry).expect("failed to submit graph");

    if let Err(e) = wait_graph_complete(&entry, &channel) {
        println!("graph execute fail with err {}", e);
    }

    println!("d result (2×3):");
    let result = d_out.as_f32_slice();
    for i in 0..2 {
        print!("  [");
        for j in 0..3 {
            print!("{:6.1}", result[i * 3 + j]);
        }
        println!(" ]");
    }

    // ── 第二部分：并行 DAG 验证 ─────────────────────────────────────────
    //
    // 4 个互不依赖的 128x128 MatMul 应该被 4 个 worker 并发执行到不同 CPU 上，
    // 共同的后继 join 必须等 4 个全部完成才能开始。
    //
    // 矩阵全部填 1.0，于是单个 out 的每个元素 = K，join 的每个元素 = K^3，
    // 不需要在用户态再算一遍参考实现。
    const PAR_N: u32 = 128;
    println!("k3_test: submitting parallel DAG (n0 || n1 || n2 || n3) -> join");
    let par_mgr = TensorManager::new();
    let mut par_graph = GraphManager::new();

    // 输入 tensor 必须活到 graph completion 之后：Tensor 析构会释放 mmap，
    // 而内核在图执行期间仍引用这些用户 VA。
    let mut par_keep_alive: Vec<k3_aiRuntime::fronted::Tensor> = Vec::new();
    let mut par_outs: Vec<(
        k3_aiRuntime::fronted::AiGraphNodeId,
        k3_aiRuntime::fronted::Tensor,
    )> = Vec::new();
    for _ in 0..4 {
        let mut lhs = par_mgr
            .alloc_tensor(AiDtype::F32, &[PAR_N, PAR_N])
            .expect("alloc parallel lhs failed");
        let mut rhs = par_mgr
            .alloc_tensor(AiDtype::F32, &[PAR_N, PAR_N])
            .expect("alloc parallel rhs failed");
        for value in lhs.as_f32_mut_slice() {
            *value = 1.0;
        }
        for value in rhs.as_f32_mut_slice() {
            *value = 1.0;
        }
        let out = par_mgr
            .alloc_tensor(AiDtype::F32, &[PAR_N, PAR_N])
            .expect("alloc parallel out failed");
        let node_id = par_graph
            .push_kernel_no_depend(AiKernelDesc::new(
                &mm_attr(PAR_N, PAR_N, PAR_N),
                AiTargetHint::PREFER_CPU,
                2,
                1,
                &[lhs.desc(), rhs.desc(), out.desc()],
            ))
            .expect("push parallel node failed");
        par_keep_alive.push(lhs);
        par_keep_alive.push(rhs);
        par_outs.push((node_id, out));
    }

    let join_out = par_mgr
        .alloc_tensor(AiDtype::F32, &[PAR_N, PAR_N])
        .expect("alloc join out failed");
    let deps: Vec<k3_aiRuntime::fronted::AiGraphNodeId> =
        par_outs.iter().map(|(id, _)| *id).collect();
    par_graph
        .push_kernel_depend_many(
            &deps,
            AiKernelDesc::new(
                &mm_attr(PAR_N, PAR_N, PAR_N),
                AiTargetHint::PREFER_CPU,
                2,
                1,
                &[par_outs[0].1.desc(), par_outs[1].1.desc(), join_out.desc()],
            ),
        )
        .expect("push join node failed");

    let par_blob = par_graph.freeze().expect("freeze parallel graph failed");
    let par_entry = par_blob.submit_entry(43);
    submit_graph(&channel, &par_entry).expect("submit parallel graph failed");
    match wait_graph_complete(&par_entry, &channel) {
        Ok(_) => {
            let expected = (PAR_N * PAR_N * PAR_N) as f32;
            let values = join_out.as_f32_slice();
            let bad = values.iter().filter(|v| **v != expected).count();
            if bad == 0 {
                println!(
                    "k3_test: parallel DAG PASS, join = {} (expect {}), nodes = 5",
                    values[0], expected
                );
            } else {
                println!(
                    "k3_test: parallel DAG FAIL, {}/{} elements != {}",
                    bad,
                    values.len(),
                    expected
                );
            }
        }
        Err(e) => println!("parallel graph execute fail with err {}", e),
    }

    // ── 第三部分：completion 超时路径 ─────────────────────────────────────
    //
    // 构造一个「永远不会完成」的 token（只建 entry、不提交），用它做一次短超时等待。
    // 期望：返回 AiRuntimeErr::Timeout，而不是永久挂起。
    let never_entry = par_blob.submit_entry(0xDEAD);
    let started = std::time::Instant::now();
    match wait_graph_complete_timeout(
        &never_entry,
        &channel,
        std::time::Duration::from_millis(200),
    ) {
        Err(AiRuntimeErr::Timeout) => println!(
            "k3_test: completion timeout PASS (returned after {:?})",
            started.elapsed()
        ),
        other => println!("k3_test: completion timeout FAIL: {:?}", other),
    }

    // ── 第四部分：DirectInline + 内核调度下发 ─────────────────────────────
    //
    // 图：n0 || n1（DIRECT_INLINE，用户执行线程跑）-> join（KERNEL_SCHEDULED，内核 worker 跑）。
    // 验证内核调度器把 DirectInline 节点派给用户执行线程，join 在两个前驱完成后被放行。
    const DI_N: u32 = 64;
    const DI_TOKEN: u32 = 44;
    let di_mgr = TensorManager::new();
    let mut di_graph = GraphManager::new();
    let mut _di_keep: Vec<k3_aiRuntime::fronted::Tensor> = Vec::new();
    let mut di_outs: Vec<(
        k3_aiRuntime::fronted::AiGraphNodeId,
        k3_aiRuntime::fronted::Tensor,
    )> = Vec::new();
    let mut di_specs: HashMap<(u32, u32), (usize, usize, usize, u32, u32, u32)> = HashMap::new();
    for _ in 0..2 {
        let mut lhs = di_mgr
            .alloc_tensor(AiDtype::F32, &[DI_N, DI_N])
            .expect("alloc DI lhs failed");
        let mut rhs = di_mgr
            .alloc_tensor(AiDtype::F32, &[DI_N, DI_N])
            .expect("alloc DI rhs failed");
        for value in lhs.as_f32_mut_slice() {
            *value = 1.0;
        }
        for value in rhs.as_f32_mut_slice() {
            *value = 1.0;
        }
        let out = di_mgr
            .alloc_tensor(AiDtype::F32, &[DI_N, DI_N])
            .expect("alloc DI out failed");
        let mut desc = AiKernelDesc::new(
            &mm_attr(DI_N, DI_N, DI_N),
            AiTargetHint::PREFER_CPU,
            2,
            1,
            &[lhs.desc(), rhs.desc(), out.desc()],
        );
        desc.exec_path = AiExecPath::DIRECT_INLINE;
        let id = di_graph
            .push_kernel_no_depend(desc)
            .expect("push DI node failed");
        di_specs.insert(
            (DI_TOKEN, id.0),
            (
                lhs.as_f32_slice().as_ptr() as usize,
                rhs.as_f32_slice().as_ptr() as usize,
                out.as_f32_slice().as_ptr() as usize,
                DI_N,
                DI_N,
                DI_N,
            ),
        );
        _di_keep.push(lhs);
        _di_keep.push(rhs);
        di_outs.push((id, out));
    }
    let di_join_out = di_mgr
        .alloc_tensor(AiDtype::F32, &[DI_N, DI_N])
        .expect("alloc DI join out failed");
    let di_deps: Vec<k3_aiRuntime::fronted::AiGraphNodeId> =
        di_outs.iter().map(|(id, _)| *id).collect();
    di_graph
        .push_kernel_depend_many(
            &di_deps,
            AiKernelDesc::new(
                &mm_attr(DI_N, DI_N, DI_N),
                AiTargetHint::PREFER_CPU,
                2,
                1,
                &[di_outs[0].1.desc(), di_outs[1].1.desc(), di_join_out.desc()],
            ),
        )
        .expect("push DI join failed");
    let di_blob = di_graph.freeze().expect("freeze DI graph failed");
    let di_entry = di_blob.submit_entry(DI_TOKEN);

    // 用户态执行线程池：改用 runtime 的统一执行器（NODE_STEP + 自适应批量）。
    let di_stop = Arc::new(AtomicBool::new(false));
    let di_specs = Arc::new(Mutex::new(di_specs));
    let main_dev = channel.try_clone_dev().expect("clone dev failed");
    let di_run = {
        let specs = di_specs.clone();
        move |token: u32, node_id: u32| -> bool {
            if token != DI_TOKEN {
                return true;
            }
            let spec = specs.lock().unwrap().get(&(token, node_id)).copied();
            if let Some((l, r, o, m, n, k)) = spec {
                di_matmul(l as *const f32, r as *const f32, o as *mut f32, m, n, k);
                true
            } else {
                false
            }
        }
    };
    let di_cpus = pick_executor_cpus(4);
    let di_handles = spawn_executors_on(
        &main_dev,
        4,
        ExecutorPolicy::multi_thread(),
        di_stop.clone(),
        di_run,
        &di_cpus,
    )
    .expect("spawn executors failed");

    submit_graph(&channel, &di_entry).expect("submit DI graph failed");
    match wait_graph_complete(&di_entry, &channel) {
        Ok(_) => {
            let expect = (DI_N * DI_N * DI_N) as f32;
            let values = di_join_out.as_f32_slice();
            let bad = values.iter().filter(|v| **v != expect).count();
            if bad == 0 {
                println!(
                    "k3_test: DirectInline DAG PASS, join = {} (expect {})",
                    values[0], expect
                );
            } else {
                println!(
                    "k3_test: DirectInline DAG FAIL, {}/{} elements != {}",
                    bad,
                    values.len(),
                    expect
                );
            }
        }
        Err(e) => println!("DI graph execute fail with err {}", e),
    }

    let di_stats = shutdown_executors(&main_dev, &di_stop, di_handles);
    let di_pinned: Vec<usize> = di_stats.iter().filter_map(|s| s.pinned_cpu).collect();
    println!(
        "k3_test: DirectInline executors pinned to cpus = {:?}",
        di_pinned
    );

    // ── 第五部分：DirectInline 节点超时回收 ───────────────────────────────
    //
    // 提交只有 DirectInline 节点的图，让一个线程取走节点但故意不回报完成。
    // 期望：内核超时（约 2s）后把整张图按失败结束，用户侧 wait 收到 ExecutionFailed。
    const DI_TIMEOUT_TOKEN: u32 = 45;
    let to_mgr = TensorManager::new();
    let mut to_graph = GraphManager::new();
    let mut to_lhs = to_mgr
        .alloc_tensor(AiDtype::F32, &[16, 16])
        .expect("alloc timeout lhs failed");
    let mut to_rhs = to_mgr
        .alloc_tensor(AiDtype::F32, &[16, 16])
        .expect("alloc timeout rhs failed");
    for value in to_lhs.as_f32_mut_slice() {
        *value = 1.0;
    }
    for value in to_rhs.as_f32_mut_slice() {
        *value = 1.0;
    }
    let to_out = to_mgr
        .alloc_tensor(AiDtype::F32, &[16, 16])
        .expect("alloc timeout out failed");
    let mut to_desc = AiKernelDesc::new(
        &mm_attr(16, 16, 16),
        AiTargetHint::PREFER_CPU,
        2,
        1,
        &[to_lhs.desc(), to_rhs.desc(), to_out.desc()],
    );
    to_desc.exec_path = AiExecPath::DIRECT_INLINE;
    to_graph
        .push_kernel_no_depend(to_desc)
        .expect("push timeout node failed");
    let to_blob = to_graph.freeze().expect("freeze timeout graph failed");
    let to_entry = to_blob.submit_entry(DI_TIMEOUT_TOKEN);

    let to_stop = Arc::new(AtomicBool::new(false));
    let took = Arc::new(AtomicBool::new(false));
    start_executors(&main_dev).expect("start executors failed");
    let dev = channel.try_clone_dev().expect("clone dev failed");
    let stop_t = to_stop.clone();
    let took_t = took.clone();
    std::thread::spawn(move || {
        while !stop_t.load(Ordering::Relaxed) {
            match take_ready_block(&dev) {
                Ok(Some((token, _node))) if token == DI_TIMEOUT_TOKEN => {
                    took_t.store(true, Ordering::Relaxed);
                    // 故意不 complete：等内核超时回收
                    while !stop_t.load(Ordering::Relaxed) {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    break;
                }
                _ => {}
            }
        }
    });

    submit_graph(&channel, &to_entry).expect("submit timeout graph failed");
    let started = std::time::Instant::now();
    match wait_graph_complete_timeout(&to_entry, &channel, Duration::from_secs(10)) {
        Err(AiRuntimeErr::ExecutionFailed) => println!(
            "k3_test: DirectInline timeout PASS (taken={}, failed after {:?})",
            took.load(Ordering::Relaxed),
            started.elapsed()
        ),
        other => println!("k3_test: DirectInline timeout FAIL: {:?}", other),
    }
    to_stop.store(true, Ordering::Relaxed);
    let _ = stop_executors(&main_dev);

    // ── 第六部分：DirectInline 批量回报（单执行线程一次回报多个节点）────────
    //
    // 两个独立的 DIRECT_INLINE 节点 + 一个内核 join。只有一个执行线程，它应该
    // 在一批里取走两个节点并调用一次 COMPLETE_NODE_BATCH(count=2)。
    const DI_BATCH_TOKEN: u32 = 46;
    const DI_BN: u32 = 16;
    let bt_mgr = TensorManager::new();
    let mut bt_graph = GraphManager::new();
    let mut _bt_keep: Vec<k3_aiRuntime::fronted::Tensor> = Vec::new();
    let mut bt_outs: Vec<(
        k3_aiRuntime::fronted::AiGraphNodeId,
        k3_aiRuntime::fronted::Tensor,
    )> = Vec::new();
    let mut bt_specs: HashMap<(u32, u32), (usize, usize, usize, u32, u32, u32)> = HashMap::new();
    for _ in 0..2 {
        let mut lhs = bt_mgr
            .alloc_tensor(AiDtype::F32, &[DI_BN, DI_BN])
            .expect("alloc batch lhs failed");
        let mut rhs = bt_mgr
            .alloc_tensor(AiDtype::F32, &[DI_BN, DI_BN])
            .expect("alloc batch rhs failed");
        for value in lhs.as_f32_mut_slice() {
            *value = 1.0;
        }
        for value in rhs.as_f32_mut_slice() {
            *value = 1.0;
        }
        let out = bt_mgr
            .alloc_tensor(AiDtype::F32, &[DI_BN, DI_BN])
            .expect("alloc batch out failed");
        let mut desc = AiKernelDesc::new(
            &mm_attr(DI_BN, DI_BN, DI_BN),
            AiTargetHint::PREFER_CPU,
            2,
            1,
            &[lhs.desc(), rhs.desc(), out.desc()],
        );
        desc.exec_path = AiExecPath::DIRECT_INLINE;
        let id = bt_graph
            .push_kernel_no_depend(desc)
            .expect("push batch node failed");
        bt_specs.insert(
            (DI_BATCH_TOKEN, id.0),
            (
                lhs.as_f32_slice().as_ptr() as usize,
                rhs.as_f32_slice().as_ptr() as usize,
                out.as_f32_slice().as_ptr() as usize,
                DI_BN,
                DI_BN,
                DI_BN,
            ),
        );
        _bt_keep.push(lhs);
        _bt_keep.push(rhs);
        bt_outs.push((id, out));
    }
    let bt_join_out = bt_mgr
        .alloc_tensor(AiDtype::F32, &[DI_BN, DI_BN])
        .expect("alloc batch join out failed");
    let bt_deps: Vec<k3_aiRuntime::fronted::AiGraphNodeId> =
        bt_outs.iter().map(|(id, _)| *id).collect();
    bt_graph
        .push_kernel_depend_many(
            &bt_deps,
            AiKernelDesc::new(
                &mm_attr(DI_BN, DI_BN, DI_BN),
                AiTargetHint::PREFER_CPU,
                2,
                1,
                &[bt_outs[0].1.desc(), bt_outs[1].1.desc(), bt_join_out.desc()],
            ),
        )
        .expect("push batch join failed");
    let bt_blob = bt_graph.freeze().expect("freeze batch graph failed");
    let bt_entry = bt_blob.submit_entry(DI_BATCH_TOKEN);

    let bt_stop = Arc::new(AtomicBool::new(false));
    let bt_specs = Arc::new(Mutex::new(bt_specs));
    let bt_run = {
        let specs = bt_specs.clone();
        move |token: u32, node_id: u32| -> bool {
            if token != DI_BATCH_TOKEN {
                return true;
            }
            let spec = specs.lock().unwrap().get(&(token, node_id)).copied();
            if let Some((l, r, o, m, n, k)) = spec {
                di_matmul(l as *const f32, r as *const f32, o as *mut f32, m, n, k);
                true
            } else {
                false
            }
        }
    };
    let bt_cpus = pick_executor_cpus(1);
    let bt_handles = spawn_executors_on(
        &main_dev,
        1,
        ExecutorPolicy::single_thread(),
        bt_stop.clone(),
        bt_run,
        &bt_cpus,
    )
    .expect("spawn executors failed");

    submit_graph(&channel, &bt_entry).expect("submit batch graph failed");
    let batch_res = wait_graph_complete(&bt_entry, &channel);
    let bt_stats = shutdown_executors(&main_dev, &bt_stop, bt_handles);
    let max_taken = bt_stats.iter().map(|s| s.max_taken).max().unwrap_or(0);
    match batch_res {
        Ok(_) => {
            let expect = (DI_BN * DI_BN * DI_BN) as f32;
            let values = bt_join_out.as_f32_slice();
            let bad = values.iter().filter(|v| **v != expect).count();
            println!(
                "k3_test: DirectInline batch {} (max taken = {}), join = {} (expect {})",
                if bad == 0 { "PASS" } else { "FAIL" },
                max_taken,
                values[0],
                expect
            );
        }
        Err(e) => println!("batch graph execute fail with err {}", e),
    }

    // ── 第七部分：稳定性 —— 同一 token 连续提交 ────────────────────────────
    //
    // 连续 30 次提交同一 token 的图，验证 job 完成后被清理、token 可以复用、
    // 执行器池持续正常工作。
    const STAB_TOKEN: u32 = 0x5701;
    const STAB_N: u32 = 16;
    const STAB_ITERS: u32 = 60;
    let st_mgr = TensorManager::new();
    let (st_blob, st_join_out, _st_keep, st_specs) = build_di_dag(&st_mgr, STAB_TOKEN, STAB_N);
    let st_stop = Arc::new(AtomicBool::new(false));
    let st_specs = Arc::new(Mutex::new(st_specs));
    let st_run = {
        let specs = st_specs.clone();
        move |token: u32, node_id: u32| -> bool {
            if token != STAB_TOKEN {
                return true;
            }
            let spec = specs.lock().unwrap().get(&(token, node_id)).copied();
            if let Some((l, r, o, m, n, k)) = spec {
                di_matmul(l as *const f32, r as *const f32, o as *mut f32, m, n, k);
                true
            } else {
                false
            }
        }
    };
    let st_cpus = pick_executor_cpus(4);
    let st_handles = spawn_executors_on(
        &main_dev,
        4,
        ExecutorPolicy::multi_thread(),
        st_stop.clone(),
        st_run,
        &st_cpus,
    )
    .expect("spawn stability executors failed");
    let mut st_ok = 0u32;
    for _ in 0..STAB_ITERS {
        let entry = st_blob.submit_entry(STAB_TOKEN);
        submit_graph(&channel, &entry).expect("submit stability graph failed");
        match wait_graph_complete_timeout(&entry, &channel, Duration::from_secs(10)) {
            Ok(_) => {
                let expect = (STAB_N * STAB_N * STAB_N) as f32;
                if st_join_out.as_f32_slice().iter().all(|v| *v == expect) {
                    st_ok += 1;
                } else {
                    println!("k3_test: stability value mismatch at iter {}", st_ok);
                    break;
                }
            }
            Err(e) => {
                println!("k3_test: stability failed at iter {}: {}", st_ok, e);
                break;
            }
        }
    }
    let st_stats = shutdown_executors(&main_dev, &st_stop, st_handles);
    let st_nodes: u64 = st_stats.iter().map(|s| s.nodes).sum();
    println!(
        "k3_test: stability repeated-token {} ({}/{}), direct nodes = {}, pinned cpus = {:?}",
        if st_ok == STAB_ITERS { "PASS" } else { "FAIL" },
        st_ok,
        STAB_ITERS,
        st_nodes,
        st_stats
            .iter()
            .filter_map(|s| s.pinned_cpu)
            .collect::<Vec<_>>()
    );

    // ── 第八部分：稳定性 —— 两张图同时在飞，先等后提交的那张 ───────────────
    //
    // 提交 A、B 后先等 B 再等 A，验证别的 token 的 completion 不会被丢掉。
    const STAB2_A: u32 = 0x6001;
    const STAB2_B: u32 = 0x6002;
    const STAB2_N: u32 = 16;
    let s2_mgr = TensorManager::new();
    let (s2_blob_a, s2_join_a, _s2_keep_a, s2_specs_a) = build_di_dag(&s2_mgr, STAB2_A, STAB2_N);
    let (s2_blob_b, s2_join_b, _s2_keep_b, s2_specs_b) = build_di_dag(&s2_mgr, STAB2_B, STAB2_N);
    let mut s2_specs = s2_specs_a;
    s2_specs.extend(s2_specs_b);
    let s2_stop = Arc::new(AtomicBool::new(false));
    let s2_specs = Arc::new(Mutex::new(s2_specs));
    let s2_run = {
        let specs = s2_specs.clone();
        move |token: u32, node_id: u32| -> bool {
            if token != STAB2_A && token != STAB2_B {
                return true;
            }
            let spec = specs.lock().unwrap().get(&(token, node_id)).copied();
            if let Some((l, r, o, m, n, k)) = spec {
                di_matmul(l as *const f32, r as *const f32, o as *mut f32, m, n, k);
                true
            } else {
                false
            }
        }
    };
    let s2_cpus = pick_executor_cpus(4);
    let s2_handles = spawn_executors_on(
        &main_dev,
        4,
        ExecutorPolicy::multi_thread(),
        s2_stop.clone(),
        s2_run,
        &s2_cpus,
    )
    .expect("spawn stability executors failed");
    let s2_entry_a = s2_blob_a.submit_entry(STAB2_A);
    let s2_entry_b = s2_blob_b.submit_entry(STAB2_B);
    submit_graph(&channel, &s2_entry_a).expect("submit stability A failed");
    submit_graph(&channel, &s2_entry_b).expect("submit stability B failed");
    let s2_res_b = wait_graph_complete_timeout(&s2_entry_b, &channel, Duration::from_secs(10));
    let s2_res_a = wait_graph_complete_timeout(&s2_entry_a, &channel, Duration::from_secs(10));
    let s2_stats = shutdown_executors(&main_dev, &s2_stop, s2_handles);
    let s2_nodes: u64 = s2_stats.iter().map(|s| s.nodes).sum();
    let s2_expect = (STAB2_N * STAB2_N * STAB2_N) as f32;
    let s2_ok = s2_res_a.is_ok()
        && s2_res_b.is_ok()
        && s2_join_a.as_f32_slice().iter().all(|v| *v == s2_expect)
        && s2_join_b.as_f32_slice().iter().all(|v| *v == s2_expect);
    println!(
        "k3_test: stability two-in-flight {} (A={:?}, B={:?}), direct nodes = {}, pinned cpus = {:?}",
        if s2_ok { "PASS" } else { "FAIL" },
        s2_res_a,
        s2_res_b,
        s2_nodes,
        s2_stats
            .iter()
            .filter_map(|s| s.pinned_cpu)
            .collect::<Vec<_>>()
    );

    // ── 第九部分：关键路径优先级（执行顺序验证）─────────────────────────────
    //
    // node0 有一条后继 node2（关键路径长），node1 是独立 sink。
    // 初始就绪 {0,1}，优先级 node0=2 > node1=1；单线程逐节点执行应严格按 0,1,2。
    const PRIO_TOKEN: u32 = 0x7001;
    const PRIO_N: u32 = 8;
    let prio_mgr = TensorManager::new();
    let mut prio_graph = GraphManager::new();
    let mut _prio_keep: Vec<Tensor> = Vec::new();
    let mut prio_specs: HashMap<(u32, u32), (usize, usize, usize, u32, u32, u32)> = HashMap::new();

    // node0: lhs0 @ rhs0 -> tmp0
    let mut p_lhs0 = prio_mgr
        .alloc_tensor(AiDtype::F32, &[PRIO_N, PRIO_N])
        .expect("alloc prio lhs0 failed");
    let mut p_rhs0 = prio_mgr
        .alloc_tensor(AiDtype::F32, &[PRIO_N, PRIO_N])
        .expect("alloc prio rhs0 failed");
    for value in p_lhs0.as_f32_mut_slice() {
        *value = 1.0;
    }
    for value in p_rhs0.as_f32_mut_slice() {
        *value = 1.0;
    }
    let p_tmp0 = prio_mgr
        .alloc_tensor(AiDtype::F32, &[PRIO_N, PRIO_N])
        .expect("alloc prio tmp0 failed");
    let mut p_desc0 = AiKernelDesc::new(
        &mm_attr(PRIO_N, PRIO_N, PRIO_N),
        AiTargetHint::PREFER_CPU,
        2,
        1,
        &[p_lhs0.desc(), p_rhs0.desc(), p_tmp0.desc()],
    );
    p_desc0.exec_path = AiExecPath::DIRECT_INLINE;
    let p_id0 = prio_graph
        .push_kernel_no_depend(p_desc0)
        .expect("push prio node0 failed");
    prio_specs.insert(
        (PRIO_TOKEN, p_id0.0),
        (
            p_lhs0.as_f32_slice().as_ptr() as usize,
            p_rhs0.as_f32_slice().as_ptr() as usize,
            p_tmp0.as_f32_slice().as_ptr() as usize,
            PRIO_N,
            PRIO_N,
            PRIO_N,
        ),
    );
    _prio_keep.push(p_lhs0);
    _prio_keep.push(p_rhs0);

    // node1: 独立 sink
    let mut p_lhs1 = prio_mgr
        .alloc_tensor(AiDtype::F32, &[PRIO_N, PRIO_N])
        .expect("alloc prio lhs1 failed");
    let mut p_rhs1 = prio_mgr
        .alloc_tensor(AiDtype::F32, &[PRIO_N, PRIO_N])
        .expect("alloc prio rhs1 failed");
    for value in p_lhs1.as_f32_mut_slice() {
        *value = 1.0;
    }
    for value in p_rhs1.as_f32_mut_slice() {
        *value = 1.0;
    }
    let p_out1 = prio_mgr
        .alloc_tensor(AiDtype::F32, &[PRIO_N, PRIO_N])
        .expect("alloc prio out1 failed");
    let mut p_desc1 = AiKernelDesc::new(
        &mm_attr(PRIO_N, PRIO_N, PRIO_N),
        AiTargetHint::PREFER_CPU,
        2,
        1,
        &[p_lhs1.desc(), p_rhs1.desc(), p_out1.desc()],
    );
    p_desc1.exec_path = AiExecPath::DIRECT_INLINE;
    let p_id1 = prio_graph
        .push_kernel_no_depend(p_desc1)
        .expect("push prio node1 failed");
    prio_specs.insert(
        (PRIO_TOKEN, p_id1.0),
        (
            p_lhs1.as_f32_slice().as_ptr() as usize,
            p_rhs1.as_f32_slice().as_ptr() as usize,
            p_out1.as_f32_slice().as_ptr() as usize,
            PRIO_N,
            PRIO_N,
            PRIO_N,
        ),
    );
    _prio_keep.push(p_lhs1);
    _prio_keep.push(p_rhs1);

    // node2: tmp0 @ rhs2 -> out2，依赖 node0
    let mut p_rhs2 = prio_mgr
        .alloc_tensor(AiDtype::F32, &[PRIO_N, PRIO_N])
        .expect("alloc prio rhs2 failed");
    for value in p_rhs2.as_f32_mut_slice() {
        *value = 1.0;
    }
    let p_out2 = prio_mgr
        .alloc_tensor(AiDtype::F32, &[PRIO_N, PRIO_N])
        .expect("alloc prio out2 failed");
    let mut p_desc2 = AiKernelDesc::new(
        &mm_attr(PRIO_N, PRIO_N, PRIO_N),
        AiTargetHint::PREFER_CPU,
        2,
        1,
        &[p_tmp0.desc(), p_rhs2.desc(), p_out2.desc()],
    );
    p_desc2.exec_path = AiExecPath::DIRECT_INLINE;
    let p_id2 = prio_graph
        .push_kernel_depend(p_id0, p_desc2)
        .expect("push prio node2 failed");
    prio_specs.insert(
        (PRIO_TOKEN, p_id2.0),
        (
            p_tmp0.as_f32_slice().as_ptr() as usize,
            p_rhs2.as_f32_slice().as_ptr() as usize,
            p_out2.as_f32_slice().as_ptr() as usize,
            PRIO_N,
            PRIO_N,
            PRIO_N,
        ),
    );
    _prio_keep.push(p_rhs2);

    let prio_blob = prio_graph.freeze().expect("freeze prio graph failed");
    let prio_entry = prio_blob.submit_entry(PRIO_TOKEN);
    let prio_order = Arc::new(Mutex::new(Vec::new()));
    let prio_stop = Arc::new(AtomicBool::new(false));
    let prio_specs = Arc::new(Mutex::new(prio_specs));
    let prio_run = {
        let specs = prio_specs.clone();
        let order = prio_order.clone();
        move |token: u32, node_id: u32| -> bool {
            if token != PRIO_TOKEN {
                return true;
            }
            order.lock().unwrap().push(node_id);
            let spec = specs.lock().unwrap().get(&(token, node_id)).copied();
            if let Some((l, r, o, m, n, k)) = spec {
                di_matmul(l as *const f32, r as *const f32, o as *mut f32, m, n, k);
                true
            } else {
                false
            }
        }
    };
    let prio_cpus = pick_executor_cpus(1);
    let prio_handles = spawn_executors_on(
        &main_dev,
        1,
        ExecutorPolicy::single_thread().with_max_batch(1),
        prio_stop.clone(),
        prio_run,
        &prio_cpus,
    )
    .expect("spawn prio executors failed");
    submit_graph(&channel, &prio_entry).expect("submit prio graph failed");
    let prio_res = wait_graph_complete_timeout(&prio_entry, &channel, Duration::from_secs(10));
    let _prio_stats = shutdown_executors(&main_dev, &prio_stop, prio_handles);
    let prio_order = prio_order.lock().unwrap().clone();
    let prio_expect = vec![p_id0.0, p_id1.0, p_id2.0];
    let prio_values_ok = prio_res.is_ok()
        && p_tmp0.as_f32_slice().iter().all(|v| *v == PRIO_N as f32)
        && p_out1.as_f32_slice().iter().all(|v| *v == PRIO_N as f32)
        && p_out2
            .as_f32_slice()
            .iter()
            .all(|v| *v == (PRIO_N * PRIO_N) as f32);
    println!(
        "k3_test: critical-path priority {} (order = {:?}, expect = {:?})",
        if prio_values_ok && prio_order == prio_expect {
            "PASS"
        } else {
            "FAIL"
        },
        prio_order,
        prio_expect
    );

    println!("continue , current avoid kernel access user addr");
    loop {}
}
