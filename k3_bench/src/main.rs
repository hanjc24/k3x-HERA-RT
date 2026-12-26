//! HERA benchmark init. All runs are fail-fast: no failed samples are dropped.
mod gemm;
mod graph;
mod micro;
mod mlp;
mod rvv;

use graph::Slot;
use k3_aiRuntime::fronted::{
    K3_AI_IOC_NODE_STEP, K3_AI_MAX_TAKE, K3_AI_TAKE_READY_WAIT_FOREVER, K3_CHANNEL_COUNT,
    K3_CHANNEL_RECIVERID, K3AiCompleteNodeParam, K3AiNodeStepParam, current_thread_cpus,
    kd_uring::{UringChannel, build_channel, start_executors, stop_executors, submit_graph},
    set_current_thread_affinity,
};
use k3_aiRuntime::matmul::Backend;
use ov_channels::{ChannelId, Receiver, SharedMemory};
use std::{
    fs::File,
    os::{
        fd::AsRawFd,
        raw::{c_int, c_ulong},
    },
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

unsafe extern "C" {
    fn ioctl(fd: c_int, cmd: c_ulong, arg: usize) -> c_int;
}

const SET_POLICY: c_ulong = 0x4B33_00B0;
const WATCHDOG: Duration = Duration::from_secs(8);
const MATMUL: bool = match option_env!("HB_MATMUL") {
    None => false,
    Some(v) => match v.as_bytes() {
        b"0" => false,
        b"1" => true,
        _ => panic!("HB_MATMUL must be 0 or 1"),
    },
};
const MIXED: bool = MATMUL
    || match option_env!("HB_MIXED") {
        None => false,
        Some(v) => match v.as_bytes() {
            b"0" => false,
            b"1" => true,
            _ => panic!("HB_MIXED must be 0 or 1"),
        },
    };
const MIXED_CPUS: [usize; 4] = [4, 5, 12, 13];
const SPEED: bool = option_env!("HB_SPEED").is_some();
const MLP: bool = option_env!("HB_MLP").is_some();

struct Config {
    cpu: usize,
    executors: usize,
    warm: usize,
    samples: usize,
    len: usize,
    reps: usize,
    policies: Vec<usize>,
    cases: Vec<usize>,
}

impl Config {
    fn load() -> Self {
        let parse = |v: &str| v.trim().parse::<usize>().expect("invalid HB option");
        let list = |v: &str| v.split(',').map(parse).collect::<Vec<_>>();
        let cfg = Self {
            cpu: parse(option_env!("HB_CPU").unwrap_or("4")),
            executors: parse(option_env!("HB_EXEC").unwrap_or("4")),
            warm: parse(option_env!("HB_WARM").unwrap_or("5")),
            samples: parse(option_env!("HB_N").unwrap_or("30")),
            len: parse(option_env!("HB_LEN").unwrap_or("1024")),
            reps: parse(option_env!("HB_REPS").unwrap_or(if MATMUL { "1" } else { "8" })),
            policies: list(option_env!("HB_POLICIES").unwrap_or("0,1,2,3")),
            cases: list(option_env!("HB_CASES").unwrap_or(if MIXED {
                "24"
            } else {
                "1,2,24,3,4,5"
            })),
        };
        if MIXED {
            assert_eq!((cfg.cpu, cfg.executors), (4, 4));
            assert_eq!(cfg.cases, [24], "HB_MIXED needs HB_CASES=24");
        }
        if gemm::LARGE {
            assert!(SPEED && MATMUL);
        }
        if MATMUL && !gemm::LARGE {
            assert_eq!((cfg.len, cfg.reps), (gemm::M * gemm::N, 1));
        }
        assert!((1..=8).contains(&cfg.executors));
        assert!(
            cfg.cpu > 0
                && cfg.cpu <= 16 - cfg.executors
                && (cfg.cpu >= 8 || cfg.cpu + cfg.executors <= 8)
        );
        assert!(cfg.warm <= 100_000 && (1..=100_000).contains(&cfg.samples));
        assert!((1..=32768).contains(&cfg.len) && (1..=4096).contains(&cfg.reps));
        assert!(cfg.policies.iter().all(|&s| s <= 13));
        assert!(cfg.cases.iter().all(|d| matches!(d, 1..=6 | 24)));
        cfg
    }
}

fn bind(id: usize) {
    set_current_thread_affinity(id).expect("pin");
    assert_eq!(current_thread_cpus(), vec![id]);
    rvv::check_cpu(id);
}

#[derive(Default)]
struct BatchStats {
    nodes: AtomicUsize,
    batches: AtomicUsize,
    max_taken: AtomicUsize,
}

impl BatchStats {
    fn record(&self, size: usize) {
        self.nodes.fetch_add(size, Ordering::Relaxed);
        self.batches.fetch_add(1, Ordering::Relaxed);
        self.max_taken.fetch_max(size, Ordering::Relaxed);
    }

    fn drain(&self, total: &mut [usize; 3]) {
        total[0] += self.nodes.swap(0, Ordering::AcqRel);
        total[1] += self.batches.swap(0, Ordering::AcqRel);
        total[2] = total[2].max(self.max_taken.swap(0, Ordering::AcqRel));
    }
}

#[derive(Default)]
#[repr(align(128))]
struct Stats {
    width: AtomicUsize,
    all: BatchStats,
    steps: AtomicUsize,
    stages: Vec<BatchStats>,
    // Per pinned worker: prefer-A, prefer-X and unhinted joins.
    placement: [AtomicUsize; 3],
    backends: [AtomicUsize; 3],
}

struct Work {
    slots: Vec<Slot>,
    stats: Vec<Stats>,
    stage_by_node: Vec<usize>,
    stop: AtomicBool,
}

impl Work {
    fn worker(&self, dev: File, index: usize, cpu: usize, mode: usize) {
        bind(cpu);
        let stats = &self.stats[index];
        let width = rvv::width();
        if MIXED {
            assert_eq!(width, if cpu < 8 { 32 } else { 128 });
        }
        let backend = if cpu >= 8 && mode != 2 {
            Backend::Ime
        } else {
            Backend::Rvv
        };
        if MATMUL {
            // SAFETY: opt-in K3-only image; CPU affinity, hart ID and VLENB
            // checked above, known IME harts are 12/13 on the target board.
            unsafe { gemm::preflight(cpu, backend) };
        }
        stats.width.store(width, Ordering::Release);
        // Reuse the two fixed arrays in the UABI struct. In particular, no
        // allocation or free is required per batch on the executor CPU.
        let mut step = K3AiNodeStepParam {
            max_take: K3_AI_MAX_TAKE as u32,
            timeout_us: K3_AI_TAKE_READY_WAIT_FOREVER,
            ..Default::default()
        };
        loop {
            // Account before entering NODE_STEP: it can publish completion and
            // then block until the first submit of the *next* measurement.
            if step.complete_count != 0 {
                stats.steps.fetch_add(1, Ordering::Release);
            }
            step.taken_count = 0;
            // SAFETY: the private stack slot stays live and exclusively
            // borrowed for the full synchronous ioctl, including its wait.
            let rc = unsafe {
                ioctl(
                    dev.as_raw_fd(),
                    K3_AI_IOC_NODE_STEP as c_ulong,
                    (&mut step as *mut K3AiNodeStepParam) as usize,
                )
            };
            assert_eq!(rc, 0, "NODE_STEP");
            step.complete_count = 0;
            let size = step.taken_count as usize;
            if size == 0 {
                if self.stop.load(Ordering::Acquire) {
                    break;
                }
                continue;
            }
            assert!(size <= K3_AI_MAX_TAKE);
            if MIXED {
                // Bind checked getcpu before pool startup. Recheck each successful
                // take so a bad affinity never becomes a plausible hit statistic.
                rvv::check_cpu(cpu);
                assert_eq!(rvv::width(), width);
                if !MLP {
                    for node in &step.taken[..size] {
                        use k3_aiRuntime::fronted::AiTargetHint;
                        let bucket = match graph::mixed_hint(node.node_id as usize) {
                            AiTargetHint::PREFER_A100 => 0,
                            AiTargetHint::PREFER_X100 => 1,
                            _ => 2,
                        };
                        stats.placement[bucket].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            stats.all.record(size);
            // D4/D5 have W=1 and a strict dependency between stages.
            if !self.stage_by_node.is_empty() {
                let stage = self.stage_by_node[step.taken[0].node_id as usize];
                assert!(
                    step.taken[..size]
                        .iter()
                        .all(|node| self.stage_by_node[node.node_id as usize] == stage)
                );
                stats.stages[stage].record(size);
            }
            for (i, node) in step.taken[..size].iter().enumerate() {
                let (token, id) = (node.user_token, node.node_id);
                let slot = token as usize % self.slots.len();
                if MLP {
                    let net = self.slots[slot].net.as_ref().unwrap();
                    // SAFETY: verified K3 worker, as for the GEMM benchmark.
                    if let Some(actual) = unsafe { net.run(token, id as usize, backend) } {
                        assert_eq!(actual, backend);
                        stats.backends[if actual == Backend::Ime { 2 } else { 1 }]
                            .fetch_add(1, Ordering::Relaxed);
                    }
                } else if MATMUL {
                    let matrices = self.slots[slot].matrices.as_ref().unwrap();
                    // SAFETY: preflight and per-take pin and VLENB checks passed.
                    if let Some(actual) = unsafe { matrices.run(token, id as usize, backend) } {
                        let i = match actual {
                            Backend::Scalar => 0,
                            Backend::Rvv => 1,
                            Backend::Ime => 2,
                        };
                        stats.backends[i].fetch_add(1, Ordering::Relaxed);
                    }
                } else {
                    self.slots[slot].run(token, id as usize);
                }
                step.completes[i] = K3AiCompleteNodeParam {
                    user_token: token,
                    node_id: id,
                    status: 0,
                    reserved0: 0,
                };
            }
            step.complete_count = size as u32;
        }
        rvv::check_cpu(cpu);
        assert_eq!(rvv::width(), width);
    }

    fn reset_stats(&self, stages: &[graph::Stage], n: usize) -> ([usize; 4], Vec<[usize; 3]>) {
        let mut totals = [0; 3];
        let mut steps = 0;
        let mut phases = vec![[0; 3]; stages.len()];
        for s in &self.stats {
            steps += s.steps.swap(0, Ordering::AcqRel);
            s.all.drain(&mut totals);
            for (stage, total) in s.stages.iter().zip(&mut phases) {
                stage.drain(total);
            }
        }
        let [nodes, batches, max] = totals;
        if !phases.is_empty() {
            for (stage, counts) in stages.iter().zip(&phases) {
                assert_eq!(counts[0], n * stage.nodes());
            }
            assert_eq!(phases.iter().map(|v| v[1]).sum::<usize>(), batches);
            assert_eq!(phases.iter().map(|v| v[2]).max(), Some(max));
        }
        ([nodes, batches, max, steps], phases)
    }

    fn drain_placement(&self, n: usize) -> Vec<[usize; 3]> {
        if MLP {
            return vec![[0; 3]; self.stats.len()];
        }
        if !MIXED {
            return Vec::new();
        }
        let counts: Vec<[usize; 3]> = self
            .stats
            .iter()
            .map(|s| std::array::from_fn(|i| s.placement[i].swap(0, Ordering::AcqRel)))
            .collect();
        let half = if MATMUL { gemm::ROOTS / 2 } else { 32 };
        for (i, expected) in [half * n, half * n, n].into_iter().enumerate() {
            assert_eq!(counts.iter().map(|row| row[i]).sum::<usize>(), expected);
        }
        counts
    }

    fn drain_backends(&self, placement: &[[usize; 3]]) -> Vec<[usize; 3]> {
        if !MATMUL {
            return Vec::new();
        }
        self.stats
            .iter()
            .zip(placement)
            .map(|(s, p)| {
                let counts = std::array::from_fn(|i| s.backends[i].swap(0, Ordering::AcqRel));
                if !MLP {
                    assert_eq!(counts.iter().sum::<usize>(), p[0] + p[1]);
                }
                counts
            })
            .collect()
    }

    fn phase(
        &self,
        ch: &UringChannel,
        receiver: &Receiver<'_>,
        next: &mut u32,
        n: usize,
    ) -> (Vec<u64>, u64) {
        let mut latency = Vec::with_capacity(n);
        let mut active = vec![None; self.slots.len()];
        let mut sent = 0;
        let mut completed = 0;
        let mut spins = 0u32;
        let mut elapsed = 0;
        let mut start = None;
        loop {
            for (i, state) in active.iter_mut().enumerate() {
                if sent == n {
                    break;
                }
                if state.is_some() {
                    continue;
                }
                // Low bits select an exclusively owned flight slot. The upper
                // bits never repeat, including across warmups and graph types.
                *next = next.checked_add(4).expect("token overflow");
                let token = *next + i as u32;
                let entry = self.slots[i].blob.submit_entry(token);
                let t0 = Instant::now();
                start.get_or_insert(t0);
                *state = Some((token, t0));
                submit_graph(ch, &entry).expect("SUBMIT_GRAPH");
                sent += 1;
            }
            if completed == n {
                break;
            }
            let Some(msg) = receiver.try_recv() else {
                spins = spins.wrapping_add(1);
                if spins.is_multiple_of(1024) {
                    let now = Instant::now();
                    for (token, stamp) in active.iter().flatten() {
                        assert!(
                            now.duration_since(*stamp) < WATCHDOG,
                            "timeout token={token}"
                        );
                    }
                }
                std::hint::spin_loop();
                continue;
            };
            let observed = Instant::now();
            let data = msg.as_data().expect("need v5 completion");
            assert!(data.len() >= 8);
            let token = u32::from_le_bytes(data[..4].try_into().unwrap());
            let status = u32::from_le_bytes(data[4..8].try_into().unwrap());
            assert_eq!(status, 0, "failed token={token}");
            let i = token as usize % active.len();
            let (expected, t0) = active[i].take().expect("spurious completion");
            assert_eq!(token, expected);
            let dt = observed.duration_since(t0);
            assert!(dt < WATCHDOG, "late completion token={token}");
            latency.push(dt.as_nanos() as u64);
            completed += 1;
            if completed == n {
                elapsed = observed.duration_since(start.unwrap()).as_nanos() as u64;
            }
            self.slots[i].verify(token);
        }
        assert!(receiver.try_recv().is_none(), "unexpected extra completion");
        (latency, elapsed)
    }
}

fn percentile(v: &[u64], p: usize) -> u64 {
    v[(v.len() * p).div_ceil(100) - 1]
}

fn crc32(data: &[u8]) -> u32 {
    let mut v = !0u32;
    for &b in data {
        v ^= u32::from(b);
        for _ in 0..8 {
            v = (v >> 1) ^ ((0u32.wrapping_sub(v & 1)) & 0xedb88320);
        }
    }
    !v
}

fn run_case(
    cfg: &Config,
    case: usize,
    ch: &UringChannel,
    receiver: &Receiver<'_>,
    next: &mut u32,
    mode: usize,
    tp: usize,
) {
    let (d, w) = if case == 24 { (2, 4) } else { (case, 1) };
    let (c, e, n, l, r, warm) = (
        cfg.cpu,
        cfg.executors,
        cfg.samples,
        cfg.len,
        cfg.reps,
        cfg.warm,
    );
    let dev = ch.try_clone_dev().unwrap();
    let stages = graph::stages(d);
    let model = MLP.then(|| mlp::Model::new(tp));
    let pool = Arc::new(Work {
        slots: (0..w)
            .map(|i| {
                if let Some(model) = &model {
                    return Slot::mlp(model.clone(), i);
                }
                let mut slot = Slot::new(d, i, l, r);
                if matches!(mode, 4 | 6) {
                    slot.matrices.as_mut().unwrap().prepare();
                }
                slot
            })
            .collect(),
        stats: (0..e)
            .map(|_| Stats {
                stages: stages.iter().map(|_| BatchStats::default()).collect(),
                ..Default::default()
            })
            .collect(),
        stage_by_node: stages
            .iter()
            .enumerate()
            .flat_map(|(i, stage)| std::iter::repeat_n(i, stage.nodes()))
            .collect(),
        stop: AtomicBool::new(false),
    });
    start_executors(&dev).unwrap();
    let workers: Vec<_> = (0..e)
        .map(|i| {
            let fd = dev.try_clone().unwrap();
            let work = pool.clone();
            let cpu = match mode {
                1 => 4 + i,
                2..=4 => 12 + i,
                _ if MIXED => MIXED_CPUS[i],
                _ => c + i,
            };
            thread::spawn(move || work.worker(fd, i, cpu, mode))
        })
        .collect();
    let started = Instant::now();
    while pool
        .stats
        .iter()
        .any(|s| s.width.load(Ordering::Acquire) == 0)
    {
        assert!(started.elapsed() < WATCHDOG, "pool startup timeout");
        thread::sleep(Duration::from_millis(1));
    }
    let v = pool.stats[0].width.load(Ordering::Acquire);
    assert!(
        MIXED
            || pool
                .stats
                .iter()
                .all(|s| s.width.load(Ordering::Acquire) == v)
    );
    for &s in &cfg.policies {
        // This private, process-local bench ioctl takes a value, not a pointer.
        let rc = unsafe { ioctl(dev.as_raw_fd(), SET_POLICY, s) };
        assert_eq!(rc, 0, "SET_POLICY s={s}");
        pool.phase(ch, receiver, next, warm);
        let ([warm_nodes, ..], _) = pool.reset_stats(stages, warm);
        pool.drain_backends(&pool.drain_placement(warm));
        assert_eq!(warm_nodes, warm * pool.slots[0].nodes());
        let (mut latency, elapsed) = pool.phase(ch, receiver, next, n);
        let ([nodes, batches, max_taken, steps], phases) = pool.reset_stats(stages, n);
        let placement = pool.drain_placement(n);
        let backends = pool.drain_backends(&placement);
        assert_eq!(nodes, n * pool.slots[0].nodes());
        assert_eq!(steps, batches);
        assert!(batches > 0 && max_taken > 0 && elapsed > 0);
        latency.sort_unstable();
        let (p50, p99, max) = (
            percentile(&latency, 50),
            percentile(&latency, 99),
            latency[n - 1],
        );
        if MLP {
            let rvv: usize = backends.iter().map(|v| v[1]).sum();
            let ime: usize = backends.iter().map(|v| v[2]).sum();
            assert_eq!(rvv + ime, (2 * tp + 1) * n);
            let line = format!(
                "ML2,{tp},{mode},{w},{s},{warm},{n},{p50},{p99},{elapsed},{nodes},{batches},{rvv},{ime}"
            );
            for _ in 0..6 {
                println!("{line},{:08x}", crc32(line.as_bytes()));
            }
            continue;
        }
        if SPEED {
            let rvv: usize = backends.iter().map(|v| v[1]).sum();
            let ime: usize = backends.iter().map(|v| v[2]).sum();
            assert_eq!(rvv + ime, n * gemm::ROOTS);
            let line = format!(
                "HE2,{mode},{w},{s},{warm},{n},{p50},{p99},{elapsed},{nodes},{batches},{rvv},{ime}"
            );
            for _ in 0..6 {
                println!("{line},{:08x}", crc32(line.as_bytes()));
            }
            continue;
        }
        let line = format!(
            "HB1,{d},{w},{s},{n},{c},{e},{v},{l},{r},{warm},{p50},{p99},{max},{elapsed},{nodes},{batches},{max_taken},{steps}"
        );
        let check = crc32(line.as_bytes());
        for _ in 0..3 {
            println!("{line},{check:08x}");
        }
        for (i, [a, x, joins]) in placement.into_iter().enumerate() {
            let cpu = MIXED_CPUS[i];
            let width = pool.stats[i].width.load(Ordering::Acquire);
            let line = format!("HM1,{d},{w},{s},{n},{cpu},{width},{a},{x},{joins}");
            let check = crc32(line.as_bytes());
            for _ in 0..5 {
                println!("{line},{check:08x}");
            }
        }
        for (i, [scalar, rvv, ime]) in backends.into_iter().enumerate() {
            let cpu = MIXED_CPUS[i];
            let width = pool.stats[i].width.load(Ordering::Acquire);
            let line = format!(
                "HG1,{d},{w},{s},{n},{cpu},{width},{},{},{},{scalar},{rvv},{ime}",
                gemm::M,
                gemm::K,
                gemm::N
            );
            let check = crc32(line.as_bytes());
            for _ in 0..5 {
                println!("{line},{check:08x}");
            }
        }
        for (phase, [nodes, batches, max_taken]) in phases.into_iter().enumerate() {
            let line = format!("HP1,{d},{w},{s},{n},{c},{e},{phase},{nodes},{batches},{max_taken}");
            let check = crc32(line.as_bytes());
            for _ in 0..5 {
                println!("{line},{check:08x}");
            }
        }
    }
    pool.stop.store(true, Ordering::Release);
    stop_executors(&dev).unwrap();
    for handle in workers {
        handle.join().unwrap();
    }
}

fn park() -> ! {
    loop {
        thread::sleep(Duration::from_secs(60));
    }
}

fn main() {
    std::panic::set_hook(Box::new(|e| {
        println!("HERA_BOARD_DONE FAIL {e}");
        park();
    }));
    let cfg = Config::load();
    bind(0);
    let ch = build_channel().unwrap();
    // A single consumer owns completion processing. Do not concurrently call
    // wait_graph_complete: out-of-order deliveries go directly to their slot.
    let shm = unsafe { SharedMemory::<K3_CHANNEL_COUNT>::at(ch.shared.user_va) };
    let receiver = shm.receiver(ChannelId::new(K3_CHANNEL_RECIVERID)).unwrap();
    let mut next = 0;
    println!("HB_START cases={:?} policies={:?}", cfg.cases, cfg.policies);
    if MLP {
        assert!(MATMUL && !SPEED && cfg.policies == [13]);
        for (index, mode) in [1, 4, 6].into_iter().enumerate() {
            for case in [2, 24] {
                if option_env!("HB_TP_AUTO") == Some("1") {
                    let tp = mlp::auto_tp(mode, if case == 24 { 4 } else { 1 });
                    run_case(&cfg, case, &ch, &receiver, &mut next, mode, tp);
                    continue;
                }
                for j in 0..3 {
                    run_case(
                        &cfg,
                        case,
                        &ch,
                        &receiver,
                        &mut next,
                        mode,
                        [1, 2, 4][(index + j) % 3],
                    );
                }
            }
        }
    } else if SPEED {
        assert!(MATMUL && cfg.policies == [13]);
        if !gemm::LARGE {
            micro::run();
        }
        for mode in 1..=6 {
            for case in [2, 24] {
                run_case(&cfg, case, &ch, &receiver, &mut next, mode, 1);
            }
        }
    } else {
        for &case in &cfg.cases {
            run_case(&cfg, case, &ch, &receiver, &mut next, 0, 1);
        }
    }
    println!("HERA_BOARD_DONE PASS");
    park();
}

#[cfg(test)]
mod tests {
    #[test]
    fn mixed_d2_counts() {
        use super::*;
        use k3_aiRuntime::fronted::AiTargetHint;
        let roots = if MATMUL { gemm::ROOTS } else { 64 };
        assert_eq!(graph::mixed_hint(roots), AiTargetHint::PREFER_CPU);
        assert!(
            (0..roots / 2).all(|i| graph::mixed_hint(2 * i) == AiTargetHint::PREFER_A100
                && graph::mixed_hint(2 * i + 1) == AiTargetHint::PREFER_X100)
        );
        if MIXED {
            let work = Work {
                slots: vec![],
                stats: (0..4).map(|_| Stats::default()).collect(),
                stage_by_node: vec![],
                stop: AtomicBool::new(false),
            };
            let counts = if MLP {
                // MLP records actual GEMM backends, not alternating D2 hints.
                work.stats[0].backends[1].store(3, Ordering::Relaxed);
                let placement = work.drain_placement(1);
                assert_eq!(work.drain_backends(&placement)[0], [0, 3, 0]);
                assert_eq!(work.drain_backends(&placement)[0], [0; 3]);
                [[0; 3]; 4]
            } else if roots == 8 {
                [[0, 2, 0], [0, 2, 0], [2, 0, 1], [2, 0, 0]]
            } else {
                [[4, 12, 0], [2, 14, 0], [12, 4, 1], [14, 2, 0]]
            };
            for (worker, row) in work.stats.iter().zip(counts) {
                for (counter, value) in worker.placement.iter().zip(row) {
                    counter.store(value, Ordering::Relaxed);
                }
            }
            assert_eq!(work.drain_placement(1), counts);
            assert_eq!(work.drain_placement(0), [[0; 3]; 4]);
        }
    }
    #[test]
    fn phase_totals_and_reset() {
        use super::*;
        let stages = graph::stages(4);
        let work = Work {
            slots: vec![],
            stats: (0..2)
                .map(|_| Stats {
                    stages: stages.iter().map(|_| BatchStats::default()).collect(),
                    ..Default::default()
                })
                .collect(),
            stage_by_node: vec![],
            stop: AtomicBool::new(false),
        };
        for (i, stage) in stages.iter().enumerate() {
            let size = if i == 1 { 8 } else { 1 };
            for j in 0..stage.nodes() / size {
                let s = &work.stats[j % 2];
                s.all.record(size);
                s.stages[i].record(size);
                s.steps.fetch_add(1, Ordering::Release);
            }
        }
        let (all, phases) = work.reset_stats(stages, 1);
        assert_eq!(all, [81, 25, 8, 25]);
        assert_eq!(phases, [[8, 8, 1], [64, 8, 8], [1, 1, 1], [8, 8, 1]]);
        assert_eq!(work.reset_stats(stages, 0), ([0; 4], vec![[0; 3]; 4]));
    }

    #[test]
    fn checksum_and_quantile() {
        assert_eq!(super::crc32(b"123456789"), 0xcbf43926);
        let v: Vec<_> = (1..=101).collect();
        assert_eq!(super::percentile(&v, 50), 51);
        assert_eq!(super::percentile(&v, 99), 100);
    }
}
