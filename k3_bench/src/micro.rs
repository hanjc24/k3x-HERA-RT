//! K3-only single-worker INT8 GEMM microbench. No DAG/STEP or cross-VLEN migration.
use crate::{bind, crc32, rvv};
use k3_aiRuntime::matmul::{Backend, PackedB, matmul_i8};
use std::{hint::black_box, thread, time::Instant};

const SHAPES: [(usize, usize, usize); 6] = [
    (32, 64, 32),
    (32, 32, 32),
    (64, 64, 64),
    (128, 128, 128),
    (256, 256, 256),
    (512, 512, 512),
];

struct Case {
    m: usize,
    k: usize,
    n: usize,
    a: Vec<i8>,
    b: Vec<i8>,
    expected: Vec<i32>,
}

impl Case {
    fn new(m: usize, k: usize, n: usize) -> Self {
        let mut seed = 0x93ad_1c87u32;
        let mut input = |len| {
            (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as i8
                })
                .collect::<Vec<_>>()
        };
        let a = input(m * k);
        let b = input(k * n);
        // Independent reference on X100; at K <= 512 the signed sum fits i32.
        let mut expected = vec![0i32; m * n];
        for (lhs, dst) in a.chunks_exact(k).zip(expected.chunks_exact_mut(n)) {
            for (&x, rhs) in lhs.iter().zip(b.chunks_exact(n)) {
                for (z, &y) in dst.iter_mut().zip(rhs) {
                    *z += i32::from(x) * i32::from(y);
                }
            }
        }
        Self {
            m,
            k,
            n,
            a,
            b,
            expected,
        }
    }

    fn measure(&self, cpu: usize, mode: usize) {
        let (m, k, n) = (self.m, self.k, self.n);
        let width = if cpu == 4 { 32 } else { 128 };
        let backend = match (cpu, mode) {
            (4, 0) => Backend::Scalar,
            (4 | 12, 1) => Backend::Rvv,
            (12, 2..=4) => Backend::Ime,
            _ => unreachable!(),
        };
        let packed = (mode == 3).then(|| PackedB::new(&self.b, k, n).unwrap());
        let mut c = vec![0i32; m * n];
        let samples = if m == 512 { 5 } else { 7 };
        let reps = if mode == 4 {
            (32768 / (k * n)).max(1)
        } else {
            (1048576 / (m * k * n)).max(1)
        };
        let mut times = Vec::with_capacity(samples);
        // One warm-up group. Every group starts poisoned, then all entries
        // are checked after stopping the clock, including the final packed B.
        for group in 0..=samples {
            rvv::check_cpu(cpu);
            assert_eq!(rvv::width(), width);
            c.fill(i32::MIN);
            let mut last_pack = None;
            let start = Instant::now();
            for _ in 0..reps {
                // SAFETY: run() pins verified K3 CPU4/12; only CPU12 enters IME.
                unsafe {
                    if mode == 4 {
                        last_pack =
                            Some(black_box(PackedB::new(black_box(&self.b), k, n).unwrap()));
                    } else if let Some(b) = &packed {
                        b.run(black_box(&self.a), black_box(&mut c), m).unwrap();
                    } else {
                        let used = matmul_i8(
                            black_box(&self.a),
                            black_box(&self.b),
                            black_box(&mut c),
                            m,
                            k,
                            n,
                            backend,
                        )
                        .unwrap();
                        assert_eq!(used, backend);
                    }
                }
            }
            let elapsed = start.elapsed().as_nanos();
            rvv::check_cpu(cpu);
            if let Some(b) = last_pack {
                // SAFETY: mode 4 only runs on the same pinned IME worker.
                unsafe { b.run(&self.a, &mut c, m) }.unwrap();
            }
            if let Some(i) = c.iter().zip(&self.expected).position(|(x, y)| x != y) {
                panic!(
                    "cpu={cpu} mode={mode} shape={m}x{k}x{n} index={i} got={} expected={}",
                    c[i], self.expected[i]
                );
            }
            if group != 0 {
                let ns = elapsed / reps as u128;
                assert!(ns > 0);
                times.push(ns);
            }
        }
        times.sort_unstable();
        let line = format!(
            "HG2,{cpu},{width},{m},{k},{n},{mode},1,{samples},{reps},{},{},{}",
            times[0],
            times[samples / 2],
            times[samples - 1]
        );
        let crc = crc32(line.as_bytes());
        for _ in 0..5 {
            println!("{line},{crc:08x}");
        }
    }
}

/// Only enable in an image for the verified K3 COM260 IFX CPU/ISA layout.
pub fn run() {
    let cases = thread::spawn(|| {
        bind(4);
        assert_eq!(rvv::width(), 32);
        SHAPES
            .into_iter()
            .map(|(m, k, n)| {
                let case = Case::new(m, k, n);
                case.measure(4, 0);
                case.measure(4, 1);
                case
            })
            .collect::<Vec<_>>()
    })
    .join()
    .unwrap();
    thread::spawn(move || {
        bind(12);
        assert_eq!(rvv::width(), 128);
        for case in cases {
            for mode in 1..=4 {
                case.measure(12, mode);
            }
        }
    })
    .join()
    .unwrap();
}
