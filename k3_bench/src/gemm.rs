//! Board-only mixed D2: 64 independent INT8 GEMMs and a one-element I32 join.
use crate::graph::mixed_hint;
use k3_aiRuntime::{
    fronted::{
        AiDtype, AiExecPath, AiGraphBlob, AiKernelDesc, AiTensorDesc, AiTensorFormat,
        AiTensorLayout, BinaryAttr, GraphManager, KernelOp, MatMulAttr,
    },
    matmul::{Backend, PackedB, matmul_i8},
};
use std::sync::RwLock;

pub const LARGE: bool = option_env!("HB_LARGE").is_some();
pub const M: usize = if LARGE { 256 } else { 32 };
pub const K: usize = if LARGE { 256 } else { 64 };
pub const N: usize = M;
pub const ROOTS: usize = if LARGE { 8 } else { 64 };

fn inputs(m: usize, k: usize, n: usize, seed: usize) -> (Vec<i8>, Vec<i8>) {
    let mut state = seed as u32;
    let mut generate = |len| {
        let mut x: Vec<i8> = (0..len)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as i8
            })
            .collect();
        x[0] = -128;
        x[1] = 127;
        x
    };
    (generate(m * k), generate(k * n))
}

// Independent of all runtime backends. Compute once before submission.
fn reference(a: &[i8], b: &[i8], k: usize, n: usize) -> Vec<i32> {
    let mut c = vec![0; a.len() / k * n];
    for (row, result) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        for (&x, weights) in row.iter().zip(b.chunks_exact(n)) {
            for (out, &y) in result.iter_mut().zip(weights) {
                *out += i32::from(x) * i32::from(y);
            }
        }
    }
    c
}

fn compare(got: &[i32], want: &[i32], context: impl std::fmt::Display) {
    assert_eq!(got.len(), want.len());
    if let Some(i) = got.iter().zip(want).position(|(x, y)| x != y) {
        panic!(
            "{context} mismatch index={i} got={} expected={}",
            got[i], want[i]
        );
    }
}

/// SAFETY: the caller has pinned and checked the CPU and established its ISA.
pub unsafe fn preflight(cpu: usize, backend: Backend) {
    for (m, k, n) in [(9, 17, 11), (8, 16, 8), (16, 32, 24)] {
        let (a, b) = inputs(m, k, n, cpu);
        let want = reference(&a, &b, k, n);
        let mut c = vec![i32::MIN; m * n];
        // SAFETY: same pinned hart as on entry; the odd tile uses RVV fallback.
        let actual = unsafe { matmul_i8(&a, &b, &mut c, m, k, n, backend) }.unwrap();
        let expected = if backend == Backend::Ime && m == 9 {
            Backend::Rvv
        } else {
            backend
        };
        assert_eq!(actual, expected, "preflight cpu={cpu} {m}x{k}x{n}");
        compare(&c, &want, format_args!("cpu={cpu} {actual:?} {m}x{k}x{n}"));
    }
}

fn desc<T>(x: &[T], dtype: AiDtype, dims: &[u32]) -> AiTensorDesc {
    AiTensorDesc::from_user_buffer(
        x.as_ptr() as u64,
        std::mem::size_of_val(x) as u64,
        dtype,
        AiTensorFormat::ANY,
        AiTensorLayout::DENSE,
        dims,
        0,
    )
}

struct Root {
    packed: Option<PackedB>,
    a: Vec<i8>,
    b: Vec<i8>,
    want: Vec<i32>,
    output: RwLock<(u32, Vec<i32>)>,
    #[cfg(target_arch = "riscv64")]
    scratch: std::sync::Mutex<Vec<i8>>,
}

pub struct Matrices {
    roots: Vec<Root>,
    bias: Box<[i32; 1]>,
    join: RwLock<(u32, Box<[i32; 1]>)>,
}

impl Matrices {
    pub fn prepare(&mut self) {
        for root in &mut self.roots {
            root.packed = Some(PackedB::new(&root.b, K, N).unwrap());
        }
    }
    pub fn new(slot: usize) -> (AiGraphBlob, Self) {
        let mut graph = GraphManager::new();
        let mut roots = Vec::with_capacity(64);
        let mut edges = Vec::with_capacity(64);
        let (m, k, n) = (M as u32, K as u32, N as u32);
        for id in 0..ROOTS {
            let (a, b) = inputs(M, K, N, slot * 64 + id);
            let want = reference(&a, &b, K, N);
            let c = vec![i32::MIN; M * N];
            let mut op = AiKernelDesc::new_with_op(
                KernelOp::MAT_MUL,
                &MatMulAttr {
                    m,
                    k,
                    n,
                    batch: 1,
                    accum_dtype: AiDtype::I32,
                    lhs_row_stride: k,
                    lhs_col_stride: 1,
                    lhs_batch_stride: m * k,
                    rhs_row_stride: n,
                    rhs_col_stride: 1,
                    rhs_batch_stride: k * n,
                    out_row_stride: n,
                    out_col_stride: 1,
                    out_batch_stride: m * n,
                    ..Default::default()
                },
                mixed_hint(id),
                2,
                1,
                &[
                    desc(&a, AiDtype::I8, &[m, k]),
                    desc(&b, AiDtype::I8, &[k, n]),
                    desc(&c, AiDtype::I32, &[m, n]),
                ],
            );
            op.exec_path = AiExecPath::DIRECT_INLINE;
            edges.push(graph.push_kernel_depend_many(&[], op).unwrap());
            roots.push(Root {
                packed: None,
                #[cfg(target_arch = "riscv64")]
                scratch: std::sync::Mutex::new(vec![0; if LARGE { M * K + K * N } else { 0 }]),
                a,
                b,
                want,
                output: RwLock::new((0, c)),
            });
        }
        let bias = Box::new([1i32]);
        let out = Box::new([0i32]);
        let mut join = AiKernelDesc::new_with_op(
            KernelOp::ADD,
            &BinaryAttr {
                alpha: 1.,
                beta: 1.,
                ..Default::default()
            },
            mixed_hint(64),
            2,
            1,
            &[
                desc(&roots[0].output.read().unwrap().1[..1], AiDtype::I32, &[1]),
                desc(&bias[..], AiDtype::I32, &[1]),
                desc(&out[..], AiDtype::I32, &[1]),
            ],
        );
        join.exec_path = AiExecPath::DIRECT_INLINE;
        graph.push_kernel_depend_many(&edges, join).unwrap();
        (
            graph.freeze().unwrap(),
            Self {
                roots,
                bias,
                join: RwLock::new((0, out)),
            },
        )
    }

    /// SAFETY: `backend` must be supported on the calling pinned executor.
    pub unsafe fn run(&self, token: u32, id: usize, backend: Backend) -> Option<Backend> {
        if id == ROOTS {
            let mut out = self.join.write().unwrap();
            assert!(token > out.0);
            for r in &self.roots {
                assert_eq!(r.output.read().unwrap().0, token);
            }
            out.1[0] = self.roots[0].output.read().unwrap().1[0] + self.bias[0];
            out.0 = token;
            return None;
        }
        let root = &self.roots[id];
        let mut out = root.output.write().unwrap();
        assert!(token > out.0);
        out.1.fill(i32::MIN); // reject stale outputs on slot reuse
        #[cfg(target_arch = "riscv64")]
        if LARGE && backend == Backend::Ime {
            unsafe {
                k3_aiRuntime::matmul::with_scratch(
                    &root.a,
                    &root.b,
                    &mut out.1,
                    (M, K, N),
                    root.packed.as_ref(),
                    &mut root.scratch.lock().unwrap(),
                )
            };
            out.0 = token;
            return Some(Backend::Ime);
        }
        // SAFETY: caller guarantees ISA; all buffers are disjoint and dense.
        let actual = if let (Some(weights), Backend::Ime) = (&root.packed, backend) {
            unsafe { weights.run(&root.a, &mut out.1, M) }.unwrap();
            Backend::Ime
        } else {
            unsafe { matmul_i8(&root.a, &root.b, &mut out.1, M, K, N, backend) }.unwrap()
        };
        out.0 = token;
        Some(actual)
    }

    pub fn verify(&self, token: u32) {
        for (id, r) in self.roots.iter().enumerate() {
            let out = r.output.read().unwrap();
            assert_eq!(out.0, token);
            compare(&out.1, &r.want, format_args!("token={token} node={id}"));
        }
        let join = self.join.read().unwrap();
        assert_eq!(join.0, token);
        assert_eq!(join.1[0], self.roots[0].want[0] + 1);
    }
}

#[cfg(test)]
#[test]
fn scalar_reference_and_reuse() {
    assert_eq!(reference(&[-128, 127], &[127, -128], 2, 1), [-32512]);
    let (_blob, mat) = Matrices::new(0);
    // SAFETY: scalar backend requires no hardware extensions.
    unsafe { preflight(0, Backend::Scalar) };
    for token in [1, 5] {
        for i in 0..=ROOTS {
            // SAFETY: as above.
            assert_eq!(
                unsafe { mat.run(token, i, Backend::Scalar) },
                (i != ROOTS).then_some(Backend::Scalar)
            );
        }
        mat.verify(token);
    }
}
