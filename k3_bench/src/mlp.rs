//! Shared-memory column TP. Each SCALE callback concatenates output columns
//! and fuses ReLU + requantization. The output projection remains unsplit.
use k3_aiRuntime::{
    fronted::*,
    matmul::{Backend, PackedB, matmul_i8},
};
use std::sync::{Arc, Mutex, RwLock};
const D: [usize; 4] = [256, 512, 256, 64];
pub const B: usize = 128;

/// Empirical throughput choices for this exact model and four-worker pools.
/// Select before constructing weights and edges, never during a submission.
pub fn auto_tp(mode: usize, window: usize) -> usize {
    match (mode, window) {
        (1, 1) => 4,
        (1, 4) | (6, 1 | 4) => 2,
        (4, 1 | 4) => 1,
        _ => panic!("no TP profile for pool {mode}, window {window}"),
    }
}

#[test]
fn measured_tp_profile() {
    for (mode, expected) in [(1, [4, 2]), (4, [1, 1]), (6, [2, 2])] {
        assert_eq!([1, 4].map(|w| auto_tp(mode, w)), expected);
    }
}

fn random(seed: &mut u32, len: usize, span: u32) -> Vec<i8> {
    (0..len)
        .map(|_| {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((*seed >> 8) % (2 * span + 1)) as i8 - span as i8
        })
        .collect()
}
struct Shard {
    w: Vec<i8>,
    packed: PackedB,
}
struct Layer {
    full: Vec<i8>,
    shards: Vec<Shard>,
}
pub struct Model(Vec<Layer>);
impl Model {
    pub fn new(tp: usize) -> Arc<Self> {
        assert!(matches!(tp, 1 | 2 | 4));
        let mut seed = 0x4d4c5033;
        Arc::new(Self(
            D.windows(2)
                .enumerate()
                .map(|(i, d)| {
                    let (k, n) = (d[0], d[1]);
                    let parts = if i == 2 { 1 } else { tp };
                    let width = n / parts;
                    let full = random(&mut seed, k * n, 3);
                    let shards = (0..parts)
                        .map(|s| {
                            let w: Vec<_> = full
                                .chunks_exact(n)
                                .flat_map(|row| row[s * width..(s + 1) * width].iter().copied())
                                .collect();
                            let packed = PackedB::new(&w, k, width).unwrap();
                            Shard { w, packed }
                        })
                        .collect();
                    Layer { full, shards }
                })
                .collect(),
        ))
    }
}
struct Output {
    token: u32,
    z: Vec<i32>,
    scratch: Vec<i8>,
}
enum Op {
    Gemm(usize, usize),
    Gather(usize),
}
pub struct Network {
    model: Arc<Model>,
    ops: Vec<Op>,
    // A read lock permits sibling shards to consume the same activation concurrently.
    x: Vec<RwLock<(u32, Vec<i8>)>>,
    outputs: Vec<Vec<Mutex<Output>>>,
    expected: Vec<Vec<i32>>,
}
fn tensor<T>(v: &[T], dtype: AiDtype, n: usize) -> AiTensorDesc {
    AiTensorDesc::from_user_buffer(
        v.as_ptr() as u64,
        std::mem::size_of_val(v) as u64,
        dtype,
        AiTensorFormat::ANY,
        AiTensorLayout::DENSE,
        &[B as u32, n as u32],
        0,
    )
}
impl Network {
    pub fn nodes(&self) -> usize {
        self.ops.len()
    }
    pub fn new(model: Arc<Model>, slot: usize) -> (AiGraphBlob, Self) {
        let mut seed = 0x12345678 + slot as u32;
        let mut reference = random(&mut seed, B * D[0], 31);
        let mut x = vec![RwLock::new((0, reference.clone()))];
        let mut outputs = vec![];
        let mut expected = vec![];
        let mut ops = vec![];
        let mut graph = GraphManager::new();
        let mut parents = vec![];
        for (i, layer) in model.0.iter().enumerate() {
            let (k, n) = (D[i], D[i + 1]);
            let width = n / layer.shards.len();
            // Independent, unsplit reference from the original row-major weights.
            let mut y = vec![0i32; B * n];
            for (r, row) in reference.chunks_exact(k).enumerate() {
                for (p, &v) in row.iter().enumerate() {
                    for (out, &weight) in y[r * n..(r + 1) * n]
                        .iter_mut()
                        .zip(&layer.full[p * n..(p + 1) * n])
                    {
                        *out += i32::from(v) * i32::from(weight);
                    }
                }
            }
            assert!(y.iter().any(|&v| v != 0));
            let mut edges = vec![];
            let mut tensors = vec![];
            let mut results = vec![];
            for (s, part) in layer.shards.iter().enumerate() {
                let z = vec![i32::MIN; B * width];
                let at = MatMulAttr {
                    m: B as u32,
                    k: k as u32,
                    n: width as u32,
                    batch: 1,
                    lhs_row_stride: k as u32,
                    lhs_col_stride: 1,
                    rhs_row_stride: width as u32,
                    rhs_col_stride: 1,
                    out_row_stride: width as u32,
                    out_col_stride: 1,
                    accum_dtype: AiDtype::I32,
                    ..Default::default()
                };
                let mut op = AiKernelDesc::new_with_op(
                    KernelOp::MAT_MUL,
                    &at,
                    if i == 2 {
                        AiTargetHint::PREFER_X100
                    } else {
                        AiTargetHint::PREFER_A100
                    },
                    2,
                    1,
                    &[
                        tensor(&x[i].read().unwrap().1, AiDtype::I8, k),
                        tensor(&part.w, AiDtype::I8, width),
                        tensor(&z, AiDtype::I32, width),
                    ],
                );
                op.exec_path = AiExecPath::DIRECT_INLINE;
                edges.push(graph.push_kernel_depend_many(&parents, op).unwrap());
                ops.push(Op::Gemm(i, s));
                tensors.push(tensor(&z, AiDtype::I32, width));
                results.push(Mutex::new(Output {
                    token: 0,
                    z,
                    scratch: vec![0; B * k],
                }));
            }
            outputs.push(results);
            if i < 2 {
                reference = y
                    .iter()
                    .map(|&v| ((v.max(0) + 16) / 32).min(127) as i8)
                    .collect();
                let activation = vec![-1i8; B * n];
                tensors.push(tensor(&activation, AiDtype::I8, n));
                x.push(RwLock::new((0, activation)));
                let mut scale = AiKernelDesc::new_with_op(
                    KernelOp::SCALE,
                    &UnaryAttr {
                        alpha: 1.0 / 32.0,
                        ..Default::default()
                    },
                    AiTargetHint::PREFER_X100,
                    edges.len() as u32,
                    1,
                    &tensors,
                );
                scale.exec_path = AiExecPath::DIRECT_INLINE;
                parents = vec![graph.push_kernel_depend_many(&edges, scale).unwrap()];
                ops.push(Op::Gather(i));
            }
            expected.push(y);
        }
        (
            graph.freeze().unwrap(),
            Self {
                model,
                ops,
                x,
                outputs,
                expected,
            },
        )
    }
    /// Safety: worker is pinned and supports the selected backend.
    pub unsafe fn run(&self, token: u32, id: usize, backend: Backend) -> Option<Backend> {
        match self.ops[id] {
            Op::Gemm(i, s) => {
                let input = self.x[i].read().unwrap();
                if i != 0 {
                    assert_eq!(input.0, token);
                }
                let layer = &self.model.0[i];
                let part = &layer.shards[s];
                let shape = (B, D[i], D[i + 1] / layer.shards.len());
                let mut out = self.outputs[i][s].lock().unwrap();
                assert!(token > out.token);
                let Output { z, scratch, .. } = &mut *out;
                z.fill(i32::MIN);
                let used = if backend == Backend::Ime {
                    #[cfg(target_arch = "riscv64")]
                    {
                        unsafe {
                            k3_aiRuntime::matmul::with_scratch(
                                &input.1,
                                &part.w,
                                z,
                                shape,
                                Some(&part.packed),
                                scratch,
                            )
                        };
                        Backend::Ime
                    }
                    #[cfg(not(target_arch = "riscv64"))]
                    {
                        let _ = (scratch, &part.packed);
                        panic!("IME requires K3");
                    }
                } else {
                    unsafe { matmul_i8(&input.1, &part.w, z, shape.0, shape.1, shape.2, backend) }
                        .unwrap()
                };
                out.token = token;
                Some(used)
            }
            Op::Gather(i) => {
                let mut out = self.x[i + 1].write().unwrap();
                assert!(token > out.0);
                let n = D[i + 1];
                let width = n / self.outputs[i].len();
                for (s, shard) in self.outputs[i].iter().enumerate() {
                    let src = shard.lock().unwrap();
                    assert_eq!(src.token, token);
                    for (dst, row) in out.1.chunks_exact_mut(n).zip(src.z.chunks_exact(width)) {
                        for (v, &t) in dst[s * width..(s + 1) * width].iter_mut().zip(row) {
                            *v = ((t + 16) >> 5).clamp(0, 127) as i8;
                        }
                    }
                }
                out.0 = token;
                None
            }
        }
    }
    pub fn verify(&self, token: u32) {
        for (i, want) in self.expected.iter().enumerate() {
            let n = D[i + 1];
            let width = n / self.outputs[i].len();
            for (s, shard) in self.outputs[i].iter().enumerate() {
                let out = shard.lock().unwrap();
                assert_eq!(out.token, token);
                assert!(
                    out.z
                        .chunks_exact(width)
                        .zip(want.chunks_exact(n))
                        .all(|(a, b)| a == &b[s * width..(s + 1) * width]),
                    "layer {i} shard {s} token {token}"
                );
            }
            if i < 2 {
                let a = self.x[i + 1].read().unwrap();
                assert_eq!(a.0, token);
                assert!(
                    a.1.iter()
                        .zip(want)
                        .all(|(&v, &t)| i32::from(v) == ((t.max(0) + 16) / 32).min(127))
                );
            }
        }
    }
}
#[test]
fn parallel_and_serial_match() {
    let mut reference = None;
    for tp in [1, 2, 4] {
        let (_, net) = Network::new(Model::new(tp), 0);
        assert_eq!(net.nodes(), 2 * tp + 3);
        for t in [1, 5] {
            for base in [0, tp + 1] {
                std::thread::scope(|scope| {
                    for id in (base..base + tp).rev() {
                        let net = &net;
                        scope.spawn(move || unsafe { net.run(t, id, Backend::Scalar) });
                    }
                });
                unsafe { net.run(t, base + tp, Backend::Scalar) };
            }
            unsafe { net.run(t, net.nodes() - 1, Backend::Scalar) };
            net.verify(t);
        }
        if let Some(want) = &reference {
            assert_eq!(want, &net.expected);
        } else {
            reference = Some(net.expected);
        }
    }
}
