use k3_aiRuntime::fronted::{
    AiDtype, AiExecPath, AiGraphBlob, AiKernelDesc, AiTargetHint, AiTensorDesc, AiTensorFormat,
    AiTensorLayout, BinaryAttr, GraphManager, KernelOp,
};
use std::sync::RwLock;

// Root IDs alternate preferences; D2's final barrier is deliberately neutral.
pub fn mixed_hint(id: usize) -> AiTargetHint {
    match id {
        i if i == 64 || (crate::MATMUL && i == crate::gemm::ROOTS) => AiTargetHint::PREFER_CPU,
        0..64 if id.is_multiple_of(2) => AiTargetHint::PREFER_A100,
        0..64 => AiTargetHint::PREFER_X100,
        _ => panic!("invalid mixed D2 node"),
    }
}

#[derive(Clone, Copy)]
pub enum Stage {
    Chain(usize),
    Parallel(usize),
    Join,
}

impl Stage {
    pub fn nodes(self) -> usize {
        match self {
            Self::Chain(n) | Self::Parallel(n) => n,
            Self::Join => 1,
        }
    }
}

pub fn stages(d: usize) -> &'static [Stage] {
    use Stage::*;
    match d {
        4 => &[Chain(8), Parallel(64), Join, Chain(8)],
        5 => &[
            Parallel(32),
            Join,
            Chain(4),
            Parallel(8),
            Join,
            Parallel(64),
            Join,
        ],
        _ => &[],
    }
}

// Node IDs are topological. A multi-input node is a control barrier: it
// computes one real addition on its first input, not a fictitious 64-way ADD.
fn topology(d: usize) -> Vec<Vec<usize>> {
    let chain = |n: usize| {
        (0..n)
            .map(|i| i.checked_sub(1).into_iter().collect())
            .collect::<Vec<Vec<_>>>()
    };
    match d {
        1 => chain(32),
        2 => {
            let mut g = vec![vec![]; 64];
            g.push((0..64).collect());
            g
        }
        3 => {
            let mut g = chain(16);
            g.resize(48, vec![]);
            g.push((15..48).collect());
            g
        }
        4 | 5 => {
            let mut g = Vec::new();
            let mut parents = vec![];
            for &stage in stages(d) {
                let start = g.len();
                for _ in 0..stage.nodes() {
                    g.push(parents.clone());
                    if matches!(stage, Stage::Chain(_)) {
                        parents = vec![g.len() - 1];
                    }
                }
                if !matches!(stage, Stage::Chain(_)) {
                    parents = (start..g.len()).collect();
                }
            }
            g
        }
        // Original 24-node D4 retained under a distinct case number.
        6 => {
            let mut g = chain(8);
            let mut prev = vec![];
            for _ in 0..3 {
                let root = g.len();
                g.push(prev);
                g.extend((0..4).map(|_| vec![root]));
                prev = (root + 1..root + 5).collect();
            }
            prev.push(7);
            g.push(prev);
            g
        }
        _ => panic!("invalid graph {d}"),
    }
}

fn desc(x: &[f32]) -> AiTensorDesc {
    AiTensorDesc::from_user_buffer(
        x.as_ptr() as u64,
        std::mem::size_of_val(x) as u64,
        AiDtype::F32,
        AiTensorFormat::ANY,
        AiTensorLayout::DENSE,
        &[x.len() as u32],
        0,
    )
}

struct Output {
    token: u32,
    data: Vec<f32>,
}

struct Op {
    deps: Vec<usize>,
    bias: Vec<f32>,
    expected_bias: usize,
    output: RwLock<Output>,
    reps: usize,
}

// One immutable blob + disjoint backing buffers per in-flight slot. Ordinary
// process memory suffices because all descriptors are DIRECT_INLINE only.
pub struct Slot {
    pub blob: AiGraphBlob,
    pub net: Option<crate::mlp::Network>,
    pub matrices: Option<crate::gemm::Matrices>,
    input: Vec<f32>,
    ops: Vec<Op>,
}

impl Slot {
    pub fn mlp(model: std::sync::Arc<crate::mlp::Model>, slot: usize) -> Self {
        let (blob, net) = crate::mlp::Network::new(model, slot);
        Self {
            blob,
            net: Some(net),
            matrices: None,
            input: vec![],
            ops: vec![],
        }
    }
    pub fn new(d: usize, slot: usize, len: usize, reps: usize) -> Self {
        if crate::MATMUL && d == 2 {
            let (blob, matrices) = crate::gemm::Matrices::new(slot);
            return Self {
                blob,
                net: None,
                matrices: Some(matrices),
                input: Vec::new(),
                ops: Vec::new(),
            };
        }
        let input: Vec<_> = (0..len).map(|i| (i % 251 + slot * 257) as f32).collect();
        let mut graph = GraphManager::new();
        let mut ops: Vec<Op> = Vec::new();
        let mut ids = Vec::new();
        let graph_deps = topology(d);
        let count = graph_deps.len();
        for (i, deps) in graph_deps.into_iter().enumerate() {
            // Internal joins need a full-width output to feed the next stage.
            let barrier = deps.len() > 1 && (d != 6 || i + 1 == count);
            let n = if barrier && i + 1 == count { 1 } else { len };
            let (lhs, offset) = match deps.first() {
                None => (desc(&input[..n]), 0),
                Some(&pred) => {
                    let op = &ops[pred];
                    (desc(&op.output.read().unwrap().data[..n]), op.expected_bias)
                }
            };
            let bias = vec![(i + 1) as f32; n];
            let data = vec![0.; n];
            let mut kernel = AiKernelDesc::new_with_op(
                KernelOp::ADD,
                &BinaryAttr {
                    alpha: 1.,
                    beta: 1.,
                    ..Default::default()
                },
                if crate::MIXED && d == 2 {
                    mixed_hint(i)
                } else {
                    AiTargetHint::PREFER_CPU
                },
                2,
                1,
                &[lhs, desc(&bias), desc(&data)],
            );
            kernel.exec_path = AiExecPath::DIRECT_INLINE;
            let edges: Vec<_> = deps.iter().map(|&p| ids[p]).collect();
            ids.push(graph.push_kernel_depend_many(&edges, kernel).unwrap());
            ops.push(Op {
                deps,
                bias,
                expected_bias: offset + i + 1,
                output: RwLock::new(Output { token: 0, data }),
                reps: if barrier { 1 } else { reps },
            });
        }
        Self {
            blob: graph.freeze().unwrap(),
            net: None,
            matrices: None,
            input,
            ops,
        }
    }

    pub fn nodes(&self) -> usize {
        if let Some(net) = &self.net {
            return net.nodes();
        }
        if self.matrices.is_some() {
            crate::gemm::ROOTS + 1
        } else {
            self.ops.len()
        }
    }

    pub fn run(&self, token: u32, id: usize) {
        let op = &self.ops[id];
        let mut out = op.output.write().unwrap();
        assert!(
            token > out.token,
            "duplicate or late dispatch token={token} node={id}"
        );
        // All dependencies must already have run with this token, not merely
        // contain a plausible value left by the previous use of this slot.
        for &p in op.deps.iter().skip(1) {
            assert_eq!(self.ops[p].output.read().unwrap().token, token);
        }
        let pred = op.deps.first().map(|&p| self.ops[p].output.read().unwrap());
        let x = if let Some(prev) = &pred {
            assert_eq!(prev.token, token);
            &prev.data
        } else {
            &self.input
        };
        crate::rvv::add(&x[..op.bias.len()], &op.bias, &mut out.data, op.reps);
        out.token = token;
    }

    pub fn verify(&self, token: u32) {
        if let Some(net) = &self.net {
            return net.verify(token);
        }
        if let Some(mat) = &self.matrices {
            return mat.verify(token);
        }
        for (i, op) in self.ops.iter().enumerate() {
            let out = op.output.read().unwrap();
            assert_eq!(out.token, token, "missing node={i}");
            let bias = op.expected_bias as f32;
            assert!(
                out.data
                    .iter()
                    .zip(&self.input)
                    .all(|(&z, &x)| z == x + bias),
                "wrong output token={token} node={i}"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sizes_and_slot_reuse() {
        for (d, size) in [(1, 32), (2, 65), (3, 49), (4, 81), (5, 111), (6, 24)] {
            let slot = Slot::new(d, 3, 17, 2);
            let size = if d == 2 && crate::MATMUL {
                crate::gemm::ROOTS + 1
            } else {
                size
            };
            assert_eq!(slot.nodes(), size);
            for token in [3, 7] {
                for id in 0..size {
                    if let Some(mat) = &slot.matrices {
                        // SAFETY: scalar backend does not require a particular CPU.
                        unsafe { mat.run(token, id, k3_aiRuntime::matmul::Backend::Scalar) };
                    } else {
                        slot.run(token, id);
                    }
                }
                slot.verify(token);
            }
        }
    }

    #[test]
    fn frontier_transitions() {
        let d4 = topology(4);
        assert!(d4[8..72].iter().all(|p| p == &[7]));
        assert_eq!(d4[72], (8..72).collect::<Vec<_>>());
        assert_eq!(d4[73], [72]);
        let d5 = topology(5);
        assert_eq!(d5[32], (0..32).collect::<Vec<_>>());
        assert!(d5[37..45].iter().all(|p| p == &[36]));
        assert_eq!(d5[45], (37..45).collect::<Vec<_>>());
        assert!(d5[46..110].iter().all(|p| p == &[45]));
        assert_eq!(d5[110], (46..110).collect::<Vec<_>>());
    }
}
