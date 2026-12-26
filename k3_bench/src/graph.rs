use k3_aiRuntime::fronted::{
    AiDtype, AiExecPath, AiGraphBlob, AiKernelDesc, AiTargetHint, AiTensorDesc, AiTensorFormat,
    AiTensorLayout, BinaryAttr, GraphManager, KernelOp,
};
use std::sync::RwLock;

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
        4 => {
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
    input: Vec<f32>,
    ops: Vec<Op>,
}

impl Slot {
    pub fn new(d: usize, slot: usize, len: usize, reps: usize) -> Self {
        let input: Vec<_> = (0..len).map(|i| (i % 251 + slot * 257) as f32).collect();
        let mut graph = GraphManager::new();
        let mut ops: Vec<Op> = Vec::new();
        let mut ids = Vec::new();
        for (i, deps) in topology(d).into_iter().enumerate() {
            let barrier = d != 1 && i + 1 == [0, 32, 65, 49, 24][d];
            let n = if barrier { 1 } else { len };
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
                AiTargetHint::PREFER_CPU,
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
            input,
            ops,
        }
    }

    pub fn nodes(&self) -> usize {
        self.ops.len()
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
        for (d, size) in [(1, 32), (2, 65), (3, 49), (4, 24)] {
            let slot = Slot::new(d, 3, 17, 2);
            assert_eq!(slot.nodes(), size);
            for token in [3, 7] {
                for id in 0..size {
                    slot.run(token, id);
                }
                slot.verify(token);
            }
        }
    }
}
