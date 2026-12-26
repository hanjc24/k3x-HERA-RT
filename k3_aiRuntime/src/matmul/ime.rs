//! K3 A100 Xsmti8i32mm. SpacemiT IME v0.6 §§5.1.3–6, 8.1:
//! https://www.spacemit.com/community/document/info?nodepath=ai/architecture/ime_extension.md&lang=en

// Each 128-byte vector holds eight contiguous 16-byte reduction runs.
// Pack once so the inner K loop can stream both panels with unit stride.
#[cfg(any(test, target_arch = "riscv64"))]
fn pack_a(a: &[i8], m: usize, k: usize) -> Vec<i8> {
    let mut left = vec![0; m * k];
    fill_a(a, m, k, &mut left);
    left
}

#[cfg(any(test, target_arch = "riscv64"))]
fn fill_a(a: &[i8], m: usize, k: usize, left: &mut [i8]) {
    for i in (0..m).step_by(8) {
        for p in (0..k).step_by(16) {
            for r in 0..8 {
                let src = (i + r) * k + p;
                let dst = i * k + p * 8 + r * 16;
                left[dst..dst + 16].copy_from_slice(&a[src..src + 16]);
            }
        }
    }
}

fn pack_b(b: &[i8], k: usize, n: usize) -> Vec<i8> {
    let mut right = vec![0; n * k];
    fill_b(b, k, n, &mut right);
    right
}

fn fill_b(b: &[i8], k: usize, n: usize, right: &mut [i8]) {
    for j in (0..n).step_by(8) {
        for p in (0..k).step_by(16) {
            let tile = &mut right[j * k + p * 8..][..128];
            for q in 0..16 {
                let row = &b[(p + q) * n + j..][..8];
                for col in 0..8 {
                    tile[col * 16 + q] = row[col];
                }
            }
        }
    }
}

/// Immutable, reusable copy of dense row-major B[k,n] in K3 A100 IME layout.
/// Keep the original weights for any RVV fallback on other executors.
pub struct PackedB {
    right: Vec<i8>,
    k: usize,
    n: usize,
}

impl PackedB {
    /// Pack once on any CPU. Requires positive K and N divisible by 16 and 8.
    pub fn new(b: &[i8], k: usize, n: usize) -> Result<Self, &'static str> {
        if k == 0
            || n == 0
            || !k.is_multiple_of(16)
            || !n.is_multiple_of(8)
            || k.checked_mul(n) != Some(b.len())
        {
            return Err("invalid IME B: expected dense nonempty 16x8 tiles");
        }
        Ok(Self {
            right: pack_b(b, k, n),
            k,
            n,
        })
    }

    /// Pack dense A[m,k] on each call and overwrite C[m,n]. M must be a
    /// positive multiple of 8. Never silently substitutes another backend.
    ///
    /// # Safety
    /// On riscv64 the thread must remain pinned to a K3 A100 with RVV and
    /// signed IME2 enabled. VLENB alone does not establish IME support.
    pub unsafe fn run(&self, a: &[i8], c: &mut [i32], m: usize) -> Result<(), &'static str> {
        if m == 0
            || !m.is_multiple_of(8)
            || m.checked_mul(self.k) != Some(a.len())
            || m.checked_mul(self.n) != Some(c.len())
        {
            return Err("invalid IME A or C: expected exact dense matrices with M divisible by 8");
        }
        debug_assert_eq!(self.right.len(), self.k * self.n);
        #[cfg(target_arch = "riscv64")]
        {
            let bytes: usize;
            // SAFETY: caller ensures RVV and IME; shapes checked here and in new.
            unsafe {
                core::arch::asm!("csrr {}, 0xc22", out(reg) bytes, options(nostack, nomem));
                if bytes != 128 {
                    return Err("IME requires VLENB=128");
                }
                run_packed(a, &self.right, c, m, self.k, self.n);
            }
            Ok(())
        }
        #[cfg(not(target_arch = "riscv64"))]
        Err("IME requires a K3 A100 executor")
    }
}

/// Overwrite row-major C with signed A × B, accumulating modulo 2³².
///
/// # Safety
/// Caller must stay pinned to an IME-enabled K3 A100 with VLENB=128 and RVV
/// enabled. Dimensions must be positive multiples of (8,16,8), and all three
/// matrix sizes must fit their respective slices without arithmetic overflow.
#[cfg(target_arch = "riscv64")]
pub(super) unsafe fn run(a: &[i8], b: &[i8], c: &mut [i32], m: usize, k: usize, n: usize) {
    if b.len() <= 2048 {
        let mut right = [0i8; 2048];
        fill_b(b, k, n, &mut right);
        return unsafe { run_packed(a, &right, c, m, k, n) };
    }
    let right = pack_b(b, k, n);
    // SAFETY: same contract as run; right holds the entire packed B.
    unsafe { run_packed(a, &right, c, m, k, n) };
}

// Same safety contract as run, except that right is the result of pack_b.
#[cfg(target_arch = "riscv64")]
unsafe fn run_packed(a: &[i8], right: &[i8], c: &mut [i32], m: usize, k: usize, n: usize) {
    let mut scratch = [0i8; 2048];
    let packed;
    let left: &[i8] = if a.len() <= scratch.len() {
        fill_a(a, m, k, &mut scratch);
        &scratch
    } else {
        packed = pack_a(a, m, k);
        &packed
    };
    unsafe { multiply(left, right, c, m, k, n) };
}

/// Allocation-free IME call with caller-owned M*K + K*N scratch bytes.
/// # Safety
/// Same pinned K3 A100 ISA contract as PackedB::run.
#[cfg(target_arch = "riscv64")]
pub unsafe fn with_scratch(
    a: &[i8],
    b: &[i8],
    c: &mut [i32],
    shape: (usize, usize, usize),
    weights: Option<&PackedB>,
    scratch: &mut [i8],
) {
    let (m, k, n) = shape;
    assert!(m > 0 && k > 0 && n > 0 && m % 8 == 0 && k % 16 == 0 && n % 8 == 0);
    assert_eq!(m.checked_mul(k), Some(a.len()));
    assert_eq!(k.checked_mul(n), Some(b.len()));
    assert_eq!(m.checked_mul(n), Some(c.len()));
    let (left, right) = scratch.split_at_mut(a.len());
    fill_a(a, m, k, left);
    let panel = if let Some(p) = weights {
        assert_eq!((k, n), (p.k, p.n));
        &p.right[..]
    } else {
        fill_b(b, k, n, right);
        &right[..]
    };
    unsafe { multiply(left, panel, c, m, k, n) };
}

#[cfg(target_arch = "riscv64")]
unsafe fn multiply(left: &[i8], right: &[i8], c: &mut [i32], m: usize, k: usize, n: usize) {
    let mut tile = [0i32; 64];
    for i in (0..m).step_by(8) {
        for j in (0..n).step_by(8) {
            // SAFETY: each panel spans 8*k bytes, exactly k/16 full loads.
            // v16:v17 store 64 i32s; LMUL=2 only for zeroing and writeback.
            unsafe {
                core::arch::asm!(
                    ".option push", ".option arch,+v",
                    "vsetvli {vl}, zero, e32, m2, ta, ma",
                    "vmv.v.i v16, 0",
                    "vsetvli {vl}, zero, e8, m1, ta, ma",
                    "2:",
                    "vle8.v v0, ({lhs})",
                    "vle8.v v1, ({rhs})",
                    // smt.vmadot v16, v0, v1, i8: funct7=0x71, funct3=3, opcode=0x2b.
                    ".word 0xe210382b",
                    "addi {lhs}, {lhs}, 128",
                    "addi {rhs}, {rhs}, 128",
                    "addi {blocks}, {blocks}, -1",
                    "bnez {blocks}, 2b",
                    "vsetvli {vl}, zero, e32, m2, ta, ma",
                    "vse32.v v16, ({dst})",
                    ".option pop",
                    lhs = inout(reg) left[i*k..].as_ptr() => _,
                    rhs = inout(reg) right[j*k..].as_ptr() => _,
                    blocks = inout(reg) k / 16 => _,
                    dst = in(reg) tile.as_mut_ptr(),
                    vl = out(reg) _,
                    out("v0") _, out("v1") _, out("v16") _, out("v17") _,
                    options(nostack),
                );
            }
            for (r, row) in tile.chunks_exact(8).enumerate() {
                let start = (i + r) * n + j;
                c[start..start + 8].copy_from_slice(row);
            }
        }
    }
}

#[cfg(test)]
#[test]
fn packed_tiles_match_row_major_gemm() {
    let (m, k, n) = (16, 48, 24);
    let a: Vec<_> = (0..m * k).map(|i| (i * 17 + 3) as i8).collect();
    let b: Vec<_> = (0..k * n).map(|i| (i * 11 + 5) as i8).collect();
    let left = pack_a(&a, m, k);
    let packed = PackedB::new(&b, k, n).unwrap();
    let right = &packed.right;
    for i in 0..m {
        for j in 0..n {
            let mut actual = 0;
            for p in (0..k).step_by(16) {
                let x = i / 8 * 8 * k + p * 8 + i % 8 * 16;
                let y = j / 8 * 8 * k + p * 8 + j % 8 * 16;
                for q in 0..16 {
                    actual += i32::from(left[x + q]) * i32::from(right[y + q]);
                }
            }
            let expected: i32 = (0..k)
                .map(|p| i32::from(a[i * k + p]) * i32::from(b[p * n + j]))
                .sum();
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn rejects_invalid_weights() {
    assert!(PackedB::new(&[], 0, 8).is_err());
    assert!(PackedB::new(&[], 16, 0).is_err());
    assert!(PackedB::new(&[0; 120], 15, 8).is_err());
    assert!(PackedB::new(&[0; 112], 16, 7).is_err());
    assert!(PackedB::new(&[0; 127], 16, 8).is_err());
    assert!(PackedB::new(&[], usize::MAX - 15, 8).is_err());
}

#[cfg(not(target_arch = "riscv64"))]
#[test]
fn no_false_ime_success_or_output_changes_on_host() {
    let weights = PackedB::new(&[1; 128], 16, 8).unwrap();
    let mut out = [42; 64];
    // SAFETY: no ISA or affinity preconditions outside riscv64.
    unsafe {
        assert!(weights.run(&[0; 127], &mut out, 8).is_err());
        assert!(weights.run(&[0; 128], &mut out[..63], 8).is_err());
        assert!(weights.run(&[], &mut out, usize::MAX - 7).is_err());
        assert!(weights.run(&[0; 112], &mut out[..56], 7).is_err());
        assert_eq!(
            weights.run(&[0; 128], &mut out, 8),
            Err("IME requires a K3 A100 executor")
        );
    }
    assert_eq!(out, [42; 64]);
}
