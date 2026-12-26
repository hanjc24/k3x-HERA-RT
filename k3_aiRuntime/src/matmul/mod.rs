//! DirectInline signed INT8 GEMM. Dense row-major A[m,k] × B[k,n] → C[m,n].
//! Overwrites C (no bias, scaling, or saturation). Accumulation wraps at 32 bits.

mod ime;
pub use ime::PackedB;
#[cfg(target_arch = "riscv64")]
pub use ime::with_scratch;
#[cfg(target_arch = "riscv64")]
mod rvv;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Scalar,
    Rvv,
    Ime,
}

/// Portable entry point. Accepts exact dense slices only.
pub fn scalar(
    a: &[i8],
    b: &[i8],
    c: &mut [i32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), &'static str> {
    // SAFETY: Scalar does not require special instructions or affinity.
    unsafe { matmul_i8(a, b, c, m, k, n, Backend::Scalar) }.map(|_| ())
}

/// Returns the backend actually used. Partial tiles use RVV, non-RISC-V
/// builds use Scalar. A target hint is NOT a CPU capability check.
///
/// # Safety
/// On riscv64 the caller must keep this thread pinned to a verified RVV 1.0
/// hart for Rvv/Ime. Request Ime only on a known SpacemiT K3 A100 with
/// user-mode signed IME2 enabled. VLENB alone cannot identify that extension.
pub unsafe fn matmul_i8(
    a: &[i8],
    b: &[i8],
    c: &mut [i32],
    m: usize,
    k: usize,
    n: usize,
    backend: Backend,
) -> Result<Backend, &'static str> {
    if m.checked_mul(k) != Some(a.len())
        || k.checked_mul(n) != Some(b.len())
        || m.checked_mul(n) != Some(c.len())
    {
        return Err("invalid dense matrix size or dimension overflow");
    }
    if c.is_empty() || k == 0 {
        c.fill(0);
        return Ok(Backend::Scalar);
    }
    #[cfg(target_arch = "riscv64")]
    if backend != Backend::Scalar {
        // SAFETY: ISA and pinning guaranteed by caller. Positive checked
        // dimensions above bound every load/store, including RVV tails.
        unsafe {
            if backend == Backend::Ime
                && m.is_multiple_of(8)
                && k.is_multiple_of(16)
                && n.is_multiple_of(8)
            {
                let bytes: usize;
                core::arch::asm!("csrr {}, 0xc22", out(reg) bytes, options(nostack,nomem));
                if bytes == 128 {
                    ime::run(a, b, c, m, k, n);
                    return Ok(Backend::Ime);
                }
            }
            rvv::run(a, b, c, m, k, n);
            return Ok(Backend::Rvv);
        }
    }
    #[cfg(not(target_arch = "riscv64"))]
    let _ = backend;
    for (row, dst) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        dst.fill(0);
        for (&x, rhs) in row.iter().zip(b.chunks_exact(n)) {
            for (sum, &y) in dst.iter_mut().zip(rhs) {
                *sum = sum.wrapping_add(i32::from(x) * i32::from(y));
            }
        }
    }
    Ok(Backend::Scalar)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_rectangular_overwrite() {
        let mut c = [42; 4];
        scalar(
            &[-128, 2, 3, 1, -2, 127],
            &[1, -1, 0, 2, 3, -4],
            &mut c,
            2,
            3,
            2,
        )
        .unwrap();
        assert_eq!(c, [-119, 120, 382, -513]);
    }
    #[test]
    fn shape_and_zero_inner_dimension() {
        let mut c = [5; 2];
        assert!(scalar(&[], &[], &mut c, usize::MAX, 2, 2).is_err());
        assert!(scalar(&[1], &[2], &mut c, 1, 1, 2).is_err());
        assert_eq!(c, [5; 2]);
        scalar(&[], &[], &mut c, 1, 0, 2).unwrap();
        assert_eq!(c, [0; 2]);
    }
    #[test]
    fn wraps_without_saturating() {
        let a = vec![-128; 131072];
        let mut c = [0];
        scalar(&a, &a, &mut c, 1, a.len(), 1).unwrap();
        assert_eq!(c, [i32::MIN]);
    }
}
