//! Signed i8 × i8 → wrapping i32, row-major, RVV 1.0 only.

/// Overwrite C, sharing each vector of B across up to four rows of A.
///
/// # Safety
/// The caller must provide an RVV-capable thread pinned to a fixed VLEN.
/// The slices must cover the stated matrix dimensions.
#[cfg(target_arch = "riscv64")]
pub(super) unsafe fn run(a: &[i8], b: &[i8], c: &mut [i32], m: usize, k: usize, n: usize) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(m <= c.len() / n && k <= b.len() / n && k <= a.len() / m);
    if k == 0 {
        c[..m * n].fill(0);
        return;
    }

    macro_rules! tile {
        ($row:expr, $(($offset:literal, $acc:literal, $ptr:ident)),+) => {{
            let mut j = 0;
            while j < n {
                let vl: usize;
                // e32,m4 and e16,m2 have identical VLMAX. vle8 uses EMUL=1;
                // widening MAC consumes signed i16 lanes and accumulates in i32.
                // SAFETY: the row loop guarantees all expanded row indices fit.
                // Each load/store spans exactly vl <= n-j consecutive columns.
                unsafe {
                    core::arch::asm!(
                        ".option push", ".option arch,+v",
                        "vsetvli {vl}, {left}, e32, m4, ta, ma",
                        $(concat!("vmv.v.i ", $acc, ", 0"),)+
                        "vsetvli zero, zero, e16, m2, ta, ma",
                        "2:",
                        "vle8.v v4, ({bp})",
                        "vsext.vf2 v6, v4",
                        $(concat!("lb {x}, 0({", stringify!($ptr), "})"),
                          concat!("addi {", stringify!($ptr), "}, {", stringify!($ptr), "}, 1"),
                          concat!("vwmacc.vx ", $acc, ", {x}, v6"),)+
                        "add {bp}, {bp}, {stride}",
                        "addi {count}, {count}, -1",
                        "bnez {count}, 2b",
                        $(concat!("vse32.v ", $acc, ", ({cp})"),
                          "add {cp}, {cp}, {out_stride}",)+
                        ".option pop",
                        vl = out(reg) vl, left = in(reg) n-j,
                        bp = inout(reg) b.as_ptr().add(j) => _,
                        cp = inout(reg) c.as_mut_ptr().add($row*n+j) => _,
                        stride = in(reg) n, out_stride = in(reg) n*4,
                        count = inout(reg) k => _, x = out(reg) _,
                        $($ptr = inout(reg) a.as_ptr().add(($row+$offset)*k) => _,)+
                        out("v4") _, out("v6") _, out("v7") _,
                        out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                        out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                        out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                        options(nostack),
                    );
                }
                j += vl;
            }
        }};
    }

    let mut i = 0;
    while m - i >= 4 {
        tile!(
            i,
            (0, "v8", p0),
            (1, "v12", p1),
            (2, "v16", p2),
            (3, "v20", p3)
        );
        i += 4;
    }
    while i < m {
        tile!(i, (0, "v8", p0));
        i += 1;
    }
}
