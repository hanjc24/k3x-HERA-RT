#[cfg(target_arch = "riscv64")]
use std::arch::asm;

#[cfg(target_arch = "riscv64")]
pub fn check_cpu(expected: usize) {
    let mut id = u32::MAX;
    let rc: isize;
    // Linux RISC-V SYS_getcpu. Starry returns 0 or a negative errno.
    unsafe {
        asm!("ecall", inlateout("a0") (&mut id as *mut u32 as usize) => rc,
        in("a1") 0usize,in("a2") 0usize,in("a7") 168usize,options(nostack));
    }
    assert_eq!(rc, 0, "getcpu failed");
    assert_eq!(id as usize, expected);
}

#[cfg(target_arch = "riscv64")]
pub fn width() -> usize {
    let bytes: usize;
    unsafe {
        asm!(".option push", ".option arch,+v", "csrr {b},vlenb", ".option pop",b=out(reg)bytes,options(nostack));
    }
    assert!((1..=1024).contains(&bytes));
    bytes
}

#[cfg(target_arch = "riscv64")]
#[inline(never)]
pub fn add(x: &[f32], y: &[f32], z: &mut [f32], reps: usize) {
    assert_eq!(x.len(), y.len());
    assert_eq!(x.len(), z.len());
    for _ in 0..reps {
        let mut i = 0;
        while i < x.len() {
            let vl: usize;
            // SAFETY: all three buffers cover AVL elements, z is exclusive,
            // and the worker stays pinned for its entire RVV lifetime.
            unsafe {
                asm!(".option push", ".option arch,+v", "vsetvli {vl},{n},e32,m1,ta,ma",
                "vle32.v v8,({a})", "vle32.v v9,({b})", "vfadd.vv v10,v8,v9", "vse32.v v10,({c})", ".option pop",
                vl=out(reg)vl,n=in(reg)x.len()-i,a=in(reg)x.as_ptr().add(i),b=in(reg)y.as_ptr().add(i),c=in(reg)z.as_mut_ptr().add(i),out("v8") _,out("v9") _,out("v10") _,options(nostack));
            }
            assert!(vl > 0 && vl <= x.len() - i);
            i += vl;
        }
    }
}

#[cfg(not(target_arch = "riscv64"))]
pub fn check_cpu(_: usize) {
    panic!("benchmark requires RISC-V")
}
#[cfg(not(target_arch = "riscv64"))]
pub fn width() -> usize {
    panic!("benchmark requires RVV")
}
#[cfg(not(target_arch = "riscv64"))]
pub fn add(x: &[f32], y: &[f32], z: &mut [f32], _: usize) {
    for ((out, a), b) in z.iter_mut().zip(x).zip(y) {
        *out = a + b;
    }
}
