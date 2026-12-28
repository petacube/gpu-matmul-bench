use core::mem::MaybeUninit;
use cuda_std::{address_space, kernel, thread};

const T: usize = 32;

#[kernel]
pub unsafe fn tiled(a: *const f32, b: *const f32, c: *mut f32, n: u32) {
    #[address_space(shared)]
    static mut AS: [MaybeUninit<f32>; T * T] = [MaybeUninit::uninit(); T * T];
    #[address_space(shared)]
    static mut BS: [MaybeUninit<f32>; T * T] = [MaybeUninit::uninit(); T * T];
    let n = n as usize;
    let tx = thread::thread_idx_x() as usize;
    let ty = thread::thread_idx_y() as usize;
    let row = thread::block_idx_y() as usize * T + ty;
    let col = thread::block_idx_x() as usize * T + tx;
    let pa = &raw mut AS as *mut f32;
    let pb = &raw mut BS as *mut f32;
    let mut s = 0.0f32;
    let mut t = 0;
    while t < n {
        unsafe {
            *pa.add(ty * T + tx) = *a.add(row * n + t + tx);
            *pb.add(ty * T + tx) = *b.add((t + ty) * n + col);
        }
        thread::sync_threads();
        for k in 0..T {
            unsafe { s += *pa.add(ty * T + k) * *pb.add(k * T + tx) };
        }
        thread::sync_threads();
        t += T;
    }
    unsafe { *c.add(row * n + col) = s };
}

const BM: usize = 128;
const BN: usize = 128;
const BK: usize = 8;
const TM: usize = 8;
const TN: usize = 8;
const NT: usize = (BM / TM) * (BN / TN);

#[kernel]
pub unsafe fn blocktiled(a: *const f32, b: *const f32, c: *mut f32, n: u32) {
    #[address_space(shared)]
    static mut AS: [MaybeUninit<f32>; BM * BK] = [MaybeUninit::uninit(); BM * BK];
    #[address_space(shared)]
    static mut BS: [MaybeUninit<f32>; BK * BN] = [MaybeUninit::uninit(); BK * BN];
    let n = n as usize;
    let pa = &raw mut AS as *mut f32;
    let pb = &raw mut BS as *mut f32;
    let tid = thread::thread_idx_x() as usize;
    let (tcol, trow) = (tid % (BN / TN), tid / (BN / TN));
    let (crow, ccol) = (thread::block_idx_y() as usize, thread::block_idx_x() as usize);
    let a0 = crow * BM * n;
    let b0 = ccol * BN;
    let (ra, ca, sa) = (tid / BK, tid % BK, NT / BK);
    let (rb, cb, sb) = (tid / BN, tid % BN, NT / BN);
    let mut res = [0.0f32; TM * TN];
    let mut k0 = 0;
    while k0 < n {
        for o in 0..BM / sa {
            let r = ra + o * sa;
            unsafe { *pa.add(r * BK + ca) = *a.add(a0 + r * n + k0 + ca) };
        }
        for o in 0..BK / sb {
            let r = rb + o * sb;
            unsafe { *pb.add(r * BN + cb) = *b.add(b0 + (k0 + r) * n + cb) };
        }
        thread::sync_threads();
        for d in 0..BK {
            let mut rm = [0.0f32; TM];
            let mut rn = [0.0f32; TN];
            for i in 0..TM {
                rm[i] = unsafe { *pa.add((trow * TM + i) * BK + d) };
            }
            for j in 0..TN {
                rn[j] = unsafe { *pb.add(d * BN + tcol * TN + j) };
            }
            for i in 0..TM {
                for j in 0..TN {
                    res[i * TN + j] += rm[i] * rn[j];
                }
            }
        }
        thread::sync_threads();
        k0 += BK;
    }
    let c0 = (crow * BM + trow * TM) * n + ccol * BN + tcol * TN;
    for i in 0..TM {
        for j in 0..TN {
            unsafe { *c.add(c0 + i * n + j) = res[i * TN + j] };
        }
    }
}

macro_rules! step {
        ($d:expr, $pa:ident, $pb:ident, $res:ident, $trow:ident, $tcol:ident) => {{
            let d: usize = $d;
            let mut rm = [0.0f32; TM];
            let mut rn = [0.0f32; TN];
            for i in 0..TM {
                rm[i] = unsafe { *$pa.add(($trow * TM + i) * BK + d) };
            }
            for j in 0..TN {
                rn[j] = unsafe { *$pb.add(d * BN + $tcol * TN + j) };
            }
            for i in 0..TM {
                for j in 0..TN {
                    $res[i * TN + j] += rm[i] * rn[j];
                }
            }
        }};
}

#[kernel]
pub unsafe fn blockunroll(a: *const f32, b: *const f32, c: *mut f32, n: u32) {
    #[address_space(shared)]
    static mut AS: [MaybeUninit<f32>; BM * BK] = [MaybeUninit::uninit(); BM * BK];
    #[address_space(shared)]
    static mut BS: [MaybeUninit<f32>; BK * BN] = [MaybeUninit::uninit(); BK * BN];
    let n = n as usize;
    let pa = &raw mut AS as *mut f32;
    let pb = &raw mut BS as *mut f32;
    let tid = thread::thread_idx_x() as usize;
    let (tcol, trow) = (tid % (BN / TN), tid / (BN / TN));
    let (crow, ccol) = (thread::block_idx_y() as usize, thread::block_idx_x() as usize);
    let a0 = crow * BM * n;
    let b0 = ccol * BN;
    let (ra, ca, sa) = (tid / BK, tid % BK, NT / BK);
    let (rb, cb, sb) = (tid / BN, tid % BN, NT / BN);
    let mut res = [0.0f32; TM * TN];
    let mut k0 = 0;
    while k0 < n {
        for o in 0..BM / sa {
            let r = ra + o * sa;
            unsafe { *pa.add(r * BK + ca) = *a.add(a0 + r * n + k0 + ca) };
        }
        for o in 0..BK / sb {
            let r = rb + o * sb;
            unsafe { *pb.add(r * BN + cb) = *b.add(b0 + (k0 + r) * n + cb) };
        }
        thread::sync_threads();
        step!(0, pa, pb, res, trow, tcol);
        step!(1, pa, pb, res, trow, tcol);
        step!(2, pa, pb, res, trow, tcol);
        step!(3, pa, pb, res, trow, tcol);
        step!(4, pa, pb, res, trow, tcol);
        step!(5, pa, pb, res, trow, tcol);
        step!(6, pa, pb, res, trow, tcol);
        step!(7, pa, pb, res, trow, tcol);
        thread::sync_threads();
        k0 += BK;
    }
    let c0 = (crow * BM + trow * TM) * n + ccol * BN + tcol * TN;
    for i in 0..TM {
        for j in 0..TN {
            unsafe { *c.add(c0 + i * n + j) = res[i * TN + j] };
        }
    }
}
