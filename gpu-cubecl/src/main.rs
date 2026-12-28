use cubecl::cuda::{CudaDevice, CudaRuntime};
use cubecl::prelude::*;
use std::time::Instant;

// ---- Kernel 1: 32x32 shared-memory tiled matmul, written in Rust -----------------------------
#[cube(launch)]
fn matmul_tiled<F: Float>(a: &Array<F>, b: &Array<F>, c: &mut Array<F>, n: u32, #[comptime] tile: u32) {
    let mut a_s = SharedMemory::<F>::new((tile * tile) as usize);
    let mut b_s = SharedMemory::<F>::new((tile * tile) as usize);
    let tx = UNIT_POS_X;
    let ty = UNIT_POS_Y;
    let row = CUBE_POS_Y * tile + ty;
    let col = CUBE_POS_X * tile + tx;
    let mut s = F::new(0.0);
    for t in 0..(n / tile) {
        a_s[(ty * tile + tx) as usize] = a[(row * n + t * tile + tx) as usize];
        b_s[(ty * tile + tx) as usize] = b[((t * tile + ty) * n + col) as usize];
        sync_cube();
        #[unroll]
        for k in 0..tile {
            s += a_s[(ty * tile + k) as usize] * b_s[(k * tile + tx) as usize];
        }
        sync_cube();
    }
    c[(row * n + col) as usize] = s;
}

// ---- Kernel 2: 128x128 block tile, 8x8 register tile per thread (256 threads) ----------------
#[cube(launch)]
fn matmul_block<F: Float>(
    a: &Array<F>,
    b: &Array<F>,
    c: &mut Array<F>,
    n: u32,
    #[comptime] bm: u32,
    #[comptime] bn: u32,
    #[comptime] bk: u32,
    #[comptime] tm: u32,
    #[comptime] tn: u32,
) {
    let nthreads = (bm / tm) * (bn / tn);
    let tid = UNIT_POS_X;
    let thread_col = tid % (bn / tn);
    let thread_row = tid / (bn / tn);
    let mut a_s = SharedMemory::<F>::new((bm * bk) as usize);
    let mut b_s = SharedMemory::<F>::new((bk * bn) as usize);

    let a_base = CUBE_POS_Y * bm * n;
    let b_base = CUBE_POS_X * bn;
    let inner_row_a = tid / bk;
    let inner_col_a = tid % bk;
    let stride_a = nthreads / bk;
    let inner_row_b = tid / bn;
    let inner_col_b = tid % bn;
    let stride_b = nthreads / bn;

    let mut res = Array::<F>::new((tm * tn) as usize);
    let mut reg_m = Array::<F>::new(tm as usize);
    let mut reg_n = Array::<F>::new(tn as usize);
    #[unroll]
    for i in 0..(tm * tn) {
        res[i as usize] = F::new(0.0);
    }

    for kt in 0..(n / bk) {
        let k0 = kt * bk;
        #[unroll]
        for o in 0..(bm / stride_a) {
            let r = inner_row_a + o * stride_a;
            a_s[(r * bk + inner_col_a) as usize] = a[(a_base + r * n + k0 + inner_col_a) as usize];
        }
        #[unroll]
        for o in 0..(bk / stride_b) {
            let r = inner_row_b + o * stride_b;
            b_s[(r * bn + inner_col_b) as usize] = b[(b_base + (k0 + r) * n + inner_col_b) as usize];
        }
        sync_cube();
        #[unroll]
        for d in 0..bk {
            #[unroll]
            for i in 0..tm {
                reg_m[i as usize] = a_s[((thread_row * tm + i) * bk + d) as usize];
            }
            #[unroll]
            for j in 0..tn {
                reg_n[j as usize] = b_s[(d * bn + thread_col * tn + j) as usize];
            }
            #[unroll]
            for i in 0..tm {
                #[unroll]
                for j in 0..tn {
                    res[(i * tn + j) as usize] += reg_m[i as usize] * reg_n[j as usize];
                }
            }
        }
        sync_cube();
    }
    let c_base = (CUBE_POS_Y * bm + thread_row * tm) * n + CUBE_POS_X * bn + thread_col * tn;
    #[unroll]
    for i in 0..tm {
        #[unroll]
        for j in 0..tn {
            c[(c_base + i * n + j) as usize] = res[(i * tn + j) as usize];
        }
    }
}

fn main() {
    let sizes: Vec<usize> = std::env::args()
        .nth(1)
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![1024, 2048]);
    let reps: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(5);
    let device = CudaDevice::new(0);
    let client = CudaRuntime::client(&device);

    for &n in &sizes {
        let mut a = vec![0f32; n * n];
        let mut b = vec![0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = ((i * 7 + j * 3) % 10) as f32 / 10.0;
                b[i * n + j] = ((i * 5 + j * 11) % 10) as f32 / 10.0;
            }
        }
        let a_h = client.create_from_slice(f32::as_bytes(&a));
        let b_h = client.create_from_slice(f32::as_bytes(&b));
        let flops = 2.0 * (n as f64).powi(3);
        let nu = n as u32;

        for variant in ["tiled", "blocktiled"] {
            let c_h = client.empty(n * n * std::mem::size_of::<f32>());
            let launch = || {
                if variant == "tiled" {
                    matmul_tiled::launch::<f32, CudaRuntime>(
                        &client,
                        CubeCount::Static(nu / 32, nu / 32, 1),
                        CubeDim::new_2d(32, 32),
                        unsafe { ArrayArg::from_raw_parts(a_h.clone(), n * n) },
                        unsafe { ArrayArg::from_raw_parts(b_h.clone(), n * n) },
                        unsafe { ArrayArg::from_raw_parts(c_h.clone(), n * n) },
                        nu,
                        32,
                    );
                } else {
                    matmul_block::launch::<f32, CudaRuntime>(
                        &client,
                        CubeCount::Static(nu / 128, nu / 128, 1),
                        CubeDim::new_1d(256),
                        unsafe { ArrayArg::from_raw_parts(a_h.clone(), n * n) },
                        unsafe { ArrayArg::from_raw_parts(b_h.clone(), n * n) },
                        unsafe { ArrayArg::from_raw_parts(c_h.clone(), n * n) },
                        nu,
                        128, 128, 8, 8, 8,
                    );
                }
            };
            launch(); // warm-up / JIT compile
            cubecl::future::block_on(client.sync()).unwrap();
            let mut best = f64::MAX;
            for _ in 0..reps {
                let t = Instant::now();
                launch();
                cubecl::future::block_on(client.sync()).unwrap();
                best = best.min(t.elapsed().as_secs_f64());
            }
            let bytes = client.read_one(c_h).unwrap();
            let sum: f64 = f32::from_bytes(&bytes).iter().map(|&x| x as f64).sum();
            println!("cubecl-rust {variant:<10} n={n} best={best:.6}s {:.1} GFLOP/s checksum={sum:.2}", flops / best / 1e9);
        }
    }
}
