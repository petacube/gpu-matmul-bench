// Ported to Rust from the CPU matmul in Modular's MAX kernels (github.com/modular/modular, commit 2bd626c,
// max/kernels/src/linalg/matmul/cpu). This file is a modified version, not the original.
// Copyright (c) 2026, Modular Inc. All rights reserved.
// Licensed under the Apache License v2.0 with LLVM Exceptions (see LICENSE-APACHE-LLVM in this folder).
// Rust port of MAX's CPU matmul (linalg/matmul/cpu): Goto-style tiling, packed B,
// register-blocked AVX2/FMA microkernel (4 rows x 3 vectors of f64), single thread.
// Tuning constants are MAX's values for AVX2 (no AVX-512) and f64.
use std::arch::x86_64::*;
use std::hint::black_box;
use std::time::Instant;

const SIMD: usize = 4; // f64 lanes in a 256-bit vector
const KROWS: usize = 4; // microkernel rows (MAX: MicroKernelShape(4, 3) on AVX2)
const KCOLS: usize = 3 * SIMD; // 12 columns
const PACK_CACHE_ELEMS: usize = 256 * 1024 / 8; // MAX: 256 KiB budget for the packed B tile
const PREFETCH_K: usize = 4; // MAX: get_matmul_prefetch_b_distance_k()

fn tile_n_k(n: usize, k: usize) -> (usize, usize) {
    // MAX calculate_tile_n_k
    let largest_tile_k = PACK_CACHE_ELEMS / KCOLS;
    let tile_k = largest_tile_k.min(k);
    let max_tile_n_inner = PACK_CACHE_ELEMS / tile_k / KCOLS;
    let tile_n_inner = max_tile_n_inner.min(n.div_ceil(KCOLS));
    (tile_n_inner * KCOLS, tile_k)
}

/// R rows x (V*4) columns of C += A[R x kt] * Bpacked[kt x V*4].
#[inline(always)]
unsafe fn micro<const R: usize, const V: usize>(
    a: *const f64, lda: usize, bp: *const f64, c: *mut f64, ldc: usize, kt: usize, first: bool,
) {
    let mut acc = [[_mm256_setzero_pd(); V]; R];
    if !first {
        for r in 0..R {
            for v in 0..V {
                acc[r][v] = _mm256_loadu_pd(c.add(r * ldc + v * SIMD));
            }
        }
    }
    let w = V * SIMD;
    for k in 0..kt {
        let bptr = bp.add(k * w);
        _mm_prefetch::<_MM_HINT_T0>(bptr.wrapping_add(PREFETCH_K * w) as *const i8);
        let mut b = [_mm256_setzero_pd(); V];
        for v in 0..V {
            b[v] = _mm256_loadu_pd(bptr.add(v * SIMD));
        }
        for r in 0..R {
            let av = _mm256_broadcast_sd(&*a.add(r * lda + k));
            for v in 0..V {
                acc[r][v] = _mm256_fmadd_pd(av, b[v], acc[r][v]);
            }
        }
    }
    for r in 0..R {
        for v in 0..V {
            _mm256_storeu_pd(c.add(r * ldc + v * SIMD), acc[r][v]);
        }
    }
}

macro_rules! dispatch {
    ($r:expr, $v:expr, $($arg:expr),*) => {
        match ($r, $v) {
            (4, 3) => micro::<4, 3>($($arg),*), (4, 2) => micro::<4, 2>($($arg),*), (4, 1) => micro::<4, 1>($($arg),*),
            (3, 3) => micro::<3, 3>($($arg),*), (3, 2) => micro::<3, 2>($($arg),*), (3, 1) => micro::<3, 1>($($arg),*),
            (2, 3) => micro::<2, 3>($($arg),*), (2, 2) => micro::<2, 2>($($arg),*), (2, 1) => micro::<2, 1>($($arg),*),
            (1, 3) => micro::<1, 3>($($arg),*), (1, 2) => micro::<1, 2>($($arg),*), (1, 1) => micro::<1, 1>($($arg),*),
            _ => unreachable!(),
        }
    };
}

/// C (m x n) = A (m x k) * B (k x n), all row-major. Requires n % 4 == 0.
fn gemm(a: &[f64], b: &[f64], c: &mut [f64], m: usize, n: usize, k: usize) {
    assert!(n % SIMD == 0 && a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    let (tile_n, tile_k) = tile_n_k(n, k);
    let mut packed = vec![0.0f64; tile_n * tile_k];
    let mut slices: Vec<(usize, usize)> = Vec::new();
    let mut k0 = 0;
    while k0 < k {
        let kt = tile_k.min(k - k0);
        let first = k0 == 0;
        let mut n0 = 0;
        while n0 < n {
            let nt = tile_n.min(n - n0);
            // split the N tile into slices of 12, then 8, then 4 columns (MAX's secondary tiles)
            slices.clear();
            let mut off = 0;
            while off < nt {
                let rem = nt - off;
                let w = if rem >= 12 { 12 } else if rem >= 8 { 8 } else { 4 };
                slices.push((off, w));
                off += w;
            }
            // pack B[k0..k0+kt, n0..n0+nt] as contiguous [kt][w] slices
            for &(off, w) in &slices {
                let dst = &mut packed[off * kt..off * kt + w * kt];
                for kk in 0..kt {
                    let src = &b[(k0 + kk) * n + n0 + off..(k0 + kk) * n + n0 + off + w];
                    dst[kk * w..kk * w + w].copy_from_slice(src);
                }
            }
            let mut i = 0;
            while i < m {
                let r = KROWS.min(m - i);
                for &(off, w) in &slices {
                    unsafe {
                        dispatch!(
                            r, w / SIMD,
                            a.as_ptr().add(i * k + k0), k,
                            packed.as_ptr().add(off * kt),
                            c.as_mut_ptr().add(i * n + n0 + off), n,
                            kt, first
                        );
                    }
                }
                i += r;
            }
            n0 += nt;
        }
        k0 += kt;
    }
}

fn init(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = vec![0.0; n * n];
    let mut b = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = ((i * 7 + j * 3) % 10) as f64 / 10.0;
            b[i * n + j] = ((i * 5 + j * 11) % 10) as f64 / 10.0;
        }
    }
    (a, b)
}

fn main() {
    let n: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let reps: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(5);
    let (a, b) = init(n);
    let mut c = vec![0.0; n * n];
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        gemm(black_box(&a), black_box(&b), black_box(&mut c), n, n, n);
        best = best.min(t.elapsed().as_secs_f64());
    }
    let sum: f64 = c.iter().sum();
    let gflops = 2.0 * (n as f64).powi(3) / best / 1e9;
    println!("rust_maxport n={n} best={best:.4}s {gflops:.2} GFLOP/s checksum={sum:.6}");
}
