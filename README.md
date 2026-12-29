# GPU and CPU matrix multiply benchmarks

`n x n` matrix product on a Quadro T1000 (Max-Q laptop GPU, 4 GB) and an Intel i7-10750H (6 cores, 12 threads), December 2026.

## GPU, f32, GFLOP/s

![Dense GPU f32 GFLOP/s against n](figures/gpu_f32_vs_n.png)

The graph is drawn from `results/gpu_f32.csv` (the table below without the MAX, tiled and naive rows) by
`python python/plot.py`.

| Kernel | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|
| cuBLAS (cudarc) | 2355 | 2615 | 1432 | 1199 |
| JAX | 1559 | 1943 | 2386 | 2016 |
| MAX from Mojo (calls cuBLAS), two runs at 1024/2048 | 1500-1907 | 1937-2513 | 1425 | 1212 |
| Register-blocked, cubecl | 1250 | 1435 | 1525 | 1538 |
| Register-blocked, CUDA C with unrolled loads | 1095 | 1497 | 1570 | 1598 |
| Register-blocked, Rust-CUDA | 798 | 1161 | 1214 | 1208 |
| Register-blocked, CUDA C original | 620 | 851 | 888 | 885 |
| Tiled, cubecl | 348 | 360 | 361 | 359 |
| Tiled, CUDA C | 276 | 364 | 365 | 365 |
| Tiled, Rust-CUDA | 272 | 362 | 363 | 364 |
| Naive, CUDA C | 220 | 288 | 286 | 275 |

Best of 5 after a warm-up. Checksums agree across implementations at each size.

The MAX and JAX rows time NVIDIA's libraries, not kernels written in Mojo or Python. On this card MAX's matmul takes its
vendor BLAS fallback (`cublasGemmEx`), and JAX compiles to `__cublas$lt$matmul` (checked at 4096 and 8192).

## Why the original CUDA C kernel was slower than cubecl

The two loops that load A and B into shared memory were not unrolled. With a constant stride and `#pragma unroll` the kernel
goes from 888 to 1570 GFLOP/s at n=4096. `__restrict__` alone changes nothing. Both versions have 512 FMAs and no spills.
Likely reason (not confirmed in the machine code): in a loop each global load finishes before the next starts.

## CPU, f32 and f64, seconds (NumPy, JAX, MAX)

| Library | f64 1024 | f64 4096 | f32 1024 | f32 4096 | f32 8192 |
|---|---|---|---|---|---|
| NumPy, 1 core | 0.045 | 3.0 | 0.022 | 1.38 | 10.6 |
| MAX, 1 core | 0.051 | 4.2 | 0.022 | - | 22.7 |
| JAX, 1 core | 0.073 | 4.8 | 0.026 | 1.95 | 14.3 |
| NumPy, all cores | 0.022-0.050 | 1.35-1.43 | 0.011-0.022 | 0.58-0.63 | 9.7 |
| MAX, all cores | 0.020 | 1.61 | 0.008 | 0.57 | 8.7 |
| JAX, all cores | 0.017-0.020 | 1.82-1.89 | 0.007-0.009 | 0.62-0.70 | 9.8 |

All-core timings vary a lot on this laptop, and n=8192 runs are best of 1-3.

Hand-written loops, f64, one core, seconds:

| Program | 1024 | 4096 |
|---|---|---|
| Rust port of MAX's CPU matmul | 0.050 | 4.4 |
| Rattle port of MAX's CPU matmul | 0.063 | 5.5 |
| Rattle `ikj` | 0.241 | 30.0 |
| Rust `ikj` | 0.230 | 31.2 |
| Mojo `ikj` + SIMD | 0.319 | 32.7 |
| Mojo `ikj` | 0.621 | 47.0 |

The Rattle port was timed later, next to the Rust port, which took 0.047 s and 4.5 s in the same runs. Rattle has no
`core::arch`, so the port uses `std::simd` and leaves out the prefetch hint; removing that hint from the Rust port cost it
up to about 10%. The rest of the gap has not been investigated. The port is built with proofs off (`proved = False`), since
its `unsafe` loads and stores have no written proofs.

## Layout and how to run

| Folder | Contents | Run |
|---|---|---|
| `gpu-cudarc` | CUDA C kernels (original) and cuBLAS | `cargo run --release -- 1024,2048 5` |
| `gpu-cudarc-variants` | original kernel with `__restrict__` / unrolled-load variants | same |
| `gpu-cubecl` | cubecl 0.10.0 kernels | same |
| `gpu-rust-cuda` | Rust-CUDA kernels (sizes fixed in `main.rs`) | inside `ghcr.io/rust-gpu/rust-cuda-ubuntu24-cuda12:main`: `cargo run --release` |
| `max` | Mojo MAX GPU and CPU programs, Rust and Rattle ports of the CPU kernel | `pixi run mojo build matmul_gpu.mojo` |
| `python` | NumPy and JAX | `python bench.py jax cuda f32 1024,2048 5` |
| `cpu-loops` | Rust, Mojo and Rattle loops (f64); `matmul.rt` needs a Rattle build | `./matmul 1024 5` |

The block and tiled kernels need `n` to be a multiple of 128 and 32. The CUDA crates need `libcuda` and `libnvrtc` on the
library path, e.g. `LIBRARY_PATH=/usr/local/cuda-12.6/lib64`.

To build the Rattle port, copy it to `src/main.rt` of a package in the Rattle repo with this `BUILD.bazel`, then run
`bazel build` on it:

```
load("@rattle//bazel:rules.bzl", "rattle_binary")
rattle_binary(name = "matmul", deps = ["//library/std"], o3 = True, proved = False)
```

`max/matmul_maxport.rs` and `max/matmul_maxport.rt` are modified Rust and Rattle ports of code from [modular/modular](https://github.com/modular/modular),
Copyright (c) 2026 Modular Inc., under Apache 2.0 with LLVM Exceptions (`max/LICENSE-APACHE-LLVM`).

## License

The code here is licensed under Apache 2.0 (`LICENSE`). The two `max/matmul_maxport` files keep Modular's terms, described above.
