use cudarc::cublas::{sys as cublas_sys, CudaBlas, Gemm, GemmConfig};
use cudarc::driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::time::Instant;

const SRC: &str = r#"
extern "C" __global__ void naive(int M, int N, int K, const float* A, const float* B, float* C) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float s = 0.f;
        for (int k = 0; k < K; ++k) s += A[row * K + k] * B[k * N + col];
        C[row * N + col] = s;
    }
}

#define T 32
extern "C" __global__ void tiled(int M, int N, int K, const float* A, const float* B, float* C) {
    __shared__ float As[T][T];
    __shared__ float Bs[T][T];
    int row = blockIdx.y * T + threadIdx.y;
    int col = blockIdx.x * T + threadIdx.x;
    float s = 0.f;
    for (int t = 0; t < K; t += T) {
        As[threadIdx.y][threadIdx.x] = A[row * K + t + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(t + threadIdx.y) * N + col];
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < T; ++k) s += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    C[row * N + col] = s;
}

#define BM 128
#define BN 128
#define BK 8
#define TM 8
#define TN 8
extern "C" __global__ void blocktiled(int M, int N, int K, const float* A, const float* B, float* C) {
    const unsigned cRow = blockIdx.y, cCol = blockIdx.x;
    const unsigned threadCol = threadIdx.x % (BN / TN);
    const unsigned threadRow = threadIdx.x / (BN / TN);
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];
    A += cRow * BM * K;
    B += cCol * BN;
    C += cRow * BM * N + cCol * BN;
    const unsigned innerRowA = threadIdx.x / BK, innerColA = threadIdx.x % BK;
    const unsigned strideA = blockDim.x / BK;
    const unsigned innerRowB = threadIdx.x / BN, innerColB = threadIdx.x % BN;
    const unsigned strideB = blockDim.x / BN;
    float res[TM * TN] = {0.f};
    float regM[TM], regN[TN];
    for (unsigned bk = 0; bk < (unsigned)K; bk += BK) {
        for (unsigned o = 0; o < BM; o += strideA)
            As[(innerRowA + o) * BK + innerColA] = A[(innerRowA + o) * K + innerColA];
        for (unsigned o = 0; o < BK; o += strideB)
            Bs[(innerRowB + o) * BN + innerColB] = B[(innerRowB + o) * N + innerColB];
        __syncthreads();
        A += BK;
        B += BK * N;
        #pragma unroll
        for (unsigned d = 0; d < BK; ++d) {
            #pragma unroll
            for (unsigned i = 0; i < TM; ++i) regM[i] = As[(threadRow * TM + i) * BK + d];
            #pragma unroll
            for (unsigned i = 0; i < TN; ++i) regN[i] = Bs[d * BN + threadCol * TN + i];
            #pragma unroll
            for (unsigned i = 0; i < TM; ++i)
                #pragma unroll
                for (unsigned j = 0; j < TN; ++j) res[i * TN + j] += regM[i] * regN[j];
        }
        __syncthreads();
    }
    for (unsigned i = 0; i < TM; ++i)
        for (unsigned j = 0; j < TN; ++j)
            C[(threadRow * TM + i) * N + threadCol * TN + j] = res[i * TN + j];
}
extern "C" __global__ void v_restrict(int M, int N, int K, const float* __restrict__ A, const float* __restrict__ B, float* C) {
    const unsigned cRow = blockIdx.y, cCol = blockIdx.x;
    const unsigned threadCol = threadIdx.x % (BN / TN);
    const unsigned threadRow = threadIdx.x / (BN / TN);
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];
    A += cRow * BM * K;
    B += cCol * BN;
    C += cRow * BM * N + cCol * BN;
    const unsigned innerRowA = threadIdx.x / BK, innerColA = threadIdx.x % BK;
    const unsigned strideA = blockDim.x / BK;
    const unsigned innerRowB = threadIdx.x / BN, innerColB = threadIdx.x % BN;
    const unsigned strideB = blockDim.x / BN;
    float res[TM * TN] = {0.f};
    float regM[TM], regN[TN];
    for (unsigned bk = 0; bk < (unsigned)K; bk += BK) {
        for (unsigned o = 0; o < BM; o += strideA)
            As[(innerRowA + o) * BK + innerColA] = A[(innerRowA + o) * K + innerColA];
        for (unsigned o = 0; o < BK; o += strideB)
            Bs[(innerRowB + o) * BN + innerColB] = B[(innerRowB + o) * N + innerColB];
        __syncthreads();
        A += BK;
        B += BK * N;
        #pragma unroll
        for (unsigned d = 0; d < BK; ++d) {
            #pragma unroll
            for (unsigned i = 0; i < TM; ++i) regM[i] = As[(threadRow * TM + i) * BK + d];
            #pragma unroll
            for (unsigned i = 0; i < TN; ++i) regN[i] = Bs[d * BN + threadCol * TN + i];
            #pragma unroll
            for (unsigned i = 0; i < TM; ++i)
                #pragma unroll
                for (unsigned j = 0; j < TN; ++j) res[i * TN + j] += regM[i] * regN[j];
        }
        __syncthreads();
    }
    for (unsigned i = 0; i < TM; ++i)
        for (unsigned j = 0; j < TN; ++j)
            C[(threadRow * TM + i) * N + threadCol * TN + j] = res[i * TN + j];
}
extern "C" __global__ void v_unroll(int M, int N, int K, const float* A, const float* B, float* C) {
    const unsigned cRow = blockIdx.y, cCol = blockIdx.x;
    const unsigned threadCol = threadIdx.x % (BN / TN);
    const unsigned threadRow = threadIdx.x / (BN / TN);
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];
    A += cRow * BM * K;
    B += cCol * BN;
    C += cRow * BM * N + cCol * BN;
    const unsigned innerRowA = threadIdx.x / BK, innerColA = threadIdx.x % BK;
    const unsigned strideA = 256 / BK;
    const unsigned innerRowB = threadIdx.x / BN, innerColB = threadIdx.x % BN;
    const unsigned strideB = 256 / BN;
    float res[TM * TN] = {0.f};
    float regM[TM], regN[TN];
    for (unsigned bk = 0; bk < (unsigned)K; bk += BK) {
        #pragma unroll
        for (unsigned o = 0; o < BM; o += strideA)
            As[(innerRowA + o) * BK + innerColA] = A[(innerRowA + o) * K + innerColA];
        #pragma unroll
        for (unsigned o = 0; o < BK; o += strideB)
            Bs[(innerRowB + o) * BN + innerColB] = B[(innerRowB + o) * N + innerColB];
        __syncthreads();
        A += BK;
        B += BK * N;
        #pragma unroll
        for (unsigned d = 0; d < BK; ++d) {
            #pragma unroll
            for (unsigned i = 0; i < TM; ++i) regM[i] = As[(threadRow * TM + i) * BK + d];
            #pragma unroll
            for (unsigned i = 0; i < TN; ++i) regN[i] = Bs[d * BN + threadCol * TN + i];
            #pragma unroll
            for (unsigned i = 0; i < TM; ++i)
                #pragma unroll
                for (unsigned j = 0; j < TN; ++j) res[i * TN + j] += regM[i] * regN[j];
        }
        __syncthreads();
    }
    for (unsigned i = 0; i < TM; ++i)
        for (unsigned j = 0; j < TN; ++j)
            C[(threadRow * TM + i) * N + threadCol * TN + j] = res[i * TN + j];
}
extern "C" __global__ void v_both(int M, int N, int K, const float* __restrict__ A, const float* __restrict__ B, float* C) {
    const unsigned cRow = blockIdx.y, cCol = blockIdx.x;
    const unsigned threadCol = threadIdx.x % (BN / TN);
    const unsigned threadRow = threadIdx.x / (BN / TN);
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];
    A += cRow * BM * K;
    B += cCol * BN;
    C += cRow * BM * N + cCol * BN;
    const unsigned innerRowA = threadIdx.x / BK, innerColA = threadIdx.x % BK;
    const unsigned strideA = 256 / BK;
    const unsigned innerRowB = threadIdx.x / BN, innerColB = threadIdx.x % BN;
    const unsigned strideB = 256 / BN;
    float res[TM * TN] = {0.f};
    float regM[TM], regN[TN];
    for (unsigned bk = 0; bk < (unsigned)K; bk += BK) {
        #pragma unroll
        for (unsigned o = 0; o < BM; o += strideA)
            As[(innerRowA + o) * BK + innerColA] = A[(innerRowA + o) * K + innerColA];
        #pragma unroll
        for (unsigned o = 0; o < BK; o += strideB)
            Bs[(innerRowB + o) * BN + innerColB] = B[(innerRowB + o) * N + innerColB];
        __syncthreads();
        A += BK;
        B += BK * N;
        #pragma unroll
        for (unsigned d = 0; d < BK; ++d) {
            #pragma unroll
            for (unsigned i = 0; i < TM; ++i) regM[i] = As[(threadRow * TM + i) * BK + d];
            #pragma unroll
            for (unsigned i = 0; i < TN; ++i) regN[i] = Bs[d * BN + threadCol * TN + i];
            #pragma unroll
            for (unsigned i = 0; i < TM; ++i)
                #pragma unroll
                for (unsigned j = 0; j < TN; ++j) res[i * TN + j] += regM[i] * regN[j];
        }
        __syncthreads();
    }
    for (unsigned i = 0; i < TM; ++i)
        for (unsigned j = 0; j < TN; ++j)
            C[(threadRow * TM + i) * N + threadCol * TN + j] = res[i * TN + j];
}
"#;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sizes: Vec<usize> = std::env::args().nth(1).map(|s| s.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![1024, 2048]);
    let reps: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(5);

    let ctx = CudaContext::new(0)?;
    println!("device: {}", ctx.name()?);
    let stream = ctx.default_stream();
    let ptx = compile_ptx_with_opts(SRC, CompileOptions { arch: Some("sm_75"), ..Default::default() })?;
    let module = ctx.load_module(ptx)?;
    let f_naive = module.load_function("naive")?;
    let f_tiled = module.load_function("tiled")?;
    let f_block = module.load_function("blocktiled")?;
    let extra: Vec<(&str, cudarc::driver::CudaFunction)> = ["blocktiled", "v_restrict", "v_unroll", "v_both"].iter().map(|n| (*n, module.load_function(n).unwrap())).collect();
    let blas = CudaBlas::new(stream.clone())?;

    for &n in &sizes {
        let mut a = vec![0f32; n * n];
        let mut b = vec![0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = ((i * 7 + j * 3) % 10) as f32 / 10.0;
                b[i * n + j] = ((i * 5 + j * 11) % 10) as f32 / 10.0;
            }
        }
        let a_dev = stream.clone_htod(&a)?;
        let b_dev = stream.clone_htod(&b)?;
        let mut c_dev: CudaSlice<f32> = stream.alloc_zeros(n * n)?;
        let ni = n as i32;
        let flops = 2.0 * (n as f64).powi(3);

        let report = |name: &str, best: f64, c: &CudaSlice<f32>| -> Result<(), Box<dyn std::error::Error>> {
            let mut host = vec![0f32; n * n];
            stream.memcpy_dtoh(c, &mut host)?;
            let sum: f64 = host.iter().map(|&x| x as f64).sum();
            println!("rust_cuda {name:<10} n={n} best={best:.6}s {:.1} GFLOP/s checksum={sum:.2}", flops / best / 1e9);
            Ok(())
        };

        let variants: Vec<(&str, &cudarc::driver::CudaFunction, (u32, u32, u32), (u32, u32, u32))> = extra.iter().map(|(n2, f)| (*n2, f, (n as u32 / 128, n as u32 / 128, 1), (256, 1, 1))).collect();
        for (name, f, grid, block) in variants {
            let cfg = LaunchConfig { grid_dim: grid, block_dim: block, shared_mem_bytes: 0 };
            let mut run = |c: &mut CudaSlice<f32>| -> Result<(), Box<dyn std::error::Error>> {
                let mut bld = stream.launch_builder(f);
                bld.arg(&ni).arg(&ni).arg(&ni).arg(&a_dev).arg(&b_dev).arg(c);
                unsafe { bld.launch(cfg) }?;
                Ok(())
            };
            run(&mut c_dev)?; // warm-up
            stream.synchronize()?;
            let mut best = f64::MAX;
            for _ in 0..reps {
                let t = Instant::now();
                run(&mut c_dev)?;
                stream.synchronize()?;
                best = best.min(t.elapsed().as_secs_f64());
            }
            report(name, best, &c_dev)?;
        }


    }
    Ok(())
}
