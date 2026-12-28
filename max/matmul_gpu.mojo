from std.time import perf_counter_ns
from std.sys import argv
from max.gpu.host import DeviceContext
from layout import TileTensor, row_major
from linalg.matmul.gpu import _matmul_gpu


def _ri(v: Int) -> Int64:
    return Int64(v)


def run(ctx: DeviceContext, n: Int, reps: Int) raises:
    comptime dt = DType.float32
    var a_dev = ctx.enqueue_create_buffer[dt](n * n)
    var b_dev = ctx.enqueue_create_buffer[dt](n * n)
    var c_dev = ctx.enqueue_create_buffer[dt](n * n)
    var a_host = ctx.enqueue_create_host_buffer[dt](n * n)
    var b_host = ctx.enqueue_create_host_buffer[dt](n * n)
    var c_host = ctx.enqueue_create_host_buffer[dt](n * n)
    ctx.synchronize()
    var ap = a_host.unsafe_ptr()
    var bp = b_host.unsafe_ptr()
    var cp = c_host.unsafe_ptr()
    for i in range(n):
        for j in range(n):
            ap[i * n + j] = Scalar[dt](Float64((i * 7 + j * 3) % 10) / 10.0)
            bp[i * n + j] = Scalar[dt](Float64((i * 5 + j * 11) % 10) / 10.0)
    ctx.enqueue_copy(a_dev, a_host)
    ctx.enqueue_copy(b_dev, b_host)
    ctx.synchronize()
    var a = TileTensor(a_dev, row_major(_ri(n), _ri(n)))
    var b = TileTensor(b_dev, row_major(_ri(n), _ri(n)))
    var c = TileTensor(c_dev, row_major(_ri(n), _ri(n)))

    # warm-up (compilation + first launch), then timed reps
    _matmul_gpu[use_tensor_core=False](c, a, b, ctx)
    ctx.synchronize()
    var best: Float64 = 1e30
    for _ in range(reps):
        var t0 = perf_counter_ns()
        _matmul_gpu[use_tensor_core=False](c, a, b, ctx)
        ctx.synchronize()
        var dt_s = Float64(perf_counter_ns() - t0) / 1e9
        if dt_s < best:
            best = dt_s
    ctx.enqueue_copy(c_host, c_dev)
    ctx.synchronize()
    var s: Float64 = 0.0
    for x in range(n * n):
        s += Float64(cp[x])
    var gf = 2.0 * Float64(n) ** 3 / best / 1e9
    print("max_matmul gpu f32", "n=" + String(n), "best=" + String(best) + "s", String(gf) + " GFLOP/s", "checksum=" + String(s))


def main() raises:
    var reps = 5
    var args = argv()
    if len(args) > 1:
        reps = Int(args[1])
    with DeviceContext() as ctx:
        print("device:", ctx.name())
        run(ctx, 1024, reps)
        run(ctx, 2048, reps)
        run(ctx, 4096, reps)
        run(ctx, 8192, reps)
