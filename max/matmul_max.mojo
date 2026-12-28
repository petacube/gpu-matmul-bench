from std.time import perf_counter_ns
from std.sys import argv
from std.memory import alloc
from std.benchmark import keep
from layout import TileTensor, row_major
from linalg.matmul import matmul


def _ri(v: Int) -> Int64:
    return Int64(v)


def run[dt: DType](n: Int, reps: Int, label: String) raises:
    var a_ptr = alloc[Scalar[dt]](n * n)
    var b_ptr = alloc[Scalar[dt]](n * n)
    var c_ptr = alloc[Scalar[dt]](n * n)
    var a = TileTensor(a_ptr, row_major(_ri(n), _ri(n)))
    var b = TileTensor(b_ptr, row_major(_ri(n), _ri(n)))
    var c = TileTensor(c_ptr, row_major(_ri(n), _ri(n)))
    var ap = a_ptr
    var bp = b_ptr
    for i in range(n):
        for j in range(n):
            ap[i * n + j] = Scalar[dt](Float64((i * 7 + j * 3) % 10) / 10.0)
            bp[i * n + j] = Scalar[dt](Float64((i * 5 + j * 11) % 10) / 10.0)
    var best: Float64 = 1e30
    for _ in range(reps):
        _ = c.fill(Scalar[dt](0))
        var t0 = perf_counter_ns()
        matmul[transpose_b=False, b_packed=False, saturated_vnni=False](c, a, b)
        keep(c.unsafe_ptr())
        var dt_s = Float64(perf_counter_ns() - t0) / 1e9
        if dt_s < best:
            best = dt_s
    var cp = c_ptr
    var s: Float64 = 0.0
    for x in range(n * n):
        s += Float64(cp[x])
    var gf = 2.0 * Float64(n) ** 3 / best / 1e9
    print("max_matmul", label, "n=" + String(n), "best=" + String(best) + "s", String(gf) + " GFLOP/s", "checksum=" + String(s))
    a_ptr.free()
    b_ptr.free()
    c_ptr.free()


def main() raises:
    var n = 1024
    var reps = 5
    var args = argv()
    if len(args) > 1:
        n = Int(args[1])
    if len(args) > 2:
        reps = Int(args[2])
    run[DType.float64](n, reps, "f64")
    if len(args) <= 3:
        run[DType.float32](n, reps, "f32")
