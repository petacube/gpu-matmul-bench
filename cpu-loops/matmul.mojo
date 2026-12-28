from std.time import perf_counter_ns
from std.sys import argv
from std.memory import alloc, UnsafePointer
from std.sys.info import simd_width_of

comptime W = simd_width_of[DType.float64]()
comptime Ptr = UnsafePointer[Float64, MutUntrackedOrigin]


def init(a: Ptr, b: Ptr, n: Int):
    for i in range(n):
        for j in range(n):
            a[i * n + j] = Float64((i * 7 + j * 3) % 10) / 10.0
            b[i * n + j] = Float64((i * 5 + j * 11) % 10) / 10.0


@no_inline
def ijk(a: Ptr, b: Ptr, c: Ptr, n: Int):
    for i in range(n):
        for j in range(n):
            var s: Float64 = 0.0
            for k in range(n):
                s += a[i * n + k] * b[k * n + j]
            c[i * n + j] = s


@no_inline
def ikj(a: Ptr, b: Ptr, c: Ptr, n: Int):
    for x in range(n * n):
        c[x] = 0.0
    for i in range(n):
        for k in range(n):
            var aik = a[i * n + k]
            for j in range(n):
                c[i * n + j] += aik * b[k * n + j]


@no_inline
def ikj_simd(a: Ptr, b: Ptr, c: Ptr, n: Int):
    for x in range(n * n):
        c[x] = 0.0
    for i in range(n):
        for k in range(n):
            var aik = a[i * n + k]
            var j = 0
            while j + W <= n:
                var cv = (c + i * n + j).unsafe_load[width=W]()
                var bv = (b + k * n + j).unsafe_load[width=W]()
                (c + i * n + j).unsafe_store(cv + aik * bv)
                j += W
            while j < n:
                c[i * n + j] += aik * b[k * n + j]
                j += 1


def checksum(c: Ptr, n: Int) -> Float64:
    var s: Float64 = 0.0
    for x in range(n * n):
        s += c[x]
    return s


def bench(name: String, variant: Int, a: Ptr, b: Ptr, n: Int, reps: Int):
    var c = alloc[Float64](n * n)
    var best: Float64 = 1e30
    for _ in range(reps):
        var t0 = perf_counter_ns()
        if variant == 0:
            ijk(a, b, c, n)
        elif variant == 1:
            ikj(a, b, c, n)
        else:
            ikj_simd(a, b, c, n)
        var dt = Float64(perf_counter_ns() - t0) / 1e9
        if dt < best:
            best = dt
    var gf = 2.0 * Float64(n) ** 3 / best / 1e9
    print("mojo", name, "n=" + String(n), "best=" + String(best) + "s", String(gf) + " GFLOP/s", "checksum=" + String(checksum(c, n)))
    c.free()


def main() raises:
    var n = 1024
    var reps = 5
    var args = argv()
    if len(args) > 1:
        n = Int(args[1])
    if len(args) > 2:
        reps = Int(args[2])
    var a = alloc[Float64](n * n)
    var b = alloc[Float64](n * n)
    init(a, b, n)
    if len(args) <= 3:
        bench("ijk", 0, a, b, n, reps)
    bench("ikj", 1, a, b, n, reps)
    bench("ikj_simd", 2, a, b, n, reps)
    a.free()
    b.free()
