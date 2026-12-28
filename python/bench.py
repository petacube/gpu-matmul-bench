import sys, time, numpy as np
lib, dev, dtype = sys.argv[1:4]; sizes=[int(x) for x in sys.argv[4].split(',')]; reps=int(sys.argv[5])
if lib=="jax":
    import jax
    jax.config.update("jax_platforms", dev); jax.config.update("jax_enable_x64", dtype=="f64")
    import jax.numpy as jnp
    mul=jax.jit(jnp.matmul)
dt=np.float32 if dtype=="f32" else np.float64
for n in sizes:
    i,j=np.indices((n,n))
    a=(((i*7+j*3)%10)/10.0).astype(dt); b=(((i*5+j*11)%10)/10.0).astype(dt)
    if lib=="jax":
        x,y=jax.device_put(a),jax.device_put(b); run=lambda: mul(x,y).block_until_ready()
    else:
        run=lambda: a@b
    c=run(); best=1e30
    for _ in range(reps):
        t=time.perf_counter(); c=run(); best=min(best,time.perf_counter()-t)
    c=np.asarray(c); assert c.dtype==dt
    print(f"{lib} {dev} {dtype} n={n} best={best:.6f}s {2*n**3/best/1e9:.1f} GFLOP/s checksum={c.sum(dtype=np.float64):.2f}",flush=True)
