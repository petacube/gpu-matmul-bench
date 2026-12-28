use cust::prelude::*;
use std::time::Instant;

static PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/kernels.ptx"));

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _ctx = cust::quick_init()?;
    let module = Module::from_ptx(PTX, &[])?;
    let stream = Stream::new(StreamFlags::NON_BLOCKING, None)?;
    if let Ok(p) = std::env::var("DUMP_PTX") {
        std::fs::write(p, PTX)?;
    }
    for n in [1024usize, 2048, 4096, 8192] {
        let mut a = vec![0f32; n * n];
        let mut b = vec![0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = ((i * 7 + j * 3) % 10) as f32 / 10.0;
                b[i * n + j] = ((i * 5 + j * 11) % 10) as f32 / 10.0;
            }
        }
        let a_d = a.as_slice().as_dbuf()?;
        let b_d = b.as_slice().as_dbuf()?;
        let c_d = vec![0f32; n * n].as_slice().as_dbuf()?;
        for (name, tile, block) in [("tiled", 32u32, (32u32, 32u32, 1u32)), ("blocktiled", 128, (256, 1, 1)), ("blockunroll", 128, (256, 1, 1))] {
            let f = module.get_function(name)?;
            let grid = (n as u32 / tile, n as u32 / tile, 1);
            let mut best = f64::MAX;
            for rep in 0..6 {
                let t = Instant::now();
                unsafe {
                    launch!(f<<<grid, block, 0, stream>>>(a_d.as_device_ptr(), b_d.as_device_ptr(), c_d.as_device_ptr(), n as u32))?;
                }
                stream.synchronize()?;
                if rep > 0 {
                    best = best.min(t.elapsed().as_secs_f64());
                }
            }
            let mut c = vec![0f32; n * n];
            c_d.copy_to(&mut c)?;
            let sum: f64 = c.iter().map(|&x| x as f64).sum();
            println!("rust-cuda {name} n={n} best={best:.6}s {:.1} GFLOP/s checksum={sum:.2}", 2.0 * (n as f64).powi(3) / best / 1e9);
        }
    }
    Ok(())
}
