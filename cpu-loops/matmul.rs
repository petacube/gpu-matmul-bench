use std::time::Instant;
use std::hint::black_box;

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

#[inline(never)]
fn ijk(a: &[f64], b: &[f64], c: &mut [f64], n: usize) {
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                s += a[i * n + k] * b[k * n + j];
            }
            c[i * n + j] = s;
        }
    }
}

#[inline(never)]
fn ikj(a: &[f64], b: &[f64], c: &mut [f64], n: usize) {
    c.fill(0.0);
    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];
            let brow = &b[k * n..k * n + n];
            let crow = &mut c[i * n..i * n + n];
            for j in 0..n {
                crow[j] += aik * brow[j];
            }
        }
    }
}

fn bench(name: &str, f: fn(&[f64], &[f64], &mut [f64], usize), a: &[f64], b: &[f64], n: usize, reps: usize) {
    let mut c = vec![0.0; n * n];
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        f(black_box(a), black_box(b), black_box(&mut c), n);
        best = best.min(t.elapsed().as_secs_f64());
    }
    let sum: f64 = c.iter().sum();
    let gflops = 2.0 * (n as f64).powi(3) / best / 1e9;
    println!("rust {name:<5} n={n} best={:.4}s {:.2} GFLOP/s checksum={sum:.6}", best, gflops);
}

fn main() {
    let n: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let reps: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(5);
    let (a, b) = init(n);
    if std::env::args().nth(3).is_none() {
        bench("ijk", ijk, &a, &b, n, reps);
    }
    bench("ikj", ikj, &a, &b, n, reps);
}
