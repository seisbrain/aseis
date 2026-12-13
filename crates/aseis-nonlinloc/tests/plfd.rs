//! The Podvin-Lecomte finite-difference scheme against the original
//! `Time_3d` compiled in double precision, from a single node at time 0
//! (the original's multiple-source mode), which compares the stencils,
//! scans and reverse passes without the initialization around a point
//! source (compared through Grid2Time in `accuracy.rs`).
//!
//! The test compiles `tests/data/time3d_scheme_harness.c` with
//! `../../vendor/nonlinloc/src/Time_3d_NLL.c` using `cc` (or `$CC`), or
//! runs a prebuilt harness named by `NLL_TIME3D_SCHEME`.

mod common;

use aseis_nonlinloc::plfd::podvin_lecomte_from_node;
use ndarray::Array3;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Relative differences |ours - original| / max(original, 1) over the 60
/// models below. 58 agree to 4e-7 (float32 rounding of our stored times).
/// Two layered ones (an interface with head waves) differ by up to 2.0e-4
/// either way: we accept a stencil whose validity is a tie in exact
/// arithmetic (`TIE` in `plfd::face`; PORTING.md), where the original's
/// rounding may reject it, and the flags that follow differ. Bounds: the
/// measured values plus 25%.
const AGREE: f64 = 5e-7;
const TIE_DIFF: f64 = 2.5e-4;
/// Models allowed to differ by more than [`AGREE`] (measured 2).
const TIE_MODELS: usize = 2;

fn tempdir() -> PathBuf {
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let k = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("aseis-nll-t3d-{}-{k}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The harness: `$NLL_TIME3D_SCHEME`, or compiled here.
fn harness() -> Option<PathBuf> {
    if let Some(exe) = std::env::var_os("NLL_TIME3D_SCHEME") {
        return Some(exe.into());
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src = root.join("../../vendor/nonlinloc/src/Time_3d_NLL.c");
    if !src.exists() {
        return common::skip("vendor/nonlinloc source missing");
    }
    let exe = tempdir().join("time3d_scheme");
    let out = Command::new(std::env::var("CC").unwrap_or_else(|_| "cc".into()))
        .args([
            "-O2",
            "-DGRID_FLOAT_TYPE_DOUBLE",
            "-DNO_IEEE_PROTOCOL",
            "-w",
        ])
        .arg(root.join("tests/data/time3d_scheme_harness.c"))
        .arg(&src)
        .args(["-lm", "-o"])
        .arg(&exe)
        .output();
    match out {
        Ok(o) if o.status.success() => Some(exe),
        Ok(o) => common::skip(&format!(
            "cc failed: {}",
            String::from_utf8_lossy(&o.stderr)
        )),
        Err(e) => common::skip(&format!("no C compiler: {e}")),
    }
}

fn write_f64(path: &Path, a: &Array3<f64>) {
    let bytes: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes).unwrap();
}

/// Times of the original from time 0 at `node`.
fn original_from_node(exe: &Path, m: &Array3<f64>, node: [usize; 3]) -> Array3<f64> {
    let d = tempdir();
    let (nx, ny, nz) = m.dim();
    let mut t0 = Array3::from_elem((nx, ny, nz), f64::INFINITY);
    t0[node] = 0.0;
    write_f64(&d.join("hs.bin"), m);
    write_f64(&d.join("t0.bin"), &t0);
    let out = Command::new(exe)
        .args([nx.to_string(), ny.to_string(), nz.to_string()])
        .arg(d.join("hs.bin"))
        .arg(d.join("t.bin"))
        .arg(d.join("t0.bin"))
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let b = std::fs::read(d.join("t.bin")).unwrap();
    std::fs::remove_dir_all(&d).unwrap();
    let v: Vec<f64> = b
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    Array3::from_shape_vec((nx, ny, nz), v).unwrap()
}

/// Deterministic pseudo-random numbers in [0, 1).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Cell slowness of model `kind`: homogeneous, two layers, a gradient,
/// cell-by-cell variations, a low-velocity layer.
fn model(kind: usize, n: [usize; 3]) -> Array3<f64> {
    Array3::from_shape_fn((n[0], n[1], n[2]), |(i, j, k)| match kind {
        0 => 0.1,
        1 => {
            if k > n[2] / 3 {
                0.05
            } else {
                0.1
            }
        }
        2 => 0.1 / (1.0 + 0.05 * k as f64),
        3 => 0.05 + 0.1 * ((i * 7 + j * 13 + k * 3) % 5) as f64 / 5.0,
        _ => {
            if k > n[2] / 4 && k < n[2] / 2 {
                0.12
            } else {
                0.07
            }
        }
    })
}

#[test]
fn scheme_matches_original() {
    let Some(exe) = harness() else { return };
    let mut r = Lcg(777);
    let mut worst: f64 = 0.0;
    let mut ties = 0;
    for case in 0..60 {
        // from 2 nodes per axis (a 2D slab when the first is 2) to 31
        let n: [usize; 3] = std::array::from_fn(|_| 2 + (r.next() * 30.0) as usize);
        let kind = case % 5;
        let m = model(kind, n);
        let node: [usize; 3] =
            std::array::from_fn(|a| ((n[a] - 1) as f64 * r.next()).round() as usize);
        let ours = podvin_lecomte_from_node(m.view(), node).unwrap();
        let c = original_from_node(&exe, &m, node);
        let (d, at) = ours
            .indexed_iter()
            .zip(c.iter())
            .map(|((idx, a), b)| ((f64::from(*a) - b).abs() / b.max(1.0), idx))
            .fold((0.0, (0, 0, 0)), |x, y| if y.0 > x.0 { y } else { x });
        eprintln!("case {case}: n {n:?} node {node:?} kind {kind}: {d:.2e} at {at:?}");
        assert!(d <= TIE_DIFF, "case {case}: {d:e} at {at:?}");
        ties += usize::from(d > AGREE);
        worst = worst.max(d);
    }
    eprintln!("worst relative difference {worst:e}, {ties} models beyond {AGREE:e}");
    assert!(ties <= TIE_MODELS, "{ties} models beyond {AGREE:e}");
}

/// Raising the slowness of some cells can lower a time, in the original
/// as here: the scheme's stencils take the smaller slowness of the cells
/// along a face or edge and are valid only within angular windows, so a
/// local change can open a faster stencil. Every second cell of a smooth
/// model 1.8% slower lowers the time at node (4, 3, 6) from node
/// (1, 10, 1) by 0.3%.
#[test]
fn local_slowness_increase_can_lower_times() {
    let Some(exe) = harness() else { return };
    let mut r = aseis_core::rng::Rng::for_stream(0, 0);
    let (a, b, c) = (r.uniform(), r.uniform(), r.uniform());
    let m = Array3::from_shape_fn((10, 11, 9), |(i, j, k)| {
        let x = 0.5 + 0.5 * (a * i as f64 + b * j as f64 * 0.7 + c * k as f64 * 1.3).sin();
        0.05 + 0.15 * x
    });
    let mut slower = m.clone();
    for (i, v) in slower.iter_mut().enumerate() {
        if i % 2 == 0 {
            *v *= 1.018_261_497_495_522;
        }
    }
    let (node, at) = ([1, 10, 1], [4, 3, 6]);
    let ours = |m: &Array3<f64>| f64::from(podvin_lecomte_from_node(m.view(), node).unwrap()[at]);
    let orig = |m: &Array3<f64>| original_from_node(&exe, m, node)[at];
    for (who, before, after) in [
        ("ours", ours(&m), ours(&slower)),
        ("original", orig(&m), orig(&slower)),
    ] {
        eprintln!("{who}: {before} -> {after}");
        assert!(after < before * (1.0 - 2e-3), "{who}: {before} -> {after}");
    }
}
