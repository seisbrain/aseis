//! Accuracy of the fast-marching travel times against analytic solutions,
//! next to the original Grid2Time on the same cell models.
//!
//! Each case builds a cell-slowness model (velocities at cell centres,
//! rounded to float32 as in NonLinLoc's model files), computes the time
//! grid with [`grid2time`] and, if `ASEIS_BIN_DIR` holds the original
//! binaries, with the original `Grid2Time` on the same model file. Both
//! are compared with the exact first arrival at the nodes where one is
//! known, as signed errors (computed minus exact). The cell model itself
//! differs from the continuous one by O(h) where velocities vary, which
//! both programs share.
//!
//! Run with `--nocapture` to print the table. The fast-marching bounds are
//! asserted always; the comparison with the original is printed and, for
//! cases where fast marching must not be worse, asserted.

mod common;

use aseis_nonlinloc::angles::{AngleValues, TakeOff};
use aseis_nonlinloc::io::{FloatType, GridData, GridHeader, read_grid, write_grid};
use aseis_nonlinloc::{
    GridGeometry, GridValues, Station, TimeGridMode, TimeGridOptions, grid2time,
};
use common::*;
use ndarray::Array3;

/// Velocity (km/s) at a point (x, y, z) in km.
type Velocity = Box<dyn Fn([f64; 3]) -> f64>;
/// Exact first-arrival time (s) at a point, if known there.
type Exact = Box<dyn Fn([f64; 3]) -> Option<f64>>;

struct Case {
    name: String,
    mode: TimeGridMode,
    /// Nodes per axis (x is 2 in 2D) and spacing (km); origin 0.
    shape: [usize; 3],
    h: f64,
    /// Source (km); in 2D at x = y = 0.
    src: [f64; 3],
    vel: Velocity,
    exact: Exact,
    /// Fast marching: largest allowed |error| (s).
    fmm_max: f64,
    /// How much larger (s) fast marching's largest |error| may be than the
    /// original's, beyond 1e-4 s for float32 storage: 0 except for the
    /// measured cases where its early bias at front crossings exceeds the
    /// original's late bias.
    allow_worse: f64,
}

/// Signed error extremes and the largest absolute error.
#[derive(Clone, Copy, Debug)]
struct Err {
    lo: f64,
    hi: f64,
}

impl Err {
    fn abs(self) -> f64 {
        self.hi.max(-self.lo)
    }
}

fn node(c: &Case, i: [usize; 3]) -> [f64; 3] {
    std::array::from_fn(|a| i[a] as f64 * c.h)
}

fn errors(c: &Case, times: &Array3<f64>) -> (Err, usize) {
    let mut e = Err { lo: 0.0, hi: 0.0 };
    let mut n = 0;
    for ((i, j, k), &t) in times.indexed_iter() {
        let p = node(c, [i, j, k]);
        let p = if c.mode == TimeGridMode::Grid2D {
            [0.0, p[1], p[2]]
        } else {
            p
        };
        if let Some(x) = (c.exact)(p) {
            assert!(t.is_finite(), "{}: time {t} at {:?}", c.name, (i, j, k));
            e.lo = e.lo.min(t - x);
            e.hi = e.hi.max(t - x);
            n += 1;
        }
    }
    assert!(n > 0, "{}: no exact nodes", c.name);
    (e, n)
}

fn model(c: &Case) -> Array3<f64> {
    let s = c.shape;
    Array3::from_shape_fn((s[0], s[1], s[2]), |(i, j, k)| {
        let centre = [
            (i as f64 + 0.5) * c.h,
            (j as f64 + 0.5) * c.h,
            (k as f64 + 0.5) * c.h,
        ];
        // SLOW_LEN, rounded as in a float32 model file
        f64::from((c.h / (c.vel)(centre)) as f32)
    })
}

fn station(c: &Case) -> Station {
    Station {
        label: "S".into(),
        x: c.src[0],
        y: c.src[1],
        z: c.src[2],
    }
}

/// Times and angles of the rewrite.
fn ours(c: &Case, m: &Array3<f64>, g: &GridGeometry) -> (Array3<f64>, Array3<f32>) {
    let opts = TimeGridOptions {
        mode: c.mode,
        angles: true,
        ..Default::default()
    };
    let tg = grid2time(m.view(), g, "P", &[station(c)], &opts)
        .unwrap()
        .pop()
        .unwrap()
        .unwrap();
    let packed = tg.angles.unwrap().packed;
    (tg.times.mapv(f64::from), packed)
}

/// Times and angles of the original Grid2Time, if available.
fn original(c: &Case, m: &Array3<f64>, g: &GridGeometry) -> Option<(Array3<f64>, Array3<f32>)> {
    let bin = bin_dir()?;
    let dir = workdir(&format!("acc-{}", c.name));
    let header = GridHeader {
        geometry: *g,
        grid_type: "SLOW_LEN".into(),
        float_type: FloatType::Float,
        source: None,
        transform: None,
    };
    write_grid(
        &dir.join("model/m.P.mod"),
        &header,
        &GridValues::F64(m.view()),
    )
    .unwrap();
    let mode = match c.mode {
        TimeGridMode::Grid2D => "GRID2D",
        TimeGridMode::Grid3D => "GRID3D",
    };
    let ctl = format!(
        "CONTROL 0 54321\nTRANS NONE\nGTFILES ./model/m ./time/m P\nGTMODE {mode} ANGLES_YES\n\
         GTSRCE S XYZ {:.6} {:.6} {:.6} 0.0\nGT_PLFD 1.0e-3 0\n",
        c.src[0], c.src[1], c.src[2]
    );
    std::fs::write(dir.join("g2t.in"), ctl).unwrap();
    run(&bin, "Grid2Time", &dir, "g2t.in");
    let (_, t) = read_grid(&dir.join("time/m.P.S.time")).unwrap();
    let (_, a) = read_grid(&dir.join("time/m.P.S.angle")).unwrap();
    let GridData::F32(a) = a else {
        panic!("FLOAT angles")
    };
    std::fs::remove_dir_all(&dir).unwrap();
    Some((t.view().to_f64(), a))
}

/// Direction (unit vector) of a take-off angle: azimuth clockwise from +y,
/// dip from the downward vertical.
fn direction(a: TakeOff) -> [f64; 3] {
    let (az, dip) = (a.azimuth.to_radians(), a.dip.to_radians());
    [dip.sin() * az.sin(), dip.sin() * az.cos(), dip.cos()]
}

/// Ray-direction errors (deg) of a 3D angle grid against the exact
/// direction (minus the gradient of the exact time, by central
/// differences) at interior nodes at least 3 cells from the source:
/// (median, 99th percentile, max).
fn angle_errors(c: &Case, packed: &Array3<f32>) -> (f64, f64, f64) {
    let a = AngleValues::Packed(packed.view());
    let s = c.shape;
    let mut errs = Vec::new();
    for i in 1..s[0] - 1 {
        for j in 1..s[1] - 1 {
            for k in 1..s[2] - 1 {
                let p = node(c, [i, j, k]);
                let r = (0..3)
                    .map(|a| (p[a] - c.src[a]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if r < 3.0 * c.h {
                    continue;
                }
                let eps = 1e-4;
                let grad: Option<Vec<f64>> = (0..3)
                    .map(|ax| {
                        let (mut lo, mut hi) = (p, p);
                        lo[ax] -= eps;
                        hi[ax] += eps;
                        Some(((c.exact)(hi)? - (c.exact)(lo)?) / (2.0 * eps))
                    })
                    .collect();
                let Some(grad) = grad else { continue };
                let norm = grad.iter().map(|v| v * v).sum::<f64>().sqrt();
                let want: Vec<f64> = grad.iter().map(|v| -v / norm).collect();
                let got = direction(a.get([i, j, k]));
                let dot: f64 = (0..3).map(|ax| want[ax] * got[ax]).sum();
                errs.push(dot.clamp(-1.0, 1.0).acos().to_degrees());
            }
        }
    }
    assert!(!errs.is_empty());
    errs.sort_by(f64::total_cmp);
    let q = |f: f64| errs[((errs.len() - 1) as f64 * f) as usize];
    (q(0.5), q(0.99), q(1.0))
}

/// Run a case: assert the fast-marching bound and, with the original,
/// print the comparison and assert `not_worse`.
fn check(c: &Case) {
    let g = GridGeometry::new(c.shape, [0.0; 3], [c.h; 3]).unwrap();
    let m = model(c);
    let (t, _) = ours(c, &m, &g);
    let (e, n) = errors(c, &t);
    let row = match original(c, &m, &g) {
        Some((tc, _)) => {
            let (ec, _) = errors(c, &tc);
            let verdict = if e.abs() <= ec.abs() + 1e-4 {
                "not worse".to_string()
            } else {
                format!("WORSE by {:.4} s", e.abs() - ec.abs())
            };
            assert!(
                e.abs() <= ec.abs() + 1e-4 + c.allow_worse,
                "{}: fmm {e:?} vs original {ec:?}",
                c.name
            );
            format!(
                "| {} | {:+.4} / {:+.4} | {:+.4} / {:+.4} | {verdict} |",
                c.name, ec.lo, ec.hi, e.lo, e.hi
            )
        }
        None => format!("| {} | - | {:+.4} / {:+.4} | - |", c.name, e.lo, e.hi),
    };
    eprintln!("{row}  ({n} nodes)");
    assert!(
        e.abs() <= c.fmm_max,
        "{}: fmm error {e:?} > {}",
        c.name,
        c.fmm_max
    );
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt()
}

fn homogeneous(name: &str, mode: TimeGridMode, shape: [usize; 3], h: f64, src: [f64; 3]) -> Case {
    let v = 5.0;
    Case {
        name: name.into(),
        mode,
        shape,
        h,
        src,
        vel: Box::new(move |_| v),
        exact: Box::new(move |p| Some(dist(p, src) / v)),
        fmm_max: 1e-5,
        allow_worse: 0.0,
    }
}

fn gradient(name: &str, mode: TimeGridMode, shape: [usize; 3], h: f64, src: [f64; 3]) -> Case {
    let (v0, k) = (4.0, 0.08);
    let v = move |z: f64| v0 + k * z;
    Case {
        name: name.into(),
        mode,
        shape,
        h,
        src,
        vel: Box::new(move |p| v(p[2])),
        exact: Box::new(move |p| {
            let r = dist(p, src);
            Some((1.0 + k * k * r * r / (2.0 * v(src[2]) * v(p[2]))).acosh() / k)
        }),
        fmm_max: 0.04,
        allow_worse: 0.0,
    }
}

/// Layers along axis `axis` (`flip`: counted from the far side), as
/// `(top, velocity)` with tops in km from the first layer at 0: exact
/// first arrival in the source's layer (direct and head waves along the
/// faster neighbouring layers).
#[allow(clippy::too_many_arguments)]
fn layered(
    name: &str,
    mode: TimeGridMode,
    shape: [usize; 3],
    h: f64,
    src: [f64; 3],
    axis: usize,
    flip: bool,
    layers: Vec<(f64, f64)>,
    fmm_max: f64,
) -> Case {
    let extent = (shape[axis] - 1) as f64 * h;
    let u = move |p: [f64; 3]| if flip { extent - p[axis] } else { p[axis] };
    let vel_of = {
        let layers = layers.clone();
        // the last cells (beyond the last node) belong to the edge layer
        move |u: f64| layers.iter().rev().find(|l| l.0 <= u.max(0.0)).unwrap().1
    };
    let us = u(src);
    let li = layers.iter().rposition(|l| l.0 <= us).unwrap();
    let (za, vs) = layers[li];
    let zb = layers.get(li + 1).map_or(f64::INFINITY, |l| l.0);
    let mut heads = Vec::new();
    if li > 0 && layers[li - 1].1 > vs {
        heads.push((za, layers[li - 1].1));
    }
    if let Some(l) = layers.get(li + 1)
        && l.1 > vs
    {
        heads.push((zb, l.1));
    }
    let exact = move |p: [f64; 3]| {
        let up = u(p);
        if up < za - 1e-9 || up > zb + 1e-9 {
            return None;
        }
        let r = dist(p, src);
        let x = (r * r - (up - us).powi(2)).max(0.0).sqrt();
        let mut t = r / vs;
        for &(zi, v) in &heads {
            let path = (zi - us).abs() + (zi - up).abs();
            let cos = (1.0 - (vs / v).powi(2)).sqrt();
            if x >= path * (vs / v) / cos {
                t = t.min(x / v + path * cos / vs);
            }
        }
        Some(t)
    };
    Case {
        name: name.into(),
        mode,
        shape,
        h,
        src,
        vel: Box::new(move |p| vel_of(u(p))),
        exact: Box::new(exact),
        fmm_max,
        allow_worse: 0.0,
    }
}

/// Exact first arrival in flat layers `(top, velocity)` (depth `z` down,
/// the last layer unbounded) from depth `zs` to horizontal distance `x` and
/// depth `z`: the direct ray (bisection on the ray parameter) and the head
/// wave along every interface whose refractor is faster than each layer
/// its legs cross.
fn layered_time(layers: &[(f64, f64)], zs: f64, x: f64, z: f64) -> f64 {
    // (thickness, velocity) of the layers between depths a <= b
    let pieces = |a: f64, b: f64| -> Vec<(f64, f64)> {
        (0..layers.len())
            .filter_map(|i| {
                let bot = layers.get(i + 1).map_or(f64::INFINITY, |l| l.0);
                let (lo, hi) = (a.max(layers[i].0), b.min(bot));
                (hi > lo).then_some((hi - lo, layers[i].1))
            })
            .collect()
    };
    let legs = pieces(zs.min(z), zs.max(z));
    let mut best = if legs.is_empty() {
        // same depth: along the faster layer touching it
        let i = layers.iter().rposition(|l| l.0 <= z).unwrap();
        let on_top = i > 0 && layers[i].0 == z;
        x / if on_top {
            layers[i].1.max(layers[i - 1].1)
        } else {
            layers[i].1
        }
    } else {
        let vmax = legs.iter().map(|l| l.1).fold(0.0, f64::max);
        let x_of = |p: f64| -> f64 {
            legs.iter()
                .map(|&(h, v)| h * p * v / (1.0 - (p * v).powi(2)).sqrt())
                .sum()
        };
        let (mut lo, mut hi) = (0.0, 1.0 / vmax);
        for _ in 0..200 {
            let m = 0.5 * (lo + hi);
            if x_of(m) < x { lo = m } else { hi = m }
        }
        let p = 0.5 * (lo + hi);
        p * x
            + legs
                .iter()
                .map(|&(h, v)| h * (1.0 / (v * v) - p * p).max(0.0).sqrt())
                .sum::<f64>()
    };
    for i in 1..layers.len() {
        let zi = layers[i].0;
        // refractor below both ends (the lower layer) or above (the upper)
        for (vr, below) in [(layers[i].1, true), (layers[i - 1].1, false)] {
            if (below && (zs > zi || z > zi)) || (!below && (zs < zi || z < zi)) {
                continue;
            }
            let mut l = pieces(zs.min(zi), zs.max(zi));
            l.extend(pieces(z.min(zi), z.max(zi)));
            if l.iter().any(|&(_, v)| v >= vr) {
                continue;
            }
            let reach: f64 = l
                .iter()
                .map(|&(h, v)| h * (v / vr) / (1.0 - (v / vr).powi(2)).sqrt())
                .sum();
            if x >= reach {
                let legs: f64 = l
                    .iter()
                    .map(|&(h, v)| h * (1.0 / (v * v) - 1.0 / (vr * vr)).sqrt())
                    .sum();
                best = best.min(x / vr + legs);
            }
        }
    }
    best
}

/// A grid of flat layers `(top, velocity)` (km, km/s) with the exact first
/// arrival at every node (in 2D the source is at x = y = 0).
fn layered_1d(
    name: &str,
    mode: TimeGridMode,
    shape: [usize; 3],
    h: f64,
    src: [f64; 3],
    layers: Vec<(f64, f64)>,
    fmm_max: f64,
) -> Case {
    let l = layers.clone();
    Case {
        name: name.into(),
        mode,
        shape,
        h,
        src,
        vel: Box::new(move |p| l.iter().rev().find(|l| l.0 <= p[2]).unwrap().1),
        exact: Box::new(move |p| {
            let x = (p[0] - src[0]).hypot(p[1] - src[1]);
            Some(layered_time(&layers, src[2], x, p[2]))
        }),
        fmm_max,
        allow_worse: 0.0,
    }
}

const G3: TimeGridMode = TimeGridMode::Grid3D;
const G2: TimeGridMode = TimeGridMode::Grid2D;

#[test]
fn homogeneous_cases() {
    for c in [
        homogeneous("homogeneous 3D interior", G3, [31; 3], 0.5, [7.3, 7.6, 5.2]),
        homogeneous("homogeneous 3D node", G3, [31; 3], 0.5, [7.0, 7.5, 5.0]),
        homogeneous("homogeneous 3D corner", G3, [31; 3], 0.5, [0.0; 3]),
        homogeneous(
            "homogeneous 3D near edge",
            G3,
            [31; 3],
            0.5,
            [0.1, 0.2, 7.3],
        ),
        homogeneous("homogeneous 2D", G2, [2, 61, 41], 0.5, [0.0, 0.0, 5.2]),
    ] {
        check(&c);
    }
}

#[test]
fn gradient_cases() {
    for c in [
        gradient("gradient 3D", G3, [41; 3], 0.5, [10.3, 10.1, 2.2]),
        gradient(
            "gradient 3D surface corner",
            G3,
            [41; 3],
            0.5,
            [0.0, 0.0, 0.0],
        ),
        gradient("gradient 2D", G2, [2, 81, 41], 0.5, [0.0, 0.0, 2.2]),
    ] {
        check(&c);
    }
}

/// Two layers (4 over 6.5 km/s at 10 km), source in the slow layer, with
/// the interface at every position relative to the refined box around the
/// source cell (inside, on its face, in its halo, beyond it).
#[test]
fn head_wave_cases() {
    for zs in [9.75, 9.0, 8.0, 7.75, 7.25, 6.25, 5.25, 4.25, 2.0] {
        let mut c = layered(
            &format!("two-layer 3D, source {:.2} km above", 10.0 - zs),
            G3,
            [41, 41, 31],
            0.5,
            [10.0, 10.25, zs],
            2,
            false,
            vec![(0.0, 4.0), (10.0, 6.5)],
            // 0.041 s without the refined source box
            0.03,
        );
        if zs == 2.0 {
            // measured: 0.0101 s early vs 0.0076 s late
            c.allow_worse = 0.003;
        }
        check(&c);
    }
    // the interface on each face of the refined box (4.75 cells from the
    // source), every axis and side
    for axis in 0..3 {
        for flip in [false, true] {
            let mut src = [10.1, 10.2, 10.3];
            src[axis] = if flip { 20.0 - 7.625 } else { 7.625 };
            let c = layered(
                &format!(
                    "two-layer 3D, interface on box face {axis}{}",
                    if flip { "-" } else { "+" }
                ),
                G3,
                [41; 3],
                0.5,
                src,
                axis,
                flip,
                vec![(0.0, 4.0), (10.0, 6.5)],
                0.05,
            );
            check(&c);
        }
    }
    check(&layered(
        "two-layer 2D",
        G2,
        [2, 81, 31],
        0.5,
        [0.0, 0.0, 6.25],
        2,
        false,
        vec![(0.0, 4.0), (10.0, 6.5)],
        0.05,
    ));
}

/// Head-wave errors converge at first order in the cell size (they come
/// from front crossings, where the time is not differentiable).
#[test]
fn head_wave_convergence() {
    let mut errs = Vec::new();
    for h in [1.0, 0.5, 0.25] {
        let n = (20.0 / h) as usize + 1;
        let c = layered(
            &format!("two-layer h {h}"),
            G3,
            [n, n, (15.0 / h) as usize + 1],
            h,
            [10.0, 10.25, 6.25],
            2,
            false,
            vec![(0.0, 4.0), (10.0, 6.5)],
            0.05,
        );
        let g = GridGeometry::new(c.shape, [0.0; 3], [c.h; 3]).unwrap();
        let m = model(&c);
        let (e, _) = errors(&c, &ours(&c, &m, &g).0);
        let orig = original(&c, &m, &g).map(|(t, _)| errors(&c, &t).0);
        eprintln!("head-wave convergence h {h}: fmm {e:?}, original {orig:?}");
        errs.push(e.abs());
    }
    for w in errs.windows(2) {
        assert!(w[1] < 0.65 * w[0], "not first order: {errs:?}");
    }
}

#[test]
fn contrast_cases() {
    // high contrast 1:5; measured 0.0481 s early vs 0.0468 s late
    let mut c = layered(
        "contrast 1:5",
        G3,
        [41, 41, 31],
        0.5,
        [10.0, 10.25, 6.25],
        2,
        false,
        vec![(0.0, 2.0), (10.0, 10.0)],
        0.06,
    );
    c.allow_worse = 0.002;
    check(&c);
    // low-velocity layer, source inside it; measured 0.0202 s early vs
    // 0.0191 s late
    let mut c = layered(
        "low-velocity layer",
        G3,
        [41, 41, 41],
        0.5,
        [5.0, 10.0, 9.0],
        2,
        false,
        vec![(0.0, 6.0), (6.0, 4.0), (12.0, 7.0)],
        0.05,
    );
    c.allow_worse = 0.002;
    check(&c);
    // source in the fast layer near a grid corner: direct wave only
    check(&layered(
        "source in fast layer, near corner",
        G3,
        [41, 41, 31],
        0.5,
        [0.2, 0.3, 12.1],
        2,
        false,
        vec![(0.0, 4.0), (10.0, 6.5)],
        0.05,
    ));
    // source in the slow layer near a grid corner
    check(&layered(
        "source in slow layer, near corner",
        G3,
        [41, 41, 31],
        0.5,
        [0.2, 0.3, 6.1],
        2,
        false,
        vec![(0.0, 4.0), (10.0, 6.5)],
        0.05,
    ));
}

/// Whole grids of three and two flat layers against exact first arrivals
/// (direct and head waves in every layer): 2D 150 x 40 km, 3D 20 km cubes.
/// Before second-order stencils stopped at interfaces, fast marching was
/// up to 0.12 s early above a fast layer (`INTERFACE_JUMP` in `fmm`).
#[test]
fn layered_whole_grid_cases() {
    let lvz = vec![(0.0, 6.0), (3.0, 3.5), (5.0, 6.5)];
    let contrast = vec![(0.0, 2.0), (4.0, 10.0)];
    // (name, layers, source, mode, nodes, cap, allow_worse); measured
    // largest |error| (fast marching, original) in each comment
    let cases = [
        // 0.0157, 0.0319
        (
            "low-velocity layer 2D, source 1 km",
            &lvz,
            [0.0, 0.0, 1.0],
            G2,
            [2, 301, 81],
            0.02,
            0.0,
        ),
        // 0.0201, 0.0329
        (
            "low-velocity layer 2D, source 4 km",
            &lvz,
            [0.0, 0.0, 4.0],
            G2,
            [2, 301, 81],
            0.025,
            0.0,
        ),
        // 0.0393, 0.0224: early where the head wave overtakes the direct
        // wave (4 km from the source, near its depth), the front-crossing
        // bias of `contrast_cases`
        (
            "contrast 1:5 2D, source 2.25 km",
            &contrast,
            [0.0, 0.0, 2.25],
            G2,
            [2, 301, 81],
            0.045,
            0.02,
        ),
        // 0.0130, 0.0166
        (
            "contrast 1:5 2D, source 6 km",
            &contrast,
            [0.0, 0.0, 6.0],
            G2,
            [2, 301, 81],
            0.02,
            0.0,
        ),
        // 0.0151, 0.0282
        (
            "low-velocity layer 3D",
            &lvz,
            [7.3, 9.6, 1.0],
            G3,
            [41; 3],
            0.02,
            0.0,
        ),
        // 0.0130, 0.0124: late by 0.0007 s more than the original
        (
            "contrast 1:5 3D, source 6 km",
            &contrast,
            [7.3, 9.6, 6.0],
            G3,
            [41; 3],
            0.02,
            0.002,
        ),
    ];
    for (name, layers, src, mode, shape, fmm_max, allow_worse) in cases {
        let mut c = layered_1d(name, mode, shape, 0.5, src, layers.clone(), fmm_max);
        c.allow_worse = allow_worse;
        check(&c);
    }
}

/// A very fast half-space below a slow one (slowness 1 over 0.01 at
/// plane 16, unit cells), source at node (10, 10, 10): the time at
/// (15, 15, 15) is the head wave along the interface, 7.0704 s.
#[test]
fn very_fast_half_space() {
    let m = Array3::from_shape_fn((25, 25, 25), |(_, _, k)| if k >= 16 { 0.01 } else { 1.0 });
    let t = aseis_nonlinloc::fmm::fast_marching(m.view(), [10.0; 3], true).unwrap();
    let head = 6.0 + 0.01 * 50f64.sqrt() + 1.0;
    let v = f64::from(t[[15, 15, 15]]);
    eprintln!("very fast half-space: t(15,15,15) = {v:.5}, head wave {head:.5}");
    assert!((v - head).abs() < 2e-3, "{v} vs {head}");
}

/// Take-off angles against the exact ray directions, for the rewrite's
/// angles (from its times) and the original's.
#[test]
fn take_off_angles() {
    for c in [
        homogeneous("homogeneous 3D interior", G3, [31; 3], 0.5, [7.3, 7.6, 5.2]),
        gradient("gradient 3D", G3, [41; 3], 0.5, [10.3, 10.1, 2.2]),
    ] {
        let g = GridGeometry::new(c.shape, [0.0; 3], [c.h; 3]).unwrap();
        let m = model(&c);
        let (_, a) = ours(&c, &m, &g);
        let e = angle_errors(&c, &a);
        let orig = original(&c, &m, &g).map(|(_, ac)| angle_errors(&c, &ac));
        eprintln!(
            "angles {}: original (median, p99, max) {orig:?} deg, fmm {e:?} deg",
            c.name
        );
        // Angles are quantized to 0.1 deg and come from centred
        // differences of the times (the original's method), whose error
        // near the source dominates the maximum.
        assert!(e.0 < 0.2 && e.1 < 3.0 && e.2 < 4.0, "{}: {e:?}", c.name);
        if let Some(o) = orig {
            assert!(
                e.1 <= o.1 + 0.1 && e.2 <= o.2 + 0.1,
                "{}: {e:?} vs {o:?}",
                c.name
            );
        }
    }
}

#[test]
fn reference_requirement_rule() {
    for (v, want) in [
        (None, false),
        (Some(""), false),
        (Some("0"), false),
        (Some("1"), true),
        (Some("yes"), true),
        (Some("true"), true),
    ] {
        assert_eq!(required(v), want, "{v:?}");
    }
}

/// Second-order stencils halve the head-wave error of first-order ones
/// (both converge at first order there; see `head_wave_convergence`).
#[test]
fn second_order_matters() {
    for c in [
        layered(
            "two-layer",
            G3,
            [41, 41, 31],
            0.5,
            [10.0, 10.25, 6.25],
            2,
            false,
            vec![(0.0, 4.0), (10.0, 6.5)],
            0.05,
        ),
        layered(
            "low-velocity layer",
            G3,
            [41, 41, 41],
            0.5,
            [5.0, 10.0, 9.0],
            2,
            false,
            vec![(0.0, 6.0), (6.0, 4.0), (12.0, 7.0)],
            0.05,
        ),
    ] {
        let m = model(&c);
        let err = |order| {
            let t = aseis_nonlinloc::fmm::fast_marching(m.view(), c.src.map(|v| v / c.h), order)
                .unwrap()
                .mapv(f64::from);
            errors(&c, &t).0.abs()
        };
        let (second, first) = (err(true), err(false));
        eprintln!(
            "{}: max |error| second order {second:.4}, first order {first:.4}",
            c.name
        );
        assert!(first > 1.8 * second, "{}: {first} vs {second}", c.name);
    }
}
