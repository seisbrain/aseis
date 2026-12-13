//! Golden digests: the whole `Output` of `relocate_with_tables` and
//! `relocate_3d`, bit for bit, on the small fixture and on synthetic data,
//! with and without bootstrap resamples, with table travel times and with
//! volume and distance grids (spacings that are powers of two and spacings
//! that are not), each on one thread and on all threads; and the
//! travel-time tables of a grid whose steps are not powers of two. They
//! pin the arithmetic, so a change meant to keep the results (an
//! optimization, a refactoring) is checked to keep them, while the
//! differential tests only bound the results.
//!
//! A change meant to alter results must update the digests: run
//!
//! ```text
//! ASEIS_GOLDEN_PRINT=1 cargo test -p aseis-growclust --test golden -- --nocapture
//! ```
//!
//! and replace [`GOLDEN`] with the printed table, stating in the change why
//! the results moved. The digests were generated from the port before the
//! optimizations described under "Performance" in `PORTING.md` (with this
//! file copied into its `tests/`) and are unchanged by them.

mod common;

use std::path::Path;

use aseis_growclust::io::read_control_inputs;
use aseis_growclust::{
    Config, Datum, GridKind, GridValues, GrowClust3DOptions, Output, StationGrids, TravelTimeGrid,
    TravelTimeModel, TravelTimeTables, relocate_3d, relocate_with_tables,
};
use common::three_d::{self, Scenario};
use common::{SynthSpec, example_model, example_tables, synthetic};
use ndarray::Array3;

/// The digests, by case name.
const GOLDEN: &[(&str, u64)] = &[
    ("tables 0.7/1.3", 0x1ff97acb507c95af),
    ("small 1-D nboot 0", 0x669c40f9b2aaa82b),
    ("small 3-D tables nboot 0", 0x6cb13171c3e25ef9),
    ("small 1-D nboot 4", 0x229f72eb840a5389),
    ("small 3-D tables nboot 4", 0x6169f5695ed72427),
    ("synthetic 1-D nboot 0", 0x2a0b5dd88edd2476),
    ("synthetic 1-D nboot 3", 0x2bc58e20ed5242cf),
    ("synthetic 3-D volume nboot 0", 0x0db7361f9f2ad9b9),
    ("synthetic 3-D volume nboot 3", 0x5d119c3519d5808c),
    (
        "synthetic 3-D volume 0.3/0.35/0.55 nboot 0",
        0xdafe477e24e2bc1a,
    ),
    (
        "synthetic 3-D volume 0.3/0.35/0.55 nboot 3",
        0x7699224ea3dbb7ea,
    ),
    ("synthetic 3-D distance nboot 0", 0x1decf9f8d50b28e0),
    ("synthetic 3-D distance nboot 3", 0x85a48e99175cafc0),
];

/// FNV-1a, a fixed hash with no dependency.
fn fnv(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Digest of the `Debug` text of `out` (which prints every `f64` exactly).
fn digest(out: &Output) -> u64 {
    fnv(format!("{out:?}").as_bytes())
}

/// The digest of `run` on one thread, checked equal to that on all
/// threads.
fn both_pools(run: impl Fn() -> Output + Sync) -> u64 {
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| digest(&run()));
    assert_eq!(digest(&run()), one, "thread-count dependence");
    one
}

/// Compare the digests with [`GOLDEN`], or print them with
/// `ASEIS_GOLDEN_PRINT` set.
fn check(got: &[(String, u64)]) {
    if std::env::var_os("ASEIS_GOLDEN_PRINT").is_some_and(|v| !v.is_empty() && v != "0") {
        for (name, d) in got {
            println!("    (\"{name}\", 0x{d:016x}),");
        }
        return;
    }
    let bad: Vec<String> = got
        .iter()
        .filter(|(name, d)| GOLDEN.iter().find(|g| g.0 == name).map(|g| g.1) != Some(*d))
        .map(|(name, d)| format!("{name}: 0x{d:016x}"))
        .collect();
    assert!(bad.is_empty(), "digests changed: {bad:?}");
}

#[test]
fn tables_with_steps_that_are_not_powers_of_two() {
    let cfg = Config {
        tt_dep1: 25.0,
        tt_ddep: 0.7,
        tt_del1: 120.0,
        tt_ddel: 1.3,
        ..Config::default()
    };
    let t = TravelTimeTables::build(&example_model().view(), &cfg).unwrap();
    let mut bytes = Vec::new();
    for tab in [&t.p, &t.s] {
        for v in tab.time.iter().chain(&tab.distance).chain(&tab.depth) {
            bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    check(&[("tables 0.7/1.3".into(), fnv(&bytes))]);
}

#[test]
fn small_fixture() {
    let ctl = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/small/small.inp");
    let inputs = read_control_inputs(&ctl, None, ctl.parent().unwrap()).unwrap();
    let (ev, st, dts) = (
        inputs.events.view(),
        inputs.stations.view(),
        inputs.dts.view(),
    );
    let base = &inputs.control.config;
    let tables = TravelTimeTables::build(&inputs.model.view(), base).unwrap();
    let proj = aseis_growclust::Projection::from_names(
        "tmerc",
        "WGS84",
        ev.lat.mean().unwrap(),
        ev.lon.mean().unwrap(),
        0.0,
        None,
    )
    .unwrap();
    let opts = GrowClust3DOptions::default();
    let mut got = Vec::new();
    for nboot in [0, 4] {
        let cfg = Config {
            nboot,
            ..base.clone()
        };
        got.push((
            format!("small 1-D nboot {nboot}"),
            both_pools(|| relocate_with_tables(&ev, &st, &dts, &tables, &cfg).unwrap()),
        ));
        let cfg = Config {
            datum: Datum::Zero,
            ..cfg
        };
        got.push((
            format!("small 3-D tables nboot {nboot}"),
            both_pools(|| {
                let model = TravelTimeModel::Tables(&tables);
                relocate_3d(&ev, &st, &dts, model, &proj, &cfg, &opts).unwrap()
            }),
        ));
    }
    check(&got);
}

#[test]
fn synthetic_1d() {
    let s = synthetic(&SynthSpec::default());
    let dts = s.dts();
    let (ev, st, dts) = (s.events.view(), s.stations.view(), dts.view());
    let mut got = Vec::new();
    for nboot in [0, 3] {
        let cfg = Config {
            nboot,
            ..Config::default()
        };
        got.push((
            format!("synthetic 1-D nboot {nboot}"),
            both_pools(|| relocate_with_tables(&ev, &st, &dts, example_tables(), &cfg).unwrap()),
        ));
    }
    check(&got);
}

#[test]
fn synthetic_3d_grids() {
    fn grids(g: Vec<TravelTimeGrid<'_>>, n: usize, n_grids: usize) -> StationGrids<'_> {
        StationGrids {
            grids: g,
            p: (0..n).map(|k| Some(k % n_grids)).collect(),
            s: vec![None; n],
        }
    }
    let s = Scenario::clusters(&[([0.0, 0.0, 8.0], 14), ([3.5, 1.0, 6.0], 10)], 0.002, 11);
    let n = s.st_xy.len();
    let vol = three_d::true_grids(&s.st_xy);
    // The same field on a grid with steps that are not powers of two.
    let odd: Vec<Array3<f32>> = s
        .st_xy
        .iter()
        .map(|st| {
            Array3::from_shape_fn((44, 41, 33), |(i, j, k)| {
                let p = [
                    -6.1 + 0.3 * i as f64,
                    -6.2 + 0.35 * j as f64,
                    0.55 * k as f64,
                ];
                three_d::true_time(p, *st) as f32
            })
        })
        .collect();
    let mean = three_d::mean_grid();

    let sets = [
        (
            "volume",
            grids(vol.iter().map(three_d::volume).collect(), n, n),
        ),
        (
            "volume 0.3/0.35/0.55",
            grids(
                odd.iter()
                    .map(|a| TravelTimeGrid {
                        values: GridValues::F32(a.view()),
                        kind: GridKind::Volume,
                        origin: [-6.1, -6.2, 0.0],
                        spacing: [0.3, 0.35, 0.55],
                        scale: 1.0,
                    })
                    .collect(),
                n,
                n,
            ),
        ),
        ("distance", grids(vec![three_d::distance(&mean)], n, 1)),
    ];
    let opts = GrowClust3DOptions::default();
    let mut got = Vec::new();
    for (name, g) in &sets {
        for nboot in [0, 3] {
            let cfg = Config {
                nboot,
                ..three_d::config()
            };
            got.push((
                format!("synthetic 3-D {name} nboot {nboot}"),
                both_pools(|| s.run(TravelTimeModel::Grids(g), &cfg, &opts).unwrap()),
            ));
        }
    }
    check(&got);
}

#[test]
fn golden_table_names_are_distinct() {
    let mut names: Vec<&str> = GOLDEN.iter().map(|g| g.0).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), GOLDEN.len());
}
