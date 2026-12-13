//! Shared helpers for the integration tests.
#![allow(dead_code)]

pub mod synth;

use aseis_hypoinverse::formats::{
    ArchiveEvent, Dataset, Letters, TrialSource, build_dataset, read_archive, read_crh,
    read_delays, read_stations,
};
use aseis_hypoinverse::{Config, CrustModel, Locations, SModel, VelocityModel};
use std::path::{Path, PathBuf};

/// The vendored Hypoinverse test directory.
pub fn testone_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/hypoinverse/testone")
}

pub fn read(path: &Path) -> String {
    // The station file has a few non-UTF-8 bytes in comment columns.
    String::from_utf8_lossy(&std::fs::read(path).unwrap()).into_owned()
}

/// The `hyp2000` binary, or `None` (with a note) when `ASEIS_BIN_DIR` is
/// unset. With `ASEIS_REQUIRE_REFERENCE` set to anything but empty or `0`
/// (the rule of `tests/conftest.py::require_reference`) a missing oracle is
/// a failure.
pub fn oracle_binary() -> Option<PathBuf> {
    let required = required(std::env::var("ASEIS_REQUIRE_REFERENCE").ok().as_deref());
    let Some(dir) = std::env::var_os("ASEIS_BIN_DIR") else {
        assert!(
            !required,
            "ASEIS_REQUIRE_REFERENCE is set but ASEIS_BIN_DIR is not"
        );
        eprintln!("skipping the oracle comparison: ASEIS_BIN_DIR is not set");
        return None;
    };
    let bin = Path::new(&dir).join("hyp2000");
    assert!(
        bin.exists(),
        "ASEIS_BIN_DIR is set but {} is missing",
        bin.display()
    );
    Some(bin)
}

/// The configuration of `testone.hyp` (the settings that differ from
/// [`Config::default`]).
pub fn testone_config() -> Config {
    let mut c = Config::default();
    c.residual_weighting.cutoff = 0.10;
    c.residual_weighting.factor1 = 2.0;
    c.initial_distance_weighting.start_iteration = 1;
    c.distance_weighting.cutoff = 15.0;
    c.distance_weighting.factor1 = 3.5;
    c.distance_weighting.factor2 = 7.0;
    c.code_weights = [1.0, 0.5, 0.2, 0.1];
    c
}

pub struct Testone {
    pub config: Config,
    pub model: CrustModel,
    pub data: Dataset,
    pub input: Vec<ArchiveEvent>,
}

pub fn testone() -> Testone {
    let dir = testone_dir();
    let stations = read_stations(&read(&dir.join("allseed.sta"))).unwrap();
    let delays = read_delays(&read(&dir.join("gey4.del"))).unwrap();
    let (_, crh) = read_crh(&read(&dir.join("gey.crh"))).unwrap();
    let input = read_archive(&read(&dir.join("testone.phs"))).unwrap();
    let data = build_dataset(
        &stations,
        &delays,
        &input,
        Letters::default(),
        TrialSource::Terminator,
    )
    .unwrap();
    Testone {
        config: testone_config(),
        model: CrustModel::with_ratio(VelocityModel::Layered(crh), 1.78),
        data,
        input,
    }
}

/// A Rust run with what produced it.
pub struct RunView<'a> {
    pub model: &'a CrustModel,
    pub legacy: bool,
    pub data: &'a Dataset,
    pub input: &'a [ArchiveEvent],
    pub out: &'a Locations,
}

/// Largest differences between a Rust solution and a Hypoinverse archive
/// event. NaN in a Rust value counts as an infinite difference.
#[derive(Debug, Default, Clone)]
pub struct Diffs {
    /// Epicenter offset (km).
    pub horizontal: f64,
    /// Model depth (archive columns 32-36).
    pub depth: f64,
    /// Depth below sea level (archive columns 175-179).
    pub geoid_depth: f64,
    /// Depth datum (m).
    pub datum: f64,
    pub origin_time: f64,
    pub rms: f64,
    pub erh: f64,
    pub erz: f64,
    pub n_weighted: i64,
    pub n_s_weighted: i64,
    pub gap: f64,
    pub min_distance: f64,
    /// Whether the remarks differ.
    pub remark: bool,
    /// Error ellipsoid: largest difference of the three axis lengths (km)
    /// and of the directions of the two largest axes (degrees), where they
    /// are resolved (see [`compare`]).
    pub axis_length: f64,
    pub axis_direction: f64,
    /// Rust axes with an azimuth outside 0-360 or a dip outside 0-90.
    pub axis_convention: bool,
    /// Per-pick maxima over picks with a final weight of at least 0.1 in
    /// either program.
    pub residual: f64,
    pub weight: f64,
    pub distance: f64,
    pub takeoff: f64,
    pub azimuth: f64,
    pub delay: f64,
    /// Number of picks compared.
    pub n_picks: usize,
    /// Picks weighted by Rust that the oracle does not report.
    pub unmatched: usize,
    /// Picks whose rays leave the source on different branches (up- versus
    /// down-going) with equal travel times at a point where the branch is
    /// ambiguous; their takeoff angles are not compared.
    pub branch_flips: usize,
}

fn angle_diff(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(360.0);
    d.min(360.0 - d)
}

/// `acc = max(acc, |a - b|)`, with a NaN difference as infinite.
fn worst(acc: &mut f64, diff: f64) {
    *acc = if diff.is_nan() {
        f64::INFINITY
    } else {
        acc.max(diff.abs())
    };
}

/// Unit vector of an axis with azimuth `az` and dip `dip` (degrees).
fn axis_vector(az: f64, dip: f64) -> [f64; 3] {
    let (a, d) = (az.to_radians(), dip.to_radians());
    [d.cos() * a.cos(), d.cos() * a.sin(), d.sin()]
}

/// Angle (degrees, 0-90) between two undirected axes.
fn axis_angle(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dot: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
    dot.abs().min(1.0).acos().to_degrees()
}

/// Whether the up- or down-going branch of a ray is ambiguous near the
/// Rust solution: the oracle's takeoff angle is within 5 degrees of
/// horizontal, or the model's rays from the Rust source and from sources
/// 0.5 km farther or closer or 0.1 km shallower or deeper do not all leave
/// on the same branch (a crossover distance or a layer top is near).
fn branch_ambiguous(run: &RunView, i: usize, z: f64, oracle_takeoff: f64) -> bool {
    if (oracle_takeoff - 90.0).abs() <= 5.0 {
        return true;
    }
    let j = run.data.pick_station[i] as usize;
    let elev = run.data.elevation[j];
    let d = run.out.pick_distance[i];
    let model: &VelocityModel = match (&run.model.s, run.data.pick_phase[i]) {
        (SModel::Model(m), 1) => m,
        _ => &run.model.p,
    };
    let up: Vec<bool> = [(0.0, 0.0), (-0.5, 0.0), (0.5, 0.0), (0.0, -0.1), (0.0, 0.1)]
        .iter()
        .filter_map(|(dd, dz)| {
            let (d, z) = ((d + dd).max(0.0), z + dz);
            let ray = if run.legacy {
                model.legacy_ray(d, z, elev)
            } else {
                model.ray(d, z, elev)
            };
            ray.map(|r| r.takeoff > 90.0)
        })
        .collect();
    up.iter().any(|&u| u) && up.iter().any(|&u| !u)
}

/// Compare event `e` of a Rust run with archive event `arc`.
pub fn compare(run: &RunView, e: usize, arc: &ArchiveEvent) -> Diffs {
    let h = &arc.header;
    let loc = run.out.event(e);
    let dlat = (loc.latitude - h.latitude) * 111.19;
    let dlon = (loc.longitude - h.longitude) * 111.19 * h.latitude.to_radians().cos();
    let mut d = Diffs {
        n_weighted: (loc.n_weighted - h.n_weighted).abs(),
        n_s_weighted: (loc.n_s_weighted - h.n_s_weighted).abs(),
        remark: char::from(loc.remark.code()) != h.remark,
        ..Diffs::default()
    };
    worst(&mut d.horizontal, dlat.hypot(dlon));
    worst(&mut d.depth, loc.model_depth - h.depth);
    worst(&mut d.geoid_depth, loc.depth - h.geoid_depth);
    worst(&mut d.datum, loc.depth_datum - h.datum);
    worst(&mut d.origin_time, loc.origin_time - (h.minute + h.seconds));
    worst(&mut d.rms, loc.rms - h.rms);
    worst(&mut d.erh, loc.erh - h.erh);
    worst(&mut d.erz, loc.erz - h.erz);
    worst(&mut d.gap, loc.gap - h.gap);
    worst(&mut d.min_distance, loc.min_distance - h.min_distance);

    // Error ellipsoid. An axis direction is compared only where it is
    // resolved: its length differs from the other axes' by over 10 %.
    let axes = &loc.error_axes;
    for (k, axis) in axes.iter().enumerate() {
        let (az, dip, len) = h.error_axes[k];
        worst(&mut d.axis_length, axis.length - len);
        d.axis_convention |=
            !(0.0..=360.0).contains(&axis.azimuth) || !(0.0..=90.0).contains(&axis.dip);
        let distinct = (0..3)
            .filter(|&l| l != k)
            .all(|l| (axes[l].length - axis.length).abs() > 0.1 * axis.length);
        if k < 2 && distinct {
            let angle = axis_angle(axis_vector(axis.azimuth, axis.dip), axis_vector(az, dip));
            worst(&mut d.axis_direction, angle);
        }
    }

    let range = run.data.event_offsets[e] as usize..run.data.event_offsets[e + 1] as usize;
    for i in range {
        let src = &run.input[e].phases[run.data.pick_line[i] as usize];
        let out = arc.phases.iter().find(|p| {
            p.station == src.station
                && p.network == src.network
                && p.channel == src.channel
                && p.location == src.location
        });
        let reading = out.and_then(|o| {
            if run.data.pick_phase[i] == 0 {
                o.p.as_ref()
            } else {
                o.s.as_ref()
            }
        });
        let rust_weight = run.out.pick_weight[i];
        let (Some(out), Some(r)) = (out, reading) else {
            if rust_weight >= 0.1 || rust_weight.is_nan() {
                d.unmatched += 1;
            }
            continue;
        };
        if r.weight < 0.1 && rust_weight < 0.1 {
            continue;
        }
        d.n_picks += 1;
        let p = |c: &Vec<f64>| c[i];
        worst(&mut d.residual, p(&run.out.pick_residual) - r.residual);
        worst(&mut d.weight, rust_weight - r.weight);
        worst(&mut d.distance, p(&run.out.pick_distance) - out.distance);
        worst(&mut d.delay, p(&run.out.pick_delay) - r.delay);
        let azimuth = p(&run.out.pick_azimuth);
        worst(&mut d.azimuth, angle_diff(azimuth, out.azimuth));
        let takeoff = p(&run.out.pick_takeoff);
        let dt = takeoff - out.takeoff;
        let flip = (takeoff - 90.0) * (out.takeoff - 90.0) <= 0.0;
        let same_time = (p(&run.out.pick_residual) - r.residual).abs() <= 0.02;
        if dt.abs() > 2.0
            && flip
            && same_time
            && branch_ambiguous(run, i, loc.model_depth, out.takeoff)
        {
            d.branch_flips += 1;
        } else {
            worst(&mut d.takeoff, dt);
        }
    }
    d
}

/// Whether a value of `ASEIS_REQUIRE_REFERENCE` requires the oracle.
pub fn required(value: Option<&str>) -> bool {
    !matches!(value, None | Some("") | Some("0"))
}
