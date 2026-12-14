//! Golden results: every output column of `locate` on fixed synthetic data
//! sets with each model type, in the default and the legacy mode. The
//! differential tests only bound the results; these pin them.
//!
//! Each case is checked three ways (PORTING.md, "Golden results"):
//!
//! - one thread gives the same as all threads, bit for bit (always);
//! - tolerance pins, from the fixtures in `tests/data/golden/` (always):
//!   every integer, letter and flag value exactly; every value of the event
//!   columns and of a fixed sample of [`SAMPLE`] pick rows element by
//!   element within [`tolerance`] (NaN matching NaN); [`N_SUMS`] sums of
//!   each pick column with fixed pseudo-random weights, for the rows not
//!   sampled; and where every float value is NaN (a digest);
//! - exact digests [`GOLDEN`] of every column, bit for bit, only when
//!   ``ASEIS_GOLDEN_EXACT`` is on (set, not empty, not ``0``) on linux
//!   x86-64; otherwise a mismatch prints a note. Other math libraries (or
//!   glibc's non-FMA code path) change the last bits of some results.
//!
//! A change meant to keep the results bit for bit (an optimization, a
//! refactoring) is proven to keep them only by a run with
//! ``ASEIS_GOLDEN_EXACT=1`` on linux x86-64; without it the pins prove the
//! results stayed within [`tolerance`].
//!
//! A change meant to alter results must update both: run
//!
//! ```text
//! ASEIS_GOLDEN_PRINT=1 cargo test -p aseis-hypoinverse --test golden -- --nocapture
//! ```
//!
//! which rewrites the fixtures and prints [`GOLDEN`] (replace it with the
//! printed table), stating in the change why the results moved. The
//! digests were generated from the crate before the kernel optimizations
//! (commit 0893d745) and have not changed since.

mod common;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Write;
use std::path::PathBuf;

use aseis_core::rng::Rng;
use aseis_hypoinverse::formats::TrialSource;
use aseis_hypoinverse::{
    Config, CrustModel, GradientOverHalfspace, LinearGradient, Locations, VelocityModel,
};
use common::synth::{self, SynthTrial};

/// FNV-1a, a fixed hash with no dependency.
struct Fnv(u64);

impl Fnv {
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0 ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn f64s<'a>(&mut self, v: impl IntoIterator<Item = &'a f64>) {
        for x in v {
            self.bytes(&x.to_bits().to_le_bytes());
        }
    }
    fn i64s<'a>(&mut self, v: impl IntoIterator<Item = &'a i64>) {
        for x in v {
            self.bytes(&x.to_le_bytes());
        }
    }
}

/// Digest of every column of `out`, bit for bit.
fn digest(out: &Locations) -> u64 {
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    h.i64s(&out.status);
    h.i64s(&out.invalid_pick);
    for c in [
        &out.origin_time,
        &out.latitude,
        &out.longitude,
        &out.depth,
        &out.model_depth,
        &out.depth_datum,
        &out.rms,
        &out.erh,
        &out.erz,
        &out.gap,
        &out.min_distance,
        &out.trial_depth,
        &out.pick_residual,
        &out.pick_weight,
        &out.pick_distance,
        &out.pick_azimuth,
        &out.pick_takeoff,
        &out.pick_travel_time,
        &out.pick_delay,
        &out.pick_importance,
    ] {
        h.f64s(c);
    }
    h.f64s(&out.error_axis_length);
    h.f64s(&out.error_axis_azimuth);
    h.f64s(&out.error_axis_dip);
    h.f64s(&out.covariance);
    h.f64s(&out.singular_values);
    for c in [
        &out.datum_stations,
        &out.n_weighted,
        &out.n_s_weighted,
        &out.n_valid,
        &out.iterations,
        &out.n_free,
    ] {
        h.i64s(c);
    }
    h.bytes(&out.remark);
    h.bytes(&out.quality);
    let flags: Vec<u8> = out
        .stopped_far
        .iter()
        .chain(&out.pick_skipped)
        .map(|&b| u8::from(b))
        .collect();
    h.bytes(&flags);
    h.0
}

/// The integer, letter and flag columns of `out`, every row, by name.
fn exact_columns(out: &Locations) -> Vec<(&'static str, Vec<i64>)> {
    let bytes = |c: &[u8]| c.iter().map(|&b| i64::from(b)).collect();
    let flags = |c: &[bool]| c.iter().map(|&b| i64::from(b)).collect();
    vec![
        ("status", out.status.clone()),
        ("invalid_pick", out.invalid_pick.clone()),
        ("datum_stations", out.datum_stations.clone()),
        ("n_weighted", out.n_weighted.clone()),
        ("n_s_weighted", out.n_s_weighted.clone()),
        ("n_valid", out.n_valid.clone()),
        ("iterations", out.iterations.clone()),
        ("n_free", out.n_free.clone()),
        ("remark", bytes(&out.remark)),
        ("quality", bytes(&out.quality)),
        ("stopped_far", flags(&out.stopped_far)),
        ("pick_skipped", flags(&out.pick_skipped)),
    ]
}

/// Names of [`float_columns`], in order: [`EVENT_COLUMNS`] event columns,
/// then the pick columns.
const FLOAT_NAMES: [&str; 25] = [
    "origin_time",
    "latitude",
    "longitude",
    "depth",
    "model_depth",
    "depth_datum",
    "rms",
    "erh",
    "erz",
    "gap",
    "min_distance",
    "trial_depth",
    "error_axis_length",
    "error_axis_azimuth",
    "error_axis_dip",
    "covariance",
    "singular_values",
    "pick_residual",
    "pick_weight",
    "pick_distance",
    "pick_azimuth",
    "pick_takeoff",
    "pick_travel_time",
    "pick_delay",
    "pick_importance",
];

/// Number of event columns at the start of [`FLOAT_NAMES`].
const EVENT_COLUMNS: usize = 17;

/// The float columns of `out`, named by [`FLOAT_NAMES`]; matrices are
/// flattened row by row. Origin times are taken relative to `reference`
/// (each event's first pick time, which is within a minute of it, so the
/// difference is exact and small enough to pin to 1e-6 s).
fn float_columns(out: &Locations, reference: &[f64]) -> [Vec<f64>; 25] {
    let col = |c: &[f64]| c.to_vec();
    [
        out.origin_time
            .iter()
            .zip(reference)
            .map(|(t, r)| t - r)
            .collect(),
        col(&out.latitude),
        col(&out.longitude),
        col(&out.depth),
        col(&out.model_depth),
        col(&out.depth_datum),
        col(&out.rms),
        col(&out.erh),
        col(&out.erz),
        col(&out.gap),
        col(&out.min_distance),
        col(&out.trial_depth),
        col(out.error_axis_length.as_slice().unwrap()),
        col(out.error_axis_azimuth.as_slice().unwrap()),
        col(out.error_axis_dip.as_slice().unwrap()),
        col(out.covariance.as_slice().unwrap()),
        col(out.singular_values.as_slice().unwrap()),
        col(&out.pick_residual),
        col(&out.pick_weight),
        col(&out.pick_distance),
        col(&out.pick_azimuth),
        col(&out.pick_takeoff),
        col(&out.pick_travel_time),
        col(&out.pick_delay),
        col(&out.pick_importance),
    ]
}

/// Pick rows pinned value by value in each case.
const SAMPLE: usize = 256;

/// Number of weighted sums pinned per pick column.
const N_SUMS: usize = 4;

/// Seed of the sampled rows and of the weights.
const SEED: u64 = 0x0060_1de2;

/// The [`SAMPLE`] pick rows of `n` pinned value by value (all rows if
/// there are no more), distinct and in increasing order.
fn sample_rows(n: usize) -> Vec<usize> {
    if n <= SAMPLE {
        return (0..n).collect();
    }
    let mut rng = Rng::for_stream(SEED, 0);
    let mut taken = vec![false; n];
    let mut rows = Vec::with_capacity(SAMPLE);
    while rows.len() < SAMPLE {
        let k = rng.below(n);
        if !taken[k] {
            taken[k] = true;
            rows.push(k);
        }
    }
    rows.sort_unstable();
    rows
}

/// [`N_SUMS`] sums of `column` (pick column `c`), each with its own fixed
/// weights, uniform in [1, 2), NaN values left out. Weights of at least 1
/// make a sum change by at least as much as any one value; random weights
/// make values moved between rows change it, whatever the moves (unlike
/// weights that follow a pattern, which a double swap can cancel).
fn weighted_sums(column: &[f64], c: usize) -> [f64; N_SUMS] {
    std::array::from_fn(|s| {
        let mut rng = Rng::for_stream(SEED, 1 + (N_SUMS * c + s) as u64);
        column
            .iter()
            .map(|x| (1.0 + rng.uniform(), x))
            .filter(|(_, x)| !x.is_nan())
            .map(|(w, x)| w * x)
            .sum()
    })
}

/// Absolute tolerance of a pinned value or sum `want`: 1e-7 plus 1e-13 of
/// its size. Other math libraries moved values by at most 1.7e-9 and sums
/// by at most 2.2e-9 (PORTING.md, "Golden results"). A change of 1e-6
/// exceeds it: [`outputs_match_golden_results`] checks that every
/// tolerance is below 1e-6.
fn tolerance(want: f64) -> f64 {
    1e-7 + 1e-13 * want.abs()
}

/// Digest of where the float columns of `out` are NaN, every row.
fn nan_digest(columns: &[Vec<f64>]) -> u64 {
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    for c in columns {
        h.bytes(&(c.len() as u64).to_le_bytes());
        let nan: Vec<u8> = c.iter().map(|x| u8::from(x.is_nan())).collect();
        h.bytes(&nan);
    }
    h.0
}

/// The tolerance pins of one case and mode (a fixture's section).
#[derive(Debug, Clone, PartialEq)]
struct Pins {
    nan: u64,
    exact: Vec<(String, Vec<i64>)>,
    rows: Vec<usize>,
    /// Every value of each event column, the sampled rows of each pick
    /// column.
    values: Vec<(String, Vec<f64>)>,
    sums: Vec<(String, [f64; N_SUMS])>,
}

impl Pins {
    fn of(out: &Locations, reference: &[f64]) -> Self {
        let columns = float_columns(out, reference);
        let rows = sample_rows(out.pick_residual.len());
        let values = columns
            .iter()
            .enumerate()
            .map(|(c, col)| {
                let v = if c < EVENT_COLUMNS {
                    col.clone()
                } else {
                    rows.iter().map(|&k| col[k]).collect()
                };
                (FLOAT_NAMES[c].to_string(), v)
            })
            .collect();
        let sums = columns
            .iter()
            .enumerate()
            .skip(EVENT_COLUMNS)
            .map(|(c, col)| (FLOAT_NAMES[c].to_string(), weighted_sums(col, c)))
            .collect();
        Self {
            nan: nan_digest(&columns),
            exact: exact_columns(out)
                .into_iter()
                .map(|(n, v)| (n.to_string(), v))
                .collect(),
            rows,
            values,
            sums,
        }
    }

    /// The mismatches of `self` (computed) against `want` (the fixture), as
    /// messages (none: they match).
    fn mismatches(&self, want: &Pins) -> Vec<String> {
        let mut bad = Vec::new();
        if self.nan != want.nan {
            bad.push(format!(
                "NaN positions: {:#018x} != {:#018x}",
                self.nan, want.nan
            ));
        }
        if self.rows != want.rows {
            bad.push("sampled pick rows differ".into());
        }
        for ((name, got), (wname, w)) in self.exact.iter().zip(&want.exact) {
            assert_eq!(name, wname);
            if got.len() != w.len() {
                bad.push(format!("{name}: {} values != {}", got.len(), w.len()));
            } else if let Some(k) = (0..got.len()).find(|&k| got[k] != w[k]) {
                bad.push(format!("{name}[{k}]: {} != {}", got[k], w[k]));
            }
        }
        let close = |g: f64, w: f64| (g.is_nan() && w.is_nan()) || (g - w).abs() <= tolerance(w);
        for ((name, got), (wname, w)) in self.values.iter().zip(&want.values) {
            assert_eq!(name, wname);
            if got.len() != w.len() {
                bad.push(format!("{name}: {} values != {}", got.len(), w.len()));
            } else if let Some(k) = (0..got.len()).find(|&k| !close(got[k], w[k])) {
                bad.push(format!("{name}[{k}]: {:?} != {:?}", got[k], w[k]));
            }
        }
        for ((name, got), (_, w)) in self.sums.iter().zip(&want.sums) {
            if let Some(s) = (0..N_SUMS).find(|&s| !close(got[s], w[s])) {
                bad.push(format!(
                    "weighted sum {s} of {name}: {:?} != {:?}",
                    got[s], w[s]
                ));
            }
        }
        bad
    }

    /// The fixture text of this section (floats as shortest round-trip
    /// decimals).
    fn write(&self, mode: &str, text: &mut String) {
        let join = |v: &mut dyn Iterator<Item = String>| v.collect::<Vec<_>>().join(" ");
        writeln!(text, "mode {mode}").unwrap();
        writeln!(text, "nan {:#018x}", self.nan).unwrap();
        for (name, v) in &self.exact {
            writeln!(
                text,
                "exact {name} {}",
                join(&mut v.iter().map(i64::to_string))
            )
            .unwrap();
        }
        writeln!(
            text,
            "rows {}",
            join(&mut self.rows.iter().map(usize::to_string))
        )
        .unwrap();
        for (name, v) in &self.values {
            writeln!(
                text,
                "value {name} {}",
                join(&mut v.iter().map(|x| format!("{x:?}")))
            )
            .unwrap();
        }
        for (name, v) in &self.sums {
            writeln!(
                text,
                "sum {name} {}",
                join(&mut v.iter().map(|x| format!("{x:?}")))
            )
            .unwrap();
        }
    }

    /// The sections of a fixture, by mode.
    fn read(text: &str) -> HashMap<String, Pins> {
        let mut out = HashMap::new();
        let mut mode = String::new();
        let mut pins = None::<Pins>;
        let floats =
            |w: std::str::SplitWhitespace| -> Vec<f64> { w.map(|x| x.parse().unwrap()).collect() };
        for line in text
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
        {
            let mut w = line.split_whitespace();
            match w.next().unwrap() {
                "mode" => {
                    if let Some(p) = pins.take() {
                        out.insert(mode.clone(), p);
                    }
                    mode = w.next().unwrap().to_string();
                    pins = Some(Pins {
                        nan: 0,
                        exact: Vec::new(),
                        rows: Vec::new(),
                        values: Vec::new(),
                        sums: Vec::new(),
                    });
                }
                key => {
                    let p = pins.as_mut().unwrap();
                    match key {
                        "nan" => {
                            let h = w.next().unwrap().trim_start_matches("0x");
                            p.nan = u64::from_str_radix(h, 16).unwrap();
                        }
                        "exact" => {
                            let name = w.next().unwrap().to_string();
                            p.exact
                                .push((name, w.map(|x| x.parse().unwrap()).collect()));
                        }
                        "rows" => p.rows = w.map(|x| x.parse().unwrap()).collect(),
                        "value" => {
                            let name = w.next().unwrap().to_string();
                            p.values.push((name, floats(w)));
                        }
                        "sum" => {
                            let name = w.next().unwrap().to_string();
                            p.sums.push((name, floats(w).try_into().unwrap()));
                        }
                        _ => panic!("unknown fixture line: {line}"),
                    }
                }
            }
        }
        if let Some(p) = pins {
            out.insert(mode, p);
        }
        out
    }
}

/// The fixture of case `name`.
fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/golden")
        .join(format!("{name}.txt"))
}

const MODES: [&str; 2] = ["default", "legacy"];

/// Whether exact digests are asserted: ``ASEIS_GOLDEN_EXACT`` is set (not
/// empty, not "0") on linux x86-64, the platform they were made on. Set
/// elsewhere, it is ignored with a note.
fn exact_golden() -> bool {
    let on = std::env::var("ASEIS_GOLDEN_EXACT").is_ok_and(|v| !v.is_empty() && v != "0");
    let platform = cfg!(all(target_os = "linux", target_arch = "x86_64"));
    if on && !platform {
        note("exact check skipped on this platform");
    }
    on && platform
}

/// Write `message` as a note straight to stderr (the test harness
/// captures eprintln! of a test that passes).
fn note(message: &str) {
    let line = format!("note: {message}\n");
    std::io::stderr().write_all(line.as_bytes()).unwrap();
}

const N_EVENTS: usize = 100;

/// A golden case: a model, a configuration and a synthetic data set.
struct Golden {
    name: &'static str,
    model: CrustModel,
    config: Config,
    synth: synth::Synth,
    with_delays: bool,
    trial_source: TrialSource,
}

fn cases() -> Vec<Golden> {
    let plain = |name, model: CrustModel, sp: synth::SynthSpec| Golden {
        name,
        synth: synth::generate(&sp, &model),
        model,
        config: Config::default(),
        with_delays: false,
        trial_source: TrialSource::Terminator,
    };
    let pos = || CrustModel::with_ratio(synth::layered_p(), 1.73);
    let mut cases = vec![
        plain("crh_sal", synth::sal_model(), synth::spec(1, N_EVENTS)),
        {
            let (_, model, sp) = synth::crt(N_EVENTS);
            plain("crt", model, sp)
        },
        plain(
            "crl",
            CrustModel::with_ratio(
                VelocityModel::Gradient(LinearGradient {
                    reference_elevation: 0.9,
                    velocity: 4.5,
                    gradient: 0.08,
                    use_station_elevation: true,
                }),
                1.75,
            ),
            synth::SynthSpec {
                depth: (-0.5, 18.0),
                ..synth::spec(6, N_EVENTS)
            },
        ),
        plain(
            "crv",
            CrustModel::with_ratio(
                VelocityModel::GradientOverHalfspace(GradientOverHalfspace {
                    sea_level_velocity: 5.0,
                    gradient: 0.06,
                    thickness: 12.0,
                    halfspace_velocity: 6.8,
                    reference_elevation: 1.5,
                    use_station_elevation: true,
                }),
                1.75,
            ),
            synth::SynthSpec {
                depth: (-0.8, 18.0),
                elevation: (0.0, 1500.0),
                ..synth::spec(7, N_EVENTS)
            },
        ),
    ];
    // The testone configuration with station delays, outliers and
    // weighting; free, header-trial and fixed depths.
    for (name, seed) in [
        ("crh_pos_delays", 2),
        ("crh_header_trial", 5),
        ("crh_fixed_depth", 3),
    ] {
        let sp = synth::SynthSpec {
            s_fraction: 0.5,
            outliers: 0.05,
            delays: 0.2,
            ..synth::spec(seed, N_EVENTS)
        };
        let mut case = plain(name, pos(), sp);
        case.config = common::testone_config();
        case.with_delays = true;
        for (k, ev) in case.synth.events.iter_mut().enumerate() {
            let depth = ev.depth;
            let z = |dz: f64| ((depth + dz).max(0.5) * 100.0).round() / 100.0;
            match name {
                "crh_header_trial" => {
                    case.trial_source = TrialSource::Header;
                    ev.trial = SynthTrial::Header(
                        ((ev.origin_time + 0.4) * 100.0).round() / 100.0,
                        synth::quantize(ev.latitude + 0.03),
                        synth::quantize(ev.longitude - 0.02),
                        z(3.0),
                    );
                }
                "crh_fixed_depth" => {
                    ev.trial = SynthTrial::Depth('-', z(if k % 2 == 0 { 1.5 } else { -1.0 }));
                }
                _ => {}
            }
        }
        cases.push(case);
    }
    cases
}

/// Digests of the default and the legacy mode of each case, bit for bit.
const GOLDEN: &[(&str, [u64; 2])] = &[
    ("crh_sal", [0x95f6dfe88fd57943, 0x245d7472df0fdab1]),
    ("crt", [0xd5ed3cdaf6f784f7, 0x5a8b639cc04130b9]),
    ("crl", [0x79087ede9b4d3ef9, 0xc6afba1eef0896c6]),
    ("crv", [0xd6eaf7ef2bfefc4b, 0x4eab36fd5bfd6a14]),
    ("crh_pos_delays", [0x8fba92875d4017cb, 0x0eb9bd490c52dffe]),
    ("crh_header_trial", [0xacbe292d0db79a63, 0x2eb0546ee7286d9d]),
    ("crh_fixed_depth", [0x7c2a4e99c7318fd0, 0x446d437570cf5b30]),
];

/// The output of one case and mode, the reference times of its events
/// (see [`float_columns`]) and its pins from the fixture.
struct Run {
    out: Locations,
    reference: Vec<f64>,
    pins: Pins,
}

impl Run {
    /// The mismatches of `out` (a changed copy of `self.out`) against the
    /// pins.
    fn check(&self, out: &Locations) -> Vec<String> {
        Pins::of(out, &self.reference).mismatches(&self.pins)
    }
}

/// The output of every case, default and legacy mode, after checking that
/// one thread gives the same as all threads (bit for bit), with the pins of
/// its fixture. With ``ASEIS_GOLDEN_PRINT`` set the fixtures are written
/// first.
fn run_cases() -> Vec<(&'static str, [Run; 2])> {
    let print = std::env::var_os("ASEIS_GOLDEN_PRINT").is_some();
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    cases()
        .into_iter()
        .map(|case| {
            let inputs = case.synth.inputs(case.with_delays, case.trial_source);
            let data = &inputs.data;
            let reference: Vec<f64> = data
                .event_offsets
                .windows(2)
                .map(|w| data.pick_time[w[0] as usize])
                .collect();
            let outs = [false, true].map(|legacy| {
                let run = || synth::locate_data(&case.config, legacy, &case.model, data);
                let out = run();
                assert_eq!(
                    digest(&one.install(run)),
                    digest(&out),
                    "{} legacy={legacy}: one thread differs from all threads",
                    case.name
                );
                out
            });
            let path = fixture_path(case.name);
            if print {
                let mut text = format!(
                    "# Golden pins of case {} (tests/golden.rs), written by \
                     ASEIS_GOLDEN_PRINT=1.\n",
                    case.name
                );
                for (out, mode) in outs.iter().zip(MODES) {
                    Pins::of(out, &reference).write(mode, &mut text);
                }
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(&path, text).unwrap();
            }
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let mut fixture = Pins::read(&text);
            let runs = outs.map(|out| Run {
                out,
                reference: reference.clone(),
                pins: Pins {
                    nan: 0,
                    exact: Vec::new(),
                    rows: Vec::new(),
                    values: Vec::new(),
                    sums: Vec::new(),
                },
            });
            let runs: [Run; 2] = {
                let mut runs = runs;
                for (r, mode) in runs.iter_mut().zip(MODES) {
                    r.pins = fixture
                        .remove(mode)
                        .unwrap_or_else(|| panic!("{}: no {mode} section", path.display()));
                }
                runs
            };
            (case.name, runs)
        })
        .collect()
}

#[test]
fn outputs_match_golden_results() {
    let results = run_cases();
    if std::env::var_os("ASEIS_GOLDEN_PRINT").is_some() {
        println!("const GOLDEN: &[(&str, [u64; 2])] = &[");
        for (name, [d, l]) in &results {
            println!(
                "    (\"{name}\", [{:#018x}, {:#018x}]),",
                digest(&d.out),
                digest(&l.out)
            );
        }
        println!("];");
    }
    assert_eq!(results.len(), GOLDEN.len());
    let exact = exact_golden();
    for ((name, runs), (golden_name, golden)) in results.iter().zip(GOLDEN) {
        assert_eq!(name, golden_name);
        for (r, mode) in runs.iter().zip(MODES) {
            let bad = r.check(&r.out);
            assert!(bad.is_empty(), "{name} {mode}: {bad:#?}");
            let values = r.pins.values.iter().flat_map(|(_, v)| v);
            let sums = r.pins.sums.iter().flat_map(|(_, v)| v);
            for x in values.chain(sums) {
                assert!(tolerance(*x) < 1e-6, "{name}: a pin of {x} is too loose");
            }
        }
        let digests = runs.each_ref().map(|r| digest(&r.out));
        if digests == *golden {
            continue;
        }
        let message = format!("{name}: exact digest differs");
        assert!(!exact, "{message}: {digests:x?} != {golden:x?}");
        note(&message);
    }
}

/// Every case and mode as (name, mode, run).
fn all_runs<'a>(results: &'a [(&'static str, [Run; 2])]) -> Vec<(String, &'a Run)> {
    results
        .iter()
        .flat_map(|(name, runs)| {
            runs.iter()
                .zip(MODES)
                .map(move |(r, m)| (format!("{name} {m}"), r))
        })
        .collect()
}

/// Asserts that `out` fails the pins of `r`.
fn caught(r: &Run, out: &Locations, what: &str) {
    assert!(!r.check(out).is_empty(), "{what} was not caught");
}

#[test]
fn pins_catch_a_change_of_one_millionth() {
    // A change of 1e-6 in one finite value of each float column (for the
    // pick columns, one sampled and one other row), and of an integer, a
    // letter or a flag, fails the pins in every case and mode.
    let results = run_cases();
    for (name, r) in all_runs(&results) {
        assert!(r.check(&r.out).is_empty());
        let columns = float_columns(&r.out, &r.reference);
        let sampled = sample_rows(r.out.pick_residual.len());
        for (c, column) in columns.iter().enumerate() {
            let finite = |k: &usize| column[*k].is_finite();
            let mut rows: Vec<usize> = (0..column.len()).rev().filter(finite).take(1).collect();
            if c >= EVENT_COLUMNS {
                rows = (0..column.len())
                    .rev()
                    .filter(finite)
                    .filter(|k| sampled.binary_search(k).is_err())
                    .take(1)
                    .chain(sampled.iter().copied().filter(finite).take(1))
                    .collect();
                assert_eq!(rows.len(), 2, "{name}: {}", FLOAT_NAMES[c]);
            }
            for k in rows {
                let mut out = r.out.clone();
                *float_mut(&mut out, c, k) += 1e-6;
                caught(r, &out, &format!("{name}: 1e-6 in {}[{k}]", FLOAT_NAMES[c]));
            }
        }
        let mut out = r.out.clone();
        out.iterations[0] += 1;
        caught(r, &out, &format!("{name}: an iteration count"));
        let mut out = r.out.clone();
        out.quality[0] = if out.quality[0] == b'A' { b'B' } else { b'A' };
        caught(r, &out, &format!("{name}: a quality letter"));
        let mut out = r.out.clone();
        let k = out.pick_skipped.len() - 1;
        out.pick_skipped[k] = !out.pick_skipped[k];
        caught(r, &out, &format!("{name}: a skipped pick"));
        let mut out = r.out.clone();
        let k = out
            .pick_residual
            .iter()
            .rposition(|x| x.is_finite())
            .unwrap();
        out.pick_residual[k] = f64::NAN;
        caught(r, &out, &format!("{name}: a residual turned NaN"));
    }
}

/// Value `k` of float column `c` of `out` ([`FLOAT_NAMES`]).
fn float_mut(out: &mut Locations, c: usize, k: usize) -> &mut f64 {
    match c {
        0 => &mut out.origin_time[k],
        1 => &mut out.latitude[k],
        2 => &mut out.longitude[k],
        3 => &mut out.depth[k],
        4 => &mut out.model_depth[k],
        5 => &mut out.depth_datum[k],
        6 => &mut out.rms[k],
        7 => &mut out.erh[k],
        8 => &mut out.erz[k],
        9 => &mut out.gap[k],
        10 => &mut out.min_distance[k],
        11 => &mut out.trial_depth[k],
        12 => &mut out.error_axis_length.as_slice_mut().unwrap()[k],
        13 => &mut out.error_axis_azimuth.as_slice_mut().unwrap()[k],
        14 => &mut out.error_axis_dip.as_slice_mut().unwrap()[k],
        15 => &mut out.covariance.as_slice_mut().unwrap()[k],
        16 => &mut out.singular_values.as_slice_mut().unwrap()[k],
        17 => &mut out.pick_residual[k],
        18 => &mut out.pick_weight[k],
        19 => &mut out.pick_distance[k],
        20 => &mut out.pick_azimuth[k],
        21 => &mut out.pick_takeoff[k],
        22 => &mut out.pick_travel_time[k],
        23 => &mut out.pick_delay[k],
        24 => &mut out.pick_importance[k],
        _ => unreachable!("{c} is not a float column"),
    }
}

/// `out` with values `i` and `j` of float column `c` swapped.
fn swapped(out: &Locations, c: usize, i: usize, j: usize) -> Locations {
    let mut out = out.clone();
    let (x, y) = (*float_mut(&mut out, c, i), *float_mut(&mut out, c, j));
    *float_mut(&mut out, c, i) = y;
    *float_mut(&mut out, c, j) = x;
    out
}

/// Sum of `column` with weights `1 + k / n` (NaN values left out): the
/// position-weighted pin that a double swap can fool.
fn linear_sum(column: &[f64]) -> f64 {
    let n = column.len() as f64;
    column
        .iter()
        .enumerate()
        .filter(|(_, x)| !x.is_nan())
        .map(|(k, x)| (1.0 + k as f64 / n) * x)
        .sum()
}

/// Rows `(i, j, k, l)` of `column` whose two swaps (i with j, k with l)
/// leave [`linear_sum`] unchanged: `j - i == l - k`, values `a` at `i` and
/// `l` and `b` at `j` and `k` (at least 1e-4 apart, a real change), so
/// the swaps move the sum by
/// `(b - a) / n * (j - i)` and back. None if the column has no such rows.
/// `avoid` rows (the sampled ones) are not used, if possible.
fn cancelling_double_swap(column: &[f64], avoid: &[usize]) -> Option<(usize, usize, usize, usize)> {
    let free = |k: usize| avoid.binary_search(&k).is_err();
    let n = column.len();
    for d in 1..n.min(64) {
        // Pairs (k, k + d) by their values.
        let mut pairs: HashMap<(u64, u64), Vec<usize>> = HashMap::new();
        for k in 0..n - d {
            let (a, b) = (column[k], column[k + d]);
            if a.is_finite() && b.is_finite() && (a - b).abs() >= 1e-4 && free(k) && free(k + d) {
                pairs.entry((a.to_bits(), b.to_bits())).or_default().push(k);
            }
        }
        for (&(a, b), starts) in &pairs {
            let Some(other) = pairs.get(&(b, a)) else {
                continue;
            };
            for &i in starts {
                if let Some(&k) = other.iter().find(|&&k| k.abs_diff(i) > d) {
                    return Some((i, i + d, k, k + d));
                }
            }
        }
    }
    None
}

#[test]
fn pins_catch_reordered_rows() {
    // Values moved between rows fail the pins in every case and mode: the
    // event rows reversed, the pick rows reversed, two values of each
    // column swapped (for the pick columns, two sampled and two other
    // rows), and double swaps that leave a position-weighted sum unchanged.
    let results = run_cases();
    let mut double_swaps = 0;
    for (name, r) in all_runs(&results) {
        let n = r.out.status.len();
        let order: Vec<usize> = (0..n).rev().collect();
        caught(
            r,
            &events_in_order(&r.out, &order),
            &format!("{name}: reversed events"),
        );
        caught(
            r,
            &picks_reversed(&r.out),
            &format!("{name}: reversed picks"),
        );
        let columns = float_columns(&r.out, &r.reference);
        let sampled = sample_rows(r.out.pick_residual.len());
        for (c, column) in columns.iter().enumerate() {
            let rows: Vec<usize> = if c < EVENT_COLUMNS {
                (0..column.len()).collect()
            } else {
                (0..column.len())
                    .filter(|k| sampled.binary_search(k).is_err())
                    .collect()
            };
            let mut sets = vec![rows];
            if c >= EVENT_COLUMNS {
                sets.push(sampled.clone());
            }
            for rows in sets {
                let finite: Vec<usize> = rows
                    .into_iter()
                    .filter(|&k| column[k].is_finite())
                    .collect();
                let Some(&i) = finite.first() else { continue };
                let Some(&j) = finite.iter().rev().find(|&&j| column[j] != column[i]) else {
                    continue;
                };
                let what = format!("{name}: {}[{i}] and [{j}] swapped", FLOAT_NAMES[c]);
                caught(r, &swapped(&r.out, c, i, j), &what);
            }
            let avoid = if c < EVENT_COLUMNS {
                &[][..]
            } else {
                &sampled[..]
            };
            if let Some((i, j, k, l)) = cancelling_double_swap(column, avoid) {
                let out = swapped(&swapped(&r.out, c, i, j), c, k, l);
                let moved = float_columns(&out, &r.reference);
                let (before, after) = (linear_sum(column), linear_sum(&moved[c]));
                assert!(
                    (after - before).abs() <= tolerance(before),
                    "{name}: not a cancelling double swap"
                );
                let what = format!("{name}: {} double swap {i}-{j}, {k}-{l}", FLOAT_NAMES[c]);
                caught(r, &out, &what);
                double_swaps += 1;
            }
        }
    }
    // Columns with repeated values (delays, trial depths, rounded values)
    // have such swaps.
    assert!(double_swaps >= 14, "only {double_swaps} double swaps found");
}

/// `out` with its event rows in `order` (pick rows unchanged).
fn events_in_order(out: &Locations, order: &[usize]) -> Locations {
    let mut new = out.clone();
    let n = order.len();
    macro_rules! rows {
        ($($f:ident),*) => {$(
            new.$f = order.iter().map(|&e| out.$f[e].clone()).collect();
        )*};
    }
    rows!(
        status,
        invalid_pick,
        origin_time,
        latitude,
        longitude,
        depth,
        model_depth,
        depth_datum,
        datum_stations,
        rms,
        erh,
        erz,
        n_weighted,
        n_s_weighted,
        n_valid,
        gap,
        min_distance,
        iterations,
        n_free,
        remark,
        quality,
        stopped_far,
        trial_depth
    );
    macro_rules! blocks {
        ($($f:ident),*) => {$(
            let width = out.$f.len() / n;
            let src = out.$f.as_slice().unwrap();
            let dst = new.$f.as_slice_mut().unwrap();
            for (i, &e) in order.iter().enumerate() {
                dst[i * width..(i + 1) * width].copy_from_slice(&src[e * width..(e + 1) * width]);
            }
        )*};
    }
    blocks!(
        error_axis_length,
        error_axis_azimuth,
        error_axis_dip,
        covariance,
        singular_values
    );
    new
}

/// `out` with its pick rows reversed (event rows unchanged).
fn picks_reversed(out: &Locations) -> Locations {
    let mut new = out.clone();
    macro_rules! reverse {
        ($($f:ident),*) => {$( new.$f.reverse(); )*};
    }
    reverse!(
        pick_residual,
        pick_weight,
        pick_distance,
        pick_azimuth,
        pick_takeoff,
        pick_travel_time,
        pick_delay,
        pick_importance,
        pick_skipped
    );
    new
}
