//! Golden results: every column of `focal_mechanisms`' output on fixed
//! synthetic data sets: polarities only and with S/P ratios, given rays and
//! takeoff tables, several grid spacings, events with 0, 1 and 8
//! observations, in the default and the legacy mode. They pin the
//! arithmetic, so a change meant to keep the results (an optimization, a
//! refactoring) is checked to keep them, while the differential tests only
//! bound the results.
//!
//! Each case is checked three ways (PORTING.md, "Golden results"):
//!
//! - one thread gives the same as all threads, bit for bit (always);
//! - tolerance pins [`PINS`]: the integer and quality columns exactly and
//!   the sum of each float column within [`tolerance`] (always);
//! - exact digests [`GOLDEN`] of every column, bit for bit, only when
//!   ``ASEIS_GOLDEN_EXACT`` is on (set, not empty, not ``0``) on linux
//!   x86-64; otherwise a mismatch prints a note. Other math libraries (or
//!   glibc's non-FMA code path) change the last bits of some results.
//!
//! A change meant to alter results must update both tables: run
//!
//! ```text
//! ASEIS_GOLDEN_PRINT=1 cargo test -p aseis-hash --test golden -- --nocapture
//! ```
//!
//! and replace [`GOLDEN`] and [`PINS`] with the printed tables, stating in
//! the change why the results moved. The digests were generated from the
//! crate before the fit kernels (commit fdbfd96, with this file copied into
//! its `tests/`) and have not changed since. Run with
//! `ASEIS_HASH_KERNEL=baseline` as well to cover the baseline build of the
//! kernels on an AVX2 machine.

mod common;

use std::io::Write;

use aseis_hash::{FocalMechanisms, HashParams, TakeoffTable};
use common::{Event, Flat, Obs, model_paths, synthetic_amp, synthetic_given, tables};

/// FNV-1a, a fixed hash with no dependency.
struct Fnv(u64);

impl Fnv {
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0 ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn f64s(&mut self, v: &[f64]) {
        for x in v {
            self.bytes(&x.to_bits().to_le_bytes());
        }
    }
    fn i64s(&mut self, v: &[i64]) {
        for x in v {
            self.bytes(&x.to_le_bytes());
        }
    }
}

/// The integer and text columns of `out` (the discrete results).
fn discrete_columns(out: &FocalMechanisms) -> [&[i64]; 11] {
    [
        &out.failure,
        &out.n_polarities,
        &out.n_sp_ratios,
        &out.n_acceptable,
        &out.n_depth_above_table,
        &out.n_depth_below_table,
        &out.invalid_observation,
        &out.solution_event,
        &out.acceptable_event,
        &out.used_event,
        &out.used_observation,
    ]
}

/// Names of [`float_columns`], in order.
const FLOAT_NAMES: [&str; 16] = [
    "azimuthal_gap",
    "takeoff_gap",
    "strike",
    "dip",
    "rake",
    "fault_plane_uncertainty",
    "aux_plane_uncertainty",
    "probability",
    "misfit_fraction",
    "sp_misfit",
    "station_distribution_ratio",
    "acceptable_strike",
    "acceptable_dip",
    "acceptable_rake",
    "used_azimuth",
    "used_takeoff",
];

/// The floating-point columns of `out`, named by [`FLOAT_NAMES`].
fn float_columns(out: &FocalMechanisms) -> [&[f64]; 16] {
    [
        &out.azimuthal_gap,
        &out.takeoff_gap,
        &out.strike,
        &out.dip,
        &out.rake,
        &out.fault_plane_uncertainty,
        &out.aux_plane_uncertainty,
        &out.probability,
        &out.misfit_fraction,
        &out.sp_misfit,
        &out.station_distribution_ratio,
        &out.acceptable_strike,
        &out.acceptable_dip,
        &out.acceptable_rake,
        &out.used_azimuth,
        &out.used_takeoff,
    ]
}

/// Digest of every column of `out`, bit for bit.
fn digest(out: &FocalMechanisms) -> u64 {
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    for c in discrete_columns(out) {
        h.i64s(c);
    }
    for c in float_columns(out) {
        h.f64s(c);
    }
    h.bytes(&out.quality);
    h.bytes(&out.solution_quality);
    h.0
}

/// Digest of the integer and text columns of `out` and of where its float
/// columns are NaN (their lengths fix the lengths of the float columns).
fn discrete_digest(out: &FocalMechanisms) -> u64 {
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    for c in discrete_columns(out) {
        h.i64s(c);
        h.bytes(&(c.len() as u64).to_le_bytes());
    }
    for c in float_columns(out) {
        let nan: Vec<u8> = c.iter().map(|x| u8::from(x.is_nan())).collect();
        h.bytes(&nan);
    }
    h.bytes(&out.quality);
    h.bytes(&out.solution_quality);
    h.0
}

/// Sum of the values of each float column of `out` that are not NaN.
fn sums(out: &FocalMechanisms) -> [f64; 16] {
    float_columns(out).map(|c| c.iter().filter(|x| !x.is_nan()).sum())
}

/// Absolute tolerance of a pinned column sum of value `want`: 1e-9 plus
/// 1e-13 of the value, at most 7.4e-9 for the largest sum (63774). Other
/// math libraries moved the sums by at most 3.6e-12 (4.2e-15 relative;
/// PORTING.md, "Golden results"), and a change of 1e-6 in any one value
/// exceeds the tolerance ([`pins_catch_a_change_of_one_millionth`]).
fn tolerance(want: f64) -> f64 {
    1e-9 + 1e-13 * want.abs()
}

/// The mismatches of `out` against its pins, as messages (none: it
/// matches).
fn check_pins(out: &FocalMechanisms, pins: &Pins) -> Vec<String> {
    let mut bad = Vec::new();
    let discrete = discrete_digest(out);
    if discrete != pins.discrete {
        bad.push(format!(
            "integer and quality columns: {discrete:#018x} != {:#018x}",
            pins.discrete
        ));
    }
    for ((name, got), want) in FLOAT_NAMES.iter().zip(sums(out)).zip(pins.sums) {
        let off = (got - want).abs();
        if off.is_nan() || off > tolerance(want) {
            bad.push(format!("sum of {name}: {got:?} != {want:?}"));
        }
    }
    bad
}

/// Whether exact digests are asserted: ``ASEIS_GOLDEN_EXACT`` is set (not
/// empty, not "0") on linux x86-64, the platform they were made on.
fn exact_golden() -> bool {
    let on = std::env::var("ASEIS_GOLDEN_EXACT").is_ok_and(|v| !v.is_empty() && v != "0");
    on && cfg!(all(target_os = "linux", target_arch = "x86_64"))
}

/// How a case gets its rays.
#[derive(Clone, Copy)]
enum Rays {
    Given,
    /// Takeoff tables of the first two vendored models.
    Tables,
}

/// A golden case: events, the ray source and the parameters.
struct Golden {
    name: &'static str,
    events: Vec<Event>,
    rays: Rays,
    params: HashParams,
}

/// Events with 0, 1 and 8 observations, the first few of ``template``.
fn small_events(template: &Event) -> Vec<Event> {
    [0, 1, 8]
        .map(|n| Event::new(8.0, 2.0, template.obs[..n].to_vec()))
        .into()
}

fn cases() -> Vec<Golden> {
    let base = HashParams {
        n_trials: 8,
        max_output: 40,
        seed: 17,
        ..HashParams::default()
    };
    let (mut given, _) = synthetic_given(11, 12, (8, 30), 0.1, 0.3, (5.0, 5.0));
    let (mut amp, _) = synthetic_amp(12, 8, 12, 8, 0.1, 0.2);
    let small_pol = small_events(&given[0]);
    let small_amp = {
        // Ratios first, so the 1-observation event is an S/P ratio.
        let mut e = amp[0].clone();
        e.obs.rotate_right(4);
        small_events(&e)
    };
    given.extend(small_pol.iter().cloned());
    amp.extend(small_amp.iter().cloned());
    // An event whose rays lie on the axes: products are exactly zero.
    let axes: Vec<Obs> = (0..12)
        .map(|k| {
            let pol = if k % 3 == 0 { -1 } else { 1 };
            Obs::new(
                90.0 * (k % 4) as f64,
                [0.0, 90.0, 180.0][k % 3],
                0.0,
                0.0,
                30.0,
                pol,
                0,
                0.0,
            )
        })
        .collect();
    given.push(Event::new(10.0, 1.0, axes));
    let open = HashParams {
        min_observations: 1,
        max_azimuthal_gap: 360.0,
        max_takeoff_gap: 180.0,
        ..base.clone()
    };
    vec![
        Golden {
            name: "polarity_5",
            events: given.clone(),
            rays: Rays::Given,
            params: base.clone(),
        },
        Golden {
            name: "polarity_7_tables",
            events: given.clone(),
            rays: Rays::Tables,
            params: HashParams {
                grid_spacing: 7.0,
                ..base.clone()
            },
        },
        Golden {
            name: "polarity_13_small",
            events: small_pol,
            rays: Rays::Given,
            params: HashParams {
                grid_spacing: 13.0,
                ..open.clone()
            },
        },
        Golden {
            name: "amplitude_5",
            events: amp.clone(),
            rays: Rays::Given,
            params: HashParams {
                use_sp_ratios: true,
                ..base.clone()
            },
        },
        Golden {
            name: "amplitude_7_tables",
            events: amp,
            rays: Rays::Tables,
            params: HashParams {
                use_sp_ratios: true,
                grid_spacing: 7.0,
                ..base.clone()
            },
        },
        Golden {
            name: "amplitude_20_small",
            events: small_amp,
            rays: Rays::Given,
            params: HashParams {
                use_sp_ratios: true,
                grid_spacing: 20.0,
                ..open.clone()
            },
        },
    ]
}

/// Digests of the default and the legacy mode of each case, bit for bit.
const GOLDEN: &[(&str, [u64; 2])] = &[
    ("polarity_5", [0xf3ca1237d3c369aa, 0x033f57508c88a4e8]),
    (
        "polarity_7_tables",
        [0x3254b2ae32bb5ba8, 0xbce80cd8ff849f4d],
    ),
    (
        "polarity_13_small",
        [0x279bf6bb03fb7545, 0x597f024a2f6ffdc6],
    ),
    ("amplitude_5", [0xc46b5f68d78a1cf8, 0x05b0575591101428]),
    (
        "amplitude_7_tables",
        [0xff16967630b1eb49, 0x5a967a0b92f4dc30],
    ),
    (
        "amplitude_20_small",
        [0x31de94fa928bfdf1, 0x658a07a681377872],
    ),
];

/// Tolerance pins of one case and mode: the digest of the integer and
/// quality columns, and the sum of each float column ([`FLOAT_NAMES`]).
struct Pins {
    discrete: u64,
    sums: [f64; 16],
}

/// Pins of the default and the legacy mode of each case.
const PINS: &[(&str, [Pins; 2])] = &[
    (
        "polarity_5",
        [
            Pins {
                discrete: 0x30a3d74a103a628d,
                sums: [
                    2036.175,
                    546.7869999999999,
                    2550.4624152329984,
                    1237.7115352663295,
                    -1393.2947502646462,
                    837.3899640344054,
                    852.9937633746106,
                    7.088000000000002,
                    2.5257385772848484,
                    0.0,
                    12.724384241333635,
                    41875.80046458791,
                    19289.999999999996,
                    -12615.0,
                    43950.745999999985,
                    23207.088999999996,
                ],
            },
            Pins {
                discrete: 0x35dd775338eff8d0,
                sums: [
                    2031.0,
                    537.0,
                    3031.0681883523052,
                    1135.2383802601676,
                    -1464.9861034230785,
                    796.8908322254973,
                    797.930699024709,
                    7.166,
                    2.734742150164278,
                    0.0,
                    12.453266988710826,
                    41875.80046458791,
                    19289.999999999996,
                    -12615.0,
                    43950.745999999985,
                    23207.088999999996,
                ],
            },
        ],
    ),
    (
        "polarity_7_tables",
        [
            Pins {
                discrete: 0xda2f0d66dd4ad5f2,
                sums: [
                    1898.589,
                    1075.0489979215968,
                    2041.5701767096384,
                    721.9108389333867,
                    937.4926129333617,
                    471.7441701732719,
                    462.85228486100334,
                    3.711424430641822,
                    2.2178638345785435,
                    0.0,
                    7.413564778059592,
                    32776.63586305343,
                    10233.999999999998,
                    8287.0,
                    43950.745999999985,
                    24564.171980071595,
                ],
            },
            Pins {
                discrete: 0x08d2ea8677fd427c,
                sums: [
                    1892.0,
                    1067.0,
                    2165.972982226448,
                    798.4273036813288,
                    182.70392993924364,
                    538.9007159188482,
                    521.6195753166322,
                    4.004057971014492,
                    3.4831677058515926,
                    0.0,
                    4.29590989783707,
                    32776.63586305343,
                    10233.999999999998,
                    8287.0,
                    43950.745999999985,
                    24564.171980071595,
                ],
            },
        ],
    ),
    (
        "polarity_13_small",
        [
            Pins {
                discrete: 0xe019e060161d9c2f,
                sums: [
                    949.722,
                    175.59799999999998,
                    1346.4476776888118,
                    428.08035427922266,
                    -670.5244751833905,
                    445.34791206801447,
                    452.2002993890092,
                    1.2982851153039832,
                    2.200864902974274,
                    0.0,
                    5.194034695735052,
                    13210.357219251337,
                    2431.0,
                    -255.00000000000006,
                    1555.9589999999998,
                    975.3399999999999,
                ],
            },
            Pins {
                discrete: 0x302a269f5f9d7938,
                sums: [
                    949.0,
                    174.0,
                    1011.3151735852452,
                    267.591411016307,
                    -65.26587407768454,
                    332.26000301793874,
                    340.32142342180356,
                    1.1308134171907755,
                    1.5643320982707867,
                    0.0,
                    4.486385241509462,
                    13210.357219251337,
                    2431.0,
                    -255.00000000000006,
                    1555.9589999999998,
                    975.3399999999999,
                ],
            },
        ],
    ),
    (
        "amplitude_5",
        [
            Pins {
                discrete: 0x334d077d457ada4e,
                sums: [
                    1241.725,
                    387.807,
                    4111.508507936048,
                    1214.1786098741868,
                    -466.3203089570104,
                    909.6291001011953,
                    924.3994883502507,
                    7.573999999999999,
                    4.1270026809010725,
                    8.019621113199923,
                    12.767492624300635,
                    63774.06104459269,
                    21800.0,
                    -1205.0,
                    30931.91500000001,
                    15104.610999999997,
                ],
            },
            Pins {
                discrete: 0xa10c067ec23b32c8,
                sums: [
                    1237.0,
                    381.0,
                    4881.033947143576,
                    1465.7680121272333,
                    -828.0701808553165,
                    1152.3436709240534,
                    1165.0541417771954,
                    8.136000000000001,
                    4.998868966511362,
                    14.171436259959982,
                    15.244150902860083,
                    63774.06104459269,
                    21800.0,
                    -1205.0,
                    30931.91500000001,
                    15104.610999999997,
                ],
            },
        ],
    ),
    (
        "amplitude_7_tables",
        [
            Pins {
                discrete: 0x103623a8a2681f59,
                sums: [
                    1324.577,
                    696.579883439254,
                    4784.841611319776,
                    1238.063712755451,
                    -682.7040228847442,
                    1215.4902254429778,
                    1187.1457712706176,
                    5.975464788732394,
                    7.046746982643158,
                    9.763374230501048,
                    13.446593771205139,
                    51485.42308441697,
                    14896.0,
                    -3525.0,
                    30931.91500000001,
                    16321.947442509085,
                ],
            },
            Pins {
                discrete: 0xe1a53f0ac41a88e9,
                sums: [
                    1320.0,
                    691.0,
                    4284.205096627765,
                    1162.9055519520332,
                    -796.790208863336,
                    1149.9760411736638,
                    1116.0197173129575,
                    5.893464788732394,
                    6.701624498761748,
                    19.92847543110503,
                    7.103852549787958,
                    51485.42308441697,
                    14896.0,
                    -3525.0,
                    30931.91500000001,
                    16321.947442509085,
                ],
            },
        ],
    ),
    (
        "amplitude_20_small",
        [
            Pins {
                discrete: 0xccb7451f2b8d7969,
                sums: [
                    783.492,
                    202.858,
                    954.0388690317795,
                    393.55863051924666,
                    91.57586199539355,
                    421.6500806052283,
                    424.7728113645304,
                    0.8985514099714695,
                    1.2042719558562451,
                    4.920419758439591,
                    4.405686211068376,
                    12820.0,
                    1280.0000000000002,
                    -2380.0,
                    1787.1059999999998,
                    692.612,
                ],
            },
            Pins {
                discrete: 0x9dc368e606107c4e,
                sums: [
                    783.0,
                    201.0,
                    1436.490358720673,
                    435.45004274612074,
                    262.13339555448704,
                    487.08534993181377,
                    484.64749148239247,
                    1.093228353903627,
                    0.9923673761115269,
                    8.827342630505155,
                    4.444485902805656,
                    12820.0,
                    1280.0000000000002,
                    -2380.0,
                    1787.1059999999998,
                    692.612,
                ],
            },
        ],
    ),
];

/// The output of every case, default and legacy mode, after checking that
/// one thread gives the same as all threads (bit for bit).
fn run_cases() -> Vec<(&'static str, [FocalMechanisms; 2])> {
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let models: Vec<TakeoffTable> = tables(&model_paths()[..2]);
    let models: Vec<&TakeoffTable> = models.iter().collect();
    cases()
        .into_iter()
        .map(|case| {
            let flat = Flat::new(&case.events);
            let outs = [false, true].map(|legacy| {
                let p = HashParams {
                    legacy_hash_v12: legacy,
                    ..case.params.clone()
                };
                let run = || {
                    let rays = match case.rays {
                        Rays::Given => flat.given(),
                        Rays::Tables => flat.tables(&models),
                    };
                    aseis_hash::focal_mechanisms(&flat.observations(), &flat.events(), &rays, &p)
                        .unwrap()
                };
                let out = run();
                assert!(!out.strike.is_empty(), "{}: no mechanisms", case.name);
                assert_eq!(
                    digest(&one.install(run)),
                    digest(&out),
                    "{} legacy={legacy}: one thread differs from all threads",
                    case.name
                );
                out
            });
            (case.name, outs)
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
                digest(d),
                digest(l)
            );
        }
        println!("];");
        println!("const PINS: &[(&str, [Pins; 2])] = &[");
        for (name, outs) in &results {
            println!("    (\"{name}\", [");
            for out in outs {
                println!(
                    "        Pins {{ discrete: {:#018x}, sums: {:?} }},",
                    discrete_digest(out),
                    sums(out)
                );
            }
            println!("    ]),");
        }
        println!("];");
    }
    assert_eq!(results.len(), GOLDEN.len());
    assert_eq!(results.len(), PINS.len());
    let exact = exact_golden();
    for (((name, outs), (golden_name, golden)), (pin_name, pins)) in
        results.iter().zip(GOLDEN).zip(PINS)
    {
        assert_eq!((name, name), (golden_name, pin_name));
        for (k, (out, pins)) in outs.iter().zip(pins).enumerate() {
            let bad = check_pins(out, pins);
            assert!(bad.is_empty(), "{name} legacy={}: {bad:#?}", k == 1);
        }
        let digests = outs.each_ref().map(digest);
        if digests == *golden {
            continue;
        }
        let message = format!(
            "{name}: digests {digests:x?} differ from {golden:x?}; the results moved \
             within the pinned tolerances (see the module documentation)"
        );
        assert!(!exact, "{message}");
        // Straight to stderr: the test harness captures eprintln! of a test
        // that passes.
        writeln!(std::io::stderr(), "note: {message}").unwrap();
    }
}

#[test]
fn pins_catch_a_change_of_one_millionth() {
    // A change of 1e-6 in any one value of any float column, and of any
    // integer or quality value, fails the pins.
    let results = run_cases();
    // The amplitude case has finite values in every column.
    let (name, [out, _]) = &results[3];
    assert_eq!(*name, "amplitude_5");
    let pins = &PINS[3].1[0];
    assert!(check_pins(out, pins).is_empty());
    for column in 0..FLOAT_NAMES.len() {
        let mut changed = out.clone();
        let mut cols = float_columns_mut(&mut changed);
        let c = &mut cols[column];
        let k = c.iter().rposition(|x| x.is_finite());
        let k = k.unwrap_or_else(|| panic!("{}: no finite value", FLOAT_NAMES[column]));
        c[k] += 1e-6;
        let bad = check_pins(&changed, pins);
        assert_eq!(bad.len(), 1, "{}: {bad:?}", FLOAT_NAMES[column]);
    }
    let mut changed = out.clone();
    changed.n_acceptable[0] += 1;
    assert_eq!(check_pins(&changed, pins).len(), 1);
    let mut changed = out.clone();
    changed.solution_quality[0] ^= 1;
    assert_eq!(check_pins(&changed, pins).len(), 1);
}

/// [`float_columns`], mutable.
fn float_columns_mut(out: &mut FocalMechanisms) -> [&mut Vec<f64>; 16] {
    [
        &mut out.azimuthal_gap,
        &mut out.takeoff_gap,
        &mut out.strike,
        &mut out.dip,
        &mut out.rake,
        &mut out.fault_plane_uncertainty,
        &mut out.aux_plane_uncertainty,
        &mut out.probability,
        &mut out.misfit_fraction,
        &mut out.sp_misfit,
        &mut out.station_distribution_ratio,
        &mut out.acceptable_strike,
        &mut out.acceptable_dip,
        &mut out.acceptable_rake,
        &mut out.used_azimuth,
        &mut out.used_takeoff,
    ]
}
