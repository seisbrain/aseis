//! Golden results: every column of `focal_mechanisms`' output on fixed
//! synthetic data sets: polarities only and with S/P ratios, given rays and
//! takeoff tables, several grid spacings, events with 0, 1 and 8
//! observations, in the default and the legacy mode. The differential tests
//! only bound the results; these pin them.
//!
//! Each case is checked three ways (PORTING.md, "Golden results"):
//!
//! - one thread gives the same as all threads, bit for bit (always);
//! - tolerance pins [`PINS`]: the integer and quality columns exactly and a
//!   position-weighted sum of each float column within [`tolerance`]
//!   (always). The weights make the pins see values that move between rows
//!   as well as values that change;
//! - exact digests [`GOLDEN`] of every column, bit for bit, only when
//!   ``ASEIS_GOLDEN_EXACT`` is on (set, not empty, not ``0``) on linux
//!   x86-64; otherwise a mismatch prints a note, and setting it on another
//!   platform prints that the exact check was skipped. Other math libraries
//!   (or glibc's non-FMA code path) change the last bits of some results.
//!
//! A change meant to keep the results bit for bit (an optimization, a
//! refactoring) is proven to keep them only by a run with
//! ``ASEIS_GOLDEN_EXACT=1`` on linux x86-64; without it the pins prove the
//! results stayed within [`tolerance`].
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

/// Weighted sum of each float column of `out`: value `k` of `n` (NaN
/// values left out) weighs `1 + k / n`. The weights grow along the column,
/// so the sum changes when values move between rows (two events' results
/// swapped, an event's rows reordered), and they are at least 1, so it
/// changes by at least as much as any one value.
fn sums(out: &FocalMechanisms) -> [f64; 16] {
    float_columns(out).map(|c| {
        let n = c.len() as f64;
        c.iter()
            .enumerate()
            .filter(|(_, x)| !x.is_nan())
            .map(|(k, x)| (1.0 + k as f64 / n) * x)
            .sum()
    })
}

/// Absolute tolerance of a pinned weighted sum of value `want`: 1e-9 plus
/// 1e-13 of the value, at most 1.1e-8 for the largest sum. Other math
/// libraries moved the sums by at most 5e-12 (PORTING.md, "Golden
/// results"), and a change of 1e-6 in any one value, or values moved
/// between rows, exceed the tolerance
/// ([`pins_catch_a_change_of_one_millionth`], [`pins_catch_reordered_rows`]).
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
            bad.push(format!("weighted sum of {name}: {got:?} != {want:?}"));
        }
    }
    bad
}

/// Whether exact digests are asserted: ``ASEIS_GOLDEN_EXACT`` is set (not
/// empty, not "0") on linux x86-64, the platform they were made on. Set
/// elsewhere, it is ignored with a note.
fn exact_golden() -> bool {
    let on = std::env::var("ASEIS_GOLDEN_EXACT").is_ok_and(|v| !v.is_empty() && v != "0");
    let platform = cfg!(all(target_os = "linux", target_arch = "x86_64"));
    if on && !platform {
        note(
            "ASEIS_GOLDEN_EXACT is set, but exact digests are only checked on linux \
             x86-64: the exact check was skipped",
        );
    }
    on && platform
}

/// Write `message` as a note straight to stderr (the test harness
/// captures eprintln! of a test that passes).
fn note(message: &str) {
    let line = format!("note: {message}\n");
    std::io::stderr().write_all(line.as_bytes()).unwrap();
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
                    3234.532625,
                    868.3899999999999,
                    3896.943692664792,
                    1796.714123931833,
                    -2212.150786166532,
                    1237.5305255294313,
                    1264.8777808734678,
                    10.261899999999999,
                    3.526048869720132,
                    0.0,
                    18.588801815260183,
                    62037.562470267694,
                    29011.0625,
                    -23244.59375,
                    65240.80749609373,
                    34973.04830468751,
                ],
            },
            Pins {
                discrete: 0x35dd775338eff8d0,
                sums: [
                    3227.125,
                    854.25,
                    4502.012301897541,
                    1632.555403912262,
                    -2324.4049788469883,
                    1181.228475338625,
                    1188.7198976129757,
                    10.249894736842103,
                    3.746236438796777,
                    0.0,
                    18.61735134039974,
                    62037.562470267694,
                    29011.0625,
                    -23244.59375,
                    65240.80749609373,
                    34973.04830468751,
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
                    3005.7665,
                    1603.8175322940974,
                    2917.328883516066,
                    1064.4571382755307,
                    1395.2244646698568,
                    679.1296961035063,
                    683.6268095687843,
                    5.291885187276491,
                    3.0832270003917865,
                    0.0,
                    10.715033126299234,
                    47547.14092693486,
                    15855.489999999998,
                    8904.519999999991,
                    65240.80749609373,
                    36864.82781748117,
                ],
            },
            Pins {
                discrete: 0x08d2ea8677fd427c,
                sums: [
                    2996.0625,
                    1591.6875,
                    3044.405535666208,
                    1171.623829712642,
                    177.90282339724843,
                    785.5835297168633,
                    775.7760691378818,
                    5.644164596273292,
                    4.90679607878776,
                    0.0,
                    6.271083730695529,
                    47547.14092693486,
                    15855.489999999998,
                    8904.519999999991,
                    65240.80749609373,
                    36864.82781748117,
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
                    1222.87,
                    211.6853333333333,
                    1872.773357105276,
                    658.5238647210172,
                    -728.6654560651752,
                    629.8391245835173,
                    638.0889543410505,
                    1.9172348008385744,
                    2.834493171037397,
                    0.0,
                    7.662600569246743,
                    19675.266568627452,
                    3246.425,
                    -1236.525,
                    2414.0236666666665,
                    1390.6656666666668,
                ],
            },
            Pins {
                discrete: 0x302a269f5f9d7938,
                sums: [
                    1221.6666666666665,
                    209.33333333333331,
                    1439.9126328863774,
                    394.249253477161,
                    -89.61466606717767,
                    463.20723278990334,
                    473.6698355120624,
                    1.6664835779175404,
                    2.1125684750435743,
                    0.0,
                    6.198712520742589,
                    19675.266568627452,
                    3246.425,
                    -1236.525,
                    2414.0236666666665,
                    1390.6656666666668,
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
                    1996.5054545454545,
                    606.054090909091,
                    6267.692933294085,
                    1815.2445513698117,
                    -961.8022090469856,
                    1376.427017601651,
                    1394.5828500734897,
                    10.44942857142857,
                    6.4198637460361905,
                    12.254098785414074,
                    18.854312947817355,
                    98527.84656860758,
                    32520.458333333343,
                    -5887.138888888883,
                    46204.41103550294,
                    22672.07228994083,
                ],
            },
            Pins {
                discrete: 0xa10c067ec23b32c8,
                sums: [
                    1989.7272727272727,
                    596.090909090909,
                    7562.618485599109,
                    2193.672668782508,
                    -1419.583792473416,
                    1742.9912788120255,
                    1757.6789209370622,
                    11.27856,
                    7.599127080372913,
                    21.10638472043627,
                    22.45812049016529,
                    98527.84656860758,
                    32520.458333333343,
                    -5887.138888888883,
                    46204.41103550294,
                    22672.07228994083,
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
                    2142.938272727273,
                    1046.315293885758,
                    7228.104653742239,
                    1839.9990225368851,
                    -772.236816304257,
                    1804.7329322526623,
                    1754.9021635625109,
                    8.858587875076548,
                    10.458131126495188,
                    14.738390027229773,
                    19.660486723936714,
                    75376.89474921682,
                    21929.425000000003,
                    -5000.253571428573,
                    46204.41103550294,
                    24426.749956393345,
                ],
            },
            Pins {
                discrete: 0xe1a53f0ac41a88e9,
                sums: [
                    2136.7272727272725,
                    1038.0,
                    6439.229454147809,
                    1722.5946230574712,
                    -921.0295079376465,
                    1709.851559133123,
                    1648.3518062279045,
                    8.685572343149808,
                    9.725854445864455,
                    29.339158711088047,
                    10.520070497075766,
                    75376.89474921682,
                    21929.425000000003,
                    -5000.253571428573,
                    46204.41103550294,
                    24426.749956393345,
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
                    945.82,
                    250.8093333333333,
                    1349.993709696842,
                    602.7176543081052,
                    350.25895378028326,
                    602.4951087820172,
                    607.7528770848418,
                    1.2812343076919612,
                    1.9539770985030582,
                    6.619718760461863,
                    6.261876483558478,
                    19238.25,
                    1993.7500000000002,
                    -3030.25,
                    2525.514222222222,
                    990.0583333333332,
                ],
            },
            Pins {
                discrete: 0x9dc368e606107c4e,
                sums: [
                    945.0,
                    248.0,
                    2010.0255222006035,
                    632.0381587438192,
                    362.5977244754698,
                    699.0358408303572,
                    695.0584371771499,
                    1.6060729654324488,
                    1.747380995706449,
                    11.9307120097536,
                    6.463094183262877,
                    19238.25,
                    1993.7500000000002,
                    -3030.25,
                    2525.514222222222,
                    990.0583333333332,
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
            "{name}: exact digests {digests:x?} differ from {golden:x?} (not checked \
             without ASEIS_GOLDEN_EXACT; see the module documentation)"
        );
        assert!(!exact, "{message}");
        note(&message);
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

#[test]
fn pins_catch_reordered_rows() {
    // Values moved between rows, with every column's values unchanged as a
    // set, fail the pins in every case and mode.
    for (name, outs) in run_cases() {
        let pins = &PINS.iter().find(|(n, _)| *n == name).unwrap().1;
        for (out, pins) in outs.iter().zip(pins) {
            // Each event's acceptable mechanisms in reverse order.
            let mut changed = out.clone();
            for col in [
                &mut changed.acceptable_strike,
                &mut changed.acceptable_dip,
                &mut changed.acceptable_rake,
            ] {
                let ev = &out.acceptable_event;
                let mut start = 0;
                while start < ev.len() {
                    let end = start + ev[start..].iter().take_while(|&&e| e == ev[start]).count();
                    col[start..end].reverse();
                    start = end;
                }
            }
            if changed != *out {
                let bad = check_pins(&changed, pins);
                assert_eq!(bad.len(), 3, "{name}: {bad:?}");
            }
            // The strikes of the first solutions of two events swapped.
            let firsts: Vec<usize> = (0..out.solution_event.len())
                .filter(|&k| k == 0 || out.solution_event[k] != out.solution_event[k - 1])
                .collect();
            if let [a, .., b] = firsts[..] {
                let mut changed = out.clone();
                changed.strike.swap(a, b);
                assert_ne!(changed.strike, out.strike, "{name}");
                let bad = check_pins(&changed, pins);
                assert_eq!(bad.len(), 1, "{name}: {bad:?}");
            }
        }
    }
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
