//! Golden digests: every output column of `locate`, bit for bit, on fixed
//! synthetic data sets with each model type, in the default and the legacy
//! mode, with one thread and with all threads. They pin the arithmetic, so
//! that a change meant to keep the results (an optimization, a refactoring)
//! is proven to, while the differential tests only bound the results.
//!
//! A change meant to alter results must update the digests: run
//!
//! ```text
//! ASEIS_GOLDEN_PRINT=1 cargo test -p aseis-hypoinverse --test golden -- --nocapture
//! ```
//!
//! and replace [`GOLDEN`] with the printed table, stating in the change why
//! the results moved. The digests were generated from the crate before the
//! kernel optimizations (commit 0893d745) and have not changed since.

mod common;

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

/// Digest of every column of `out`.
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

/// Digests of the default and the legacy mode of each case.
const GOLDEN: &[(&str, [u64; 2])] = &[
    ("crh_sal", [0x95f6dfe88fd57943, 0x245d7472df0fdab1]),
    ("crt", [0xd5ed3cdaf6f784f7, 0x5a8b639cc04130b9]),
    ("crl", [0x79087ede9b4d3ef9, 0xc6afba1eef0896c6]),
    ("crv", [0xd6eaf7ef2bfefc4b, 0x4eab36fd5bfd6a14]),
    ("crh_pos_delays", [0x8fba92875d4017cb, 0x0eb9bd490c52dffe]),
    ("crh_header_trial", [0xacbe292d0db79a63, 0x2eb0546ee7286d9d]),
    ("crh_fixed_depth", [0x7c2a4e99c7318fd0, 0x446d437570cf5b30]),
];

#[test]
fn outputs_match_golden_digests() {
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let mut table = Vec::new();
    for case in cases() {
        let inputs = case.synth.inputs(case.with_delays, case.trial_source);
        let digests = [false, true].map(|legacy| {
            let run = || synth::locate_data(&case.config, legacy, &case.model, &inputs.data);
            let all = digest(&run());
            assert_eq!(
                digest(&one.install(run)),
                all,
                "{} legacy={legacy}: one thread differs from all threads",
                case.name
            );
            all
        });
        table.push((case.name, digests));
    }
    if std::env::var_os("ASEIS_GOLDEN_PRINT").is_some() {
        println!("const GOLDEN: &[(&str, [u64; 2])] = &[");
        for (name, [d, l]) in &table {
            println!("    (\"{name}\", [{d:#018x}, {l:#018x}]),");
        }
        println!("];");
    }
    assert_eq!(table.len(), GOLDEN.len());
    for ((name, digests), (golden_name, golden)) in table.iter().zip(GOLDEN) {
        assert_eq!(name, golden_name);
        assert_eq!(
            digests, golden,
            "{name}: the results changed (see the module documentation)"
        );
    }
}
