//! Golden digests: every column of `focal_mechanisms`' output, bit for bit,
//! on fixed synthetic data sets: polarities only and with S/P ratios, given
//! rays and takeoff tables, several grid spacings, events with 0, 1 and 8
//! observations, in the default and the legacy mode, with one thread and
//! with all threads. They pin the arithmetic, so a change meant to keep the
//! results (an optimization, a refactoring) is checked to keep them, while
//! the differential tests only bound the results.
//!
//! A change meant to alter results must update the digests: run
//!
//! ```text
//! ASEIS_GOLDEN_PRINT=1 cargo test -p aseis-hash --test golden -- --nocapture
//! ```
//!
//! and replace [`GOLDEN`] with the printed table, stating in the change why
//! the results moved. The digests were generated from the crate before the
//! fit kernels (commit fdbfd96, with this file copied into its `tests/`)
//! and have not changed since. Run with `ASEIS_HASH_KERNEL=baseline` as
//! well to cover the baseline build of the kernels on an AVX2 machine.

mod common;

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

/// Digest of every column of `out`.
fn digest(out: &FocalMechanisms) -> u64 {
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    for c in [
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
    ] {
        h.i64s(c);
    }
    for c in [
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
    ] {
        h.f64s(c);
    }
    h.bytes(&out.quality);
    h.bytes(&out.solution_quality);
    h.0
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

/// Digests of the default and the legacy mode of each case.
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

#[test]
fn outputs_match_golden_digests() {
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let models: Vec<TakeoffTable> = tables(&model_paths()[..2]);
    let models: Vec<&TakeoffTable> = models.iter().collect();
    let mut table = Vec::new();
    for case in cases() {
        let flat = Flat::new(&case.events);
        let digests = [false, true].map(|legacy| {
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
            let all = digest(&out);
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
