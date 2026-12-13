//! Differential tests against the original Hypoinverse (`hyp2000`) on
//! synthetic data. The Rust runs are always checked against the synthetic
//! truth; the comparison with the original needs `ASEIS_BIN_DIR` and is
//! skipped without it (a failure with `ASEIS_REQUIRE_REFERENCE=1`).

mod common;

use aseis_core::rng::Rng;
use aseis_hypoinverse::formats::{TrialSource, read_crh, read_crt};
use aseis_hypoinverse::{
    Config, CrustModel, GradientOverHalfspace, LinearGradient, Status, VelocityModel,
    distance_azimuth,
};
use common::synth::{self, Case, SynthSpec, Tolerance};

fn spec(seed: u64) -> SynthSpec {
    SynthSpec {
        seed,
        n_stations: 25,
        n_events: 30,
        radius: 50.0,
        depth: (1.0, 20.0),
        elevation: (0.0, 1200.0),
        s_fraction: 0.4,
        outliers: 0.03,
        delays: 0.0,
    }
}

/// Limits of one differential case.
struct Limits {
    /// Tolerances of the default and the legacy mode.
    tol: Tolerance,
    legacy_tol: Tolerance,
    /// Most events that may take a different discrete decision (see
    /// `synth::diverged_within`) in the default and the legacy mode.
    diverged: usize,
    legacy_diverged: usize,
    /// Fewest events both programs must locate.
    compared: usize,
    /// Events (1-based) of the default and the legacy mode outside both
    /// bounds whose cause is explained in PORTING.md. They must fail the
    /// bounds (so the list stays current) and count as diverged.
    explained: [&'static [usize]; 2],
    /// Largest distance (km) of a Rust epicenter from the synthetic truth.
    truth_km: f64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            tol: Tolerance::default(),
            legacy_tol: Tolerance::legacy(),
            diverged: 5,
            legacy_diverged: 3,
            compared: 28,
            explained: [&[], &[]],
            truth_km: 3.0,
        }
    }
}

/// Events of the large cases, enough to meet the rare discrete
/// divergences that 30 events do not show.
const LARGE: usize = 10_000;

impl Limits {
    /// Limits of a large case. Up to 2.2 % of the events of the large cases
    /// take another discrete decision (the most, 218 and 201 of 10,000, in
    /// `catalog_trial_layered_large`); the caps allow 2.5 %.
    fn large() -> Self {
        Self {
            diverged: LARGE / 40,
            legacy_diverged: LARGE / 40,
            compared: LARGE - LARGE / 100,
            ..Self::default()
        }
    }
}

/// Rust against the synthetic truth: every event is located, and the
/// epicenters are within `truth_km` (the picks have 0.02-0.08 s errors
/// and outliers).
fn check_truth(case: &Case, run: &synth::CaseRun, limits: &Limits) {
    for out in [&run.rust, &run.legacy] {
        assert_eq!(out.len(), case.synth.events.len());
        for (e, ev) in case.synth.events.iter().enumerate() {
            let loc = out.event(e);
            assert_eq!(loc.status, Status::Located, "{} event {}", case.name, e + 1);
            let (km, _) = distance_azimuth(loc.latitude, loc.longitude, ev.latitude, ev.longitude);
            assert!(
                km <= limits.truth_km.max(3.0 * loc.erh),
                "{} event {}: {km:.2} km from the truth",
                case.name,
                e + 1
            );
        }
    }
}

/// Run a case, check it against the truth and compare both Rust modes with
/// Hypoinverse. All events but at most `diverged` must agree within the
/// tolerances; at most 5 % of the compared picks may leave on the other
/// ray branch, and only where the branch is ambiguous.
fn check(case: &Case, limits: &Limits) {
    let run = case.run();
    check_truth(case, &run, limits);
    if let Ok(e) = std::env::var("DIFF_DEBUG_EVENT") {
        let legacy = std::env::var("DIFF_DEBUG_LEGACY").is_ok();
        synth::debug_event(&run, legacy, e.parse::<usize>().unwrap() - 1);
    }
    if run.oracle.is_none() {
        return;
    }
    for (legacy, tol, cap, explained) in [
        (false, &limits.tol, limits.diverged, limits.explained[0]),
        (
            true,
            &limits.legacy_tol,
            limits.legacy_diverged,
            limits.explained[1],
        ),
    ] {
        let name = format!("{}{}", case.name, if legacy { " (legacy)" } else { "" });
        let summary = synth::compare_run(
            &run,
            &run.view(&case.model, legacy),
            tol,
            &case.synth.events,
        );
        eprintln!(
            "{name}: {} events compared, {} matched, {} diverged, {} picks, {} branch flips; \
             max differences of matched events {:#?}",
            summary.compared,
            summary.matched,
            summary.diverged.len(),
            summary.n_picks,
            summary.branch_flips,
            summary.max
        );
        for d in &summary.diverged {
            eprintln!("  diverged {d}");
        }
        let (known, unknown): (Vec<_>, Vec<_>) = summary
            .failures
            .iter()
            .partition(|(e, _)| explained.contains(e));
        for (_, text) in &known {
            eprintln!("  explained {text}");
        }
        assert!(
            unknown.is_empty(),
            "{name}:\n{}",
            unknown
                .iter()
                .map(|(_, t)| t.as_str())
                .collect::<Vec<_>>()
                .join("\n")
        );
        assert_eq!(
            known.len(),
            explained.len(),
            "{name}: explained events {explained:?} no longer fail the bounds"
        );
        assert!(
            summary.compared >= limits.compared,
            "{name}: {} events compared",
            summary.compared
        );
        // Most readings of the compared events carry weight.
        let readings: usize = (0..run.data.event_offsets.len() - 1)
            .map(|e| (run.data.event_offsets[e + 1] - run.data.event_offsets[e]) as usize)
            .sum();
        assert!(
            10 * summary.n_picks >= 8 * readings,
            "{name}: {} of {readings} picks compared",
            summary.n_picks
        );
        assert!(
            summary.diverged.len() + known.len() <= cap,
            "{name}: {} diverged and {} explained events",
            summary.diverged.len(),
            known.len()
        );
        assert!(
            20 * summary.branch_flips <= summary.n_picks,
            "{name}: {} branch flips",
            summary.branch_flips
        );
    }
}

/// A case with one model, the given commands and files, and no trials or
/// delays.
fn plain_case(
    name: &str,
    sp: SynthSpec,
    model: CrustModel,
    commands: &[String],
    files: Vec<(String, String)>,
) -> Case {
    let synth = synth::generate(&sp, &model);
    Case {
        name: name.into(),
        commands: commands.to_vec(),
        files,
        trial_source: TrialSource::Terminator,
        config: Config::default(),
        model,
        synth,
        with_delays: false,
    }
}

/// The aseis wrapper's setup: independent P and S layered models (SAL),
/// default weighting, no trial hypocenter.
#[test]
fn wrapper_layered_sal() {
    let (ptext, stext) = synth::layered_texts();
    let p = VelocityModel::Layered(read_crh(&ptext).unwrap().1);
    let s = VelocityModel::Layered(read_crh(&stext).unwrap().1);
    let case = plain_case(
        "wrapper_layered_sal",
        spec(1),
        CrustModel::with_s_model(p, s),
        &[
            "CRH 1 'p.crh'".into(),
            "CRH 2 's.crh'".into(),
            "SAL 1 2".into(),
        ],
        vec![("p.crh".into(), ptext), ("s.crh".into(), stext)],
    );
    check(&case, &Limits::default());
}

/// The data of `aseis.testing` as the aseis wrapper locates them (the
/// setup of `aseis.reference.hypoinverse.locate`): SAL with the testing
/// model, P and S picks at stations at sea level, events at 6-14 km, and
/// header trials from a catalog a few km from the truth.
fn catalog_trial_case(name: &str, n_events: usize) -> Case {
    let ptext = "SYNP aseis.testing P\n 5.00 0.00\n 6.00 4.00\n 6.6015.00\n 8.0030.00\n";
    let stext = "SYNS aseis.testing S\n 2.86 0.00\n 3.43 4.00\n 3.7715.00\n 4.5730.00\n";
    let layered = |text: &str| VelocityModel::Layered(read_crh(text).unwrap().1);
    let sp = SynthSpec {
        seed: 7,
        n_stations: 20,
        n_events,
        radius: 60.0,
        depth: (6.0, 14.0),
        elevation: (0.0, 0.0),
        s_fraction: 1.0,
        outliers: 0.0,
        delays: 0.0,
    };
    let mut case = plain_case(
        name,
        sp,
        CrustModel::with_s_model(layered(ptext), layered(stext)),
        &[
            "CRH 1 'p.crh'".into(),
            "CRH 2 's.crh'".into(),
            "SAL 1 2".into(),
        ],
        vec![
            ("p.crh".into(), ptext.into()),
            ("s.crh".into(), stext.into()),
        ],
    );
    case.trial_source = TrialSource::Header;
    for (k, ev) in case.synth.events.iter_mut().enumerate() {
        let mut rng = Rng::for_stream(17, k as u64);
        let (lat, lon) = synth::offset(
            ev.latitude,
            ev.longitude,
            2.0 * rng.normal(),
            2.0 * rng.normal(),
        );
        ev.trial = synth::SynthTrial::Header(
            ((ev.origin_time + 0.3 * rng.normal()) * 100.0).round() / 100.0,
            synth::quantize(lat),
            synth::quantize(lon),
            ((ev.depth + 2.0 * rng.normal()).max(0.0) * 100.0).round() / 100.0,
        );
    }
    case
}

#[test]
fn catalog_trial_layered() {
    check(
        &catalog_trial_case("catalog_trial_layered", 30),
        &Limits::default(),
    );
}

/// [`catalog_trial_layered`] at scale. The events outside both bounds are
/// explained in PORTING.md ("Differential tests").
#[test]
fn catalog_trial_layered_large() {
    let case = catalog_trial_case("catalog_trial_layered_large", LARGE);
    check(
        &case,
        &Limits {
            explained: [
                &[
                    328, 1124, 1409, 1993, 2179, 3294, 5253, 5372, 6135, 6288, 6697, 7160, 7212,
                    8031, 9149, 9181,
                ],
                &[
                    1176, 1637, 1947, 1993, 3294, 4221, 5748, 5797, 6288, 6697, 7160, 7968, 8805,
                    8929,
                ],
            ],
            ..Limits::large()
        },
    );
}

/// The Hypoinverse configuration of `testone.hyp` with a single P model
/// scaled to S (POS), station delays and the Northern California
/// weighting.
fn layered_case(name: &str, seed: u64, trial_source: TrialSource, with_delays: bool) -> Case {
    let (ptext, _) = synth::layered_texts();
    let p = VelocityModel::Layered(read_crh(&ptext).unwrap().1);
    let model = CrustModel::with_ratio(p, 1.73);
    let commands = [
        "CRH 1 'p.crh'",
        "POS 1.73",
        "RMS 4 .10 2 3",
        "DIS 4 15 3.5 7",
        "DI1 1 50 3 6",
        "WET 1. .5 .2 .1",
    ];
    let mut sp = spec(seed);
    sp.s_fraction = 0.5;
    sp.outliers = 0.05;
    sp.delays = if with_delays { 0.2 } else { 0.0 };
    let synth = synth::generate(&sp, &model);
    Case {
        name: name.into(),
        commands: commands.iter().map(|c| c.to_string()).collect(),
        files: vec![("p.crh".into(), ptext)],
        trial_source,
        config: common::testone_config(),
        model,
        synth,
        with_delays,
    }
}

/// POS scaling, station delays, distance and residual weighting, weight
/// codes and outliers.
#[test]
fn layered_pos_delays_weighting() {
    let case = layered_case(
        "layered_pos_delays_weighting",
        2,
        TrialSource::Terminator,
        true,
    );
    // Event 23 oscillates; default-mode Rust stops at the other end of the
    // cycle (PORTING.md, "Differential tests").
    check(
        &case,
        &Limits {
            explained: [&[23], &[]],
            ..Limits::default()
        },
    );
}

/// Tolerances for trials 1 to 1.6 km from the truth that stay fixed:
/// residuals are large and weights lie on the residual-weighting taper,
/// where a 0.01 s residual difference changes a weight by up to about 0.05
/// before normalization. With the origin time fixed (`O`) the original's
/// truncation of calculated times to 0.01 s (mean 0.005 s) is not absorbed
/// by the origin time and biases all its residuals (default mode only).
fn fixed_limits() -> Limits {
    Limits {
        tol: Tolerance {
            rms: 0.012,
            residual: 0.03,
            weight: 0.12,
            ..Tolerance::default()
        },
        legacy_tol: Tolerance {
            weight: 0.03,
            ..Tolerance::legacy()
        },
        ..Limits::default()
    }
}

/// Depth fixed per event with the terminator (`-`) at a trial depth 1 to
/// 1.5 km from the true depth.
#[test]
fn layered_fixed_depth() {
    let mut case = layered_case("layered_fixed_depth", 3, TrialSource::Terminator, false);
    for (k, ev) in case.synth.events.iter_mut().enumerate() {
        let z = (ev.depth + if k % 2 == 0 { 1.5 } else { -1.0 }).max(0.5);
        ev.trial = synth::SynthTrial::Depth('-', (z * 100.0).round() / 100.0);
    }
    check(&case, &fixed_limits());
}

/// Hypocenter (`X`) and hypocenter plus origin time (`O`) fixed with the
/// terminator, about 1.6 km from the true hypocenter.
#[test]
fn layered_fixed_hypocenter() {
    let mut case = layered_case(
        "layered_fixed_hypocenter",
        4,
        TrialSource::Terminator,
        false,
    );
    for (k, ev) in case.synth.events.iter_mut().enumerate() {
        let fix = if k % 2 == 0 { 'X' } else { 'O' };
        ev.trial = synth::SynthTrial::Full(
            fix,
            ((ev.origin_time + 0.13) * 100.0).round() / 100.0,
            synth::quantize(ev.latitude + 0.01),
            synth::quantize(ev.longitude - 0.01),
            ((ev.depth + 0.7) * 100.0).round() / 100.0,
        );
    }
    check(&case, &fixed_limits());
}

/// Trial hypocenters from the summary header (`H71 x 3`), as the wrapper
/// writes them from catalog origins.
#[test]
fn layered_header_trial() {
    let mut case = layered_case("layered_header_trial", 5, TrialSource::Header, false);
    for ev in &mut case.synth.events {
        ev.trial = synth::SynthTrial::Header(
            ((ev.origin_time + 0.4) * 100.0).round() / 100.0,
            synth::quantize(ev.latitude + 0.03),
            synth::quantize(ev.longitude - 0.02),
            ((ev.depth + 3.0) * 100.0).round() / 100.0,
        );
    }
    // Event 27: the original stalls where its depth singular value drops
    // below EIGTOL (PORTING.md, "Differential tests").
    check(
        &case,
        &Limits {
            explained: [&[27], &[27]],
            ..Limits::default()
        },
    );
}

/// CRL linear gradient with stations at the reference elevation 0, where
/// the original's depth reference (see PORTING.md) does not matter.
#[test]
fn gradient_crl() {
    let p = VelocityModel::Gradient(LinearGradient {
        reference_elevation: 0.0,
        velocity: 4.5,
        gradient: 0.08,
        use_station_elevation: false,
    });
    let mut sp = spec(6);
    sp.depth = (0.5, 18.0);
    let case = plain_case(
        "gradient_crl",
        sp,
        CrustModel::with_ratio(p, 1.75),
        &["CRL 1 'LIN' 0.0 4.5 0.08 F".into()],
        Vec::new(),
    );
    check(&case, &Limits::default());
}

/// CRV gradient over a half space with station elevations and events up to
/// the reference elevation.
#[test]
fn gradient_crv() {
    let model = GradientOverHalfspace {
        sea_level_velocity: 5.0,
        gradient: 0.06,
        thickness: 12.0,
        halfspace_velocity: 6.8,
        reference_elevation: 1.5,
        use_station_elevation: true,
    };
    let mut sp = spec(7);
    sp.depth = (-0.8, 18.0);
    sp.elevation = (0.0, 1500.0);
    let case = plain_case(
        "gradient_crv",
        sp,
        CrustModel::with_ratio(VelocityModel::GradientOverHalfspace(model), 1.75),
        &["CRV 1 'GRV' 5.0 0.06 12.0 6.8 1.5 T".into()],
        Vec::new(),
    );
    check(&case, &Limits::default());
}

/// A Rust CRL model with a reference elevation against the original's CRV
/// model with the same gradient layer (and a deep half space): the two
/// agree because the port converts CRL event depths (below sea level) to
/// depths below the reference elevation before calling `LINV` (PORTING.md,
/// `hylin.for`). Not compared in the legacy mode, which keeps the
/// original CRL depths.
#[test]
fn gradient_crl_matches_original_crv() {
    let p = VelocityModel::Gradient(LinearGradient {
        reference_elevation: 1.5,
        velocity: 4.6,
        gradient: 0.07,
        use_station_elevation: true,
    });
    let mut sp = spec(8);
    sp.depth = (-0.8, 15.0);
    sp.elevation = (0.0, 1500.0);
    let vsea = 4.6 + 0.07 * 1.5;
    let case = plain_case(
        "gradient_crl_matches_original_crv",
        sp,
        CrustModel::with_ratio(p, 1.75),
        &[format!("CRV 1 'LIN' {vsea:.4} 0.07 60.0 9.0 1.5 T")],
        Vec::new(),
    );
    let run = case.run();
    let limits = Limits::default();
    let truth = |out: &aseis_hypoinverse::Locations| {
        (0..out.len())
            .filter(|&e| out.status[e] == 0)
            .map(|e| {
                let ev = &case.synth.events[e];
                distance_azimuth(out.latitude[e], out.longitude[e], ev.latitude, ev.longitude).0
            })
            .fold(0.0, f64::max)
    };
    assert!(truth(&run.rust) <= limits.truth_km);
    if run.oracle.is_none() {
        return;
    }
    let summary = synth::compare_run(
        &run,
        &run.view(&case.model, false),
        &limits.tol,
        &case.synth.events,
    );
    eprintln!(
        "{}: {} compared, {} matched, {} diverged, {} picks, {} flips",
        case.name,
        summary.compared,
        summary.matched,
        summary.diverged.len(),
        summary.n_picks,
        summary.branch_flips
    );
    for d in &summary.diverged {
        eprintln!("  diverged {d}");
    }
    assert!(summary.failures.is_empty(), "{:?}", summary.failures);
    assert!(summary.compared >= limits.compared);
    assert!(summary.diverged.len() <= limits.diverged);
    assert!(20 * summary.branch_flips <= summary.n_picks);
    // The legacy CRL depths are 1.5 km (the reference elevation) off.
    let legacy = synth::compare_run(
        &run,
        &run.view(&case.model, true),
        &limits.tol,
        &case.synth.events,
    );
    assert!(
        legacy.matched < summary.matched / 2,
        "{} matched",
        legacy.matched
    );
}

/// CRT travel-time table of a linear gradient.
fn crt_case(name: &str, n_events: usize) -> Case {
    let text = synth::gradient_table_file(4.5, 0.08, 0.1);
    let table = read_crt(&text).unwrap();
    plain_case(
        name,
        SynthSpec {
            n_events,
            depth: (0.5, 25.0),
            ..spec(9)
        },
        CrustModel::with_ratio(VelocityModel::Table(table), 1.75),
        &["CRT 1 'grad.crt'".into()],
        vec![("grad.crt".into(), text)],
    )
}

#[test]
fn table_crt() {
    check(&crt_case("table_crt", 30), &Limits::default());
}

/// [`table_crt`] at scale (its first 30 events are those of `table_crt`).
/// The events outside both bounds are explained in PORTING.md
/// ("Differential tests").
#[test]
fn table_crt_large() {
    let case = crt_case("table_crt_large", LARGE);
    check(
        &case,
        &Limits {
            explained: [&[7550], &[]],
            ..Limits::large()
        },
    );
}
