//! Timings of `locate` and the archive reader on synthetic data sets.
//!
//! ```text
//! cargo bench -p aseis-hypoinverse --bench locate [-- <case filter>]
//! ```
//!
//! Cases are `crh` (layered P and S models, 20 stations) and `crt` (a
//! gradient travel-time table with a P/S ratio, 25 stations).
//! `ASEIS_BENCH_EVENTS` sets the number of events (default 2000) and
//! `ASEIS_BENCH_REPS` the repetitions (default 5). Each line gives the
//! minimum and median wall time, and on Linux the minimum CPU time of the
//! process (all threads), which is the fairer single-thread measure on a
//! busy machine.
#[path = "../tests/common/mod.rs"]
mod common;

use aseis_hypoinverse::formats::{
    Letters, TrialSource, build_dataset, read_archive, read_crh, read_crt, write_archive,
    write_stations,
};
use aseis_hypoinverse::{Config, CrustModel, VelocityModel, locate};
use common::synth::{self, SynthSpec};
use std::time::Instant;

/// CPU time (s) of all threads of this process, where `/proc` gives it.
fn cpu_seconds() -> Option<f64> {
    let mut ns: u64 = 0;
    for task in std::fs::read_dir("/proc/self/task").ok()? {
        let stat = std::fs::read_to_string(task.ok()?.path().join("schedstat")).ok()?;
        ns += stat.split_whitespace().next()?.parse::<u64>().ok()?;
    }
    Some(ns as f64 * 1e-9)
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Run `f` `reps` times; print the minimum and median wall time and the
/// minimum CPU time.
fn time(label: &str, reps: usize, units: usize, mut f: impl FnMut()) {
    let mut wall = Vec::with_capacity(reps);
    let mut cpu = f64::INFINITY;
    for _ in 0..reps {
        let c0 = cpu_seconds();
        let t0 = Instant::now();
        f();
        wall.push(t0.elapsed().as_secs_f64());
        if let (Some(a), Some(b)) = (c0, cpu_seconds()) {
            cpu = cpu.min(b - a);
        }
    }
    wall.sort_by(f64::total_cmp);
    let min = wall[0];
    let median = wall[wall.len() / 2];
    let cpu = if cpu.is_finite() {
        format!("  cpu min {cpu:8.4} s")
    } else {
        String::new()
    };
    println!(
        "{label:<30} wall min {min:8.4} s  median {median:8.4} s{cpu}  ({:.0} events/s)",
        units as f64 / min
    );
}

struct Case {
    name: &'static str,
    model: CrustModel,
    spec: SynthSpec,
}

fn cases(n_events: usize) -> Vec<Case> {
    let (p, s) = synth::layered_texts();
    let layered = |text: &str| VelocityModel::Layered(read_crh(text).unwrap().1);
    let table = read_crt(&synth::gradient_table_file(4.5, 0.08, 0.1)).unwrap();
    let spec = |seed, n_stations, radius| SynthSpec {
        seed,
        n_stations,
        n_events,
        radius,
        depth: (0.5, 25.0),
        elevation: (0.0, 1200.0),
        s_fraction: 0.4,
        outliers: 0.03,
        delays: 0.0,
    };
    vec![
        Case {
            name: "crh",
            model: CrustModel::with_s_model(layered(&p), layered(&s)),
            spec: spec(7, 20, 60.0),
        },
        Case {
            name: "crt",
            model: CrustModel::with_ratio(VelocityModel::Table(table), 1.75),
            spec: spec(9, 25, 50.0),
        },
    ]
}

fn main() {
    let filter: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with('-'))
        .collect();
    let n_events = env_usize("ASEIS_BENCH_EVENTS", 2000);
    let reps = env_usize("ASEIS_BENCH_REPS", 5).max(1);
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for case in cases(n_events) {
        if !filter.is_empty() && !filter.iter().any(|f| case.name.contains(f.as_str())) {
            continue;
        }
        let synth = synth::generate(&case.spec, &case.model);
        let stations = synth::station_records(&synth.stations);
        let stations =
            aseis_hypoinverse::formats::read_stations(&write_stations(&stations).unwrap()).unwrap();
        let text = write_archive(&synth::archive_events(&synth.stations, &synth.events)).unwrap();
        let input = read_archive(&text).unwrap();
        let data = build_dataset(
            &stations,
            &[],
            &input,
            Letters::default(),
            TrialSource::Terminator,
        )
        .unwrap();
        println!(
            "{}: {} events, {} picks, {} threads",
            case.name,
            input.len(),
            data.pick_station.len(),
            rayon::current_num_threads()
        );
        time(
            &format!("{} read_archive", case.name),
            reps,
            input.len(),
            || {
                std::hint::black_box(read_archive(&text).unwrap());
            },
        );
        for legacy in [false, true] {
            let config = Config {
                legacy_hypoinverse141: legacy,
                ..Config::default()
            };
            let run = || {
                std::hint::black_box(
                    locate(
                        &config,
                        &case.model,
                        &data.stations(),
                        &data.picks(),
                        Some(&data.trials()),
                    )
                    .unwrap(),
                );
            };
            let mode = if legacy { " legacy" } else { "" };
            time(
                &format!("{} locate{mode} 1 thread", case.name),
                reps,
                input.len(),
                || one.install(run),
            );
            time(
                &format!("{} locate{mode} all threads", case.name),
                reps,
                input.len(),
                run,
            );
        }
    }
}
