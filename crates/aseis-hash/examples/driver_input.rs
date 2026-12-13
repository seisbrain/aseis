//! Run `focal_mechanisms` on an input file of the reference driver
//! (`vendor/hash/aseis_driver.f`) with the control lines that driver reads
//! on stdin, for timing against the original and for result dumps.
//!
//! ```text
//! driver_input <control file>
//! ```
//!
//! Paths in the control file are relative to its directory. The engine
//! time (best of `HASH_REPEAT` runs, default 1) goes to stderr as an
//! `RTIME` line. With
//! `HASH_DUMP=<path>` the complete result is written there with `{:?}`
//! (every float at full precision), for bit-identity checks;
//! `HASH_LEGACY=1` sets `legacy_hash_v12`.
use aseis_hash::{
    Events, HashParams, Observations, RaySource, TableGrid, TakeoffTable, focal_mechanisms,
};
use ndarray::{Array1, aview1};
use std::path::Path;
use std::time::Instant;

fn numbers<T: std::str::FromStr>(line: &str) -> Vec<T> {
    line.split_whitespace()
        .map(|s| s.parse().ok().expect("a number"))
        .collect()
}

fn read_model(path: &Path) -> (Vec<f64>, Vec<f64>) {
    let text = std::fs::read_to_string(path).expect("model file");
    let (mut z, mut v) = (Vec::new(), Vec::new());
    for line in text.lines() {
        let x: Vec<f64> = numbers(line);
        if x.len() >= 2 {
            z.push(x[0]);
            v.push(x[1]);
        }
    }
    (z, v)
}

#[derive(Default)]
struct Input {
    azimuth: Vec<f64>,
    takeoff: Vec<f64>,
    azimuth_sigma: Vec<f64>,
    takeoff_sigma: Vec<f64>,
    distance: Vec<f64>,
    polarity: Vec<i64>,
    impulsive: Vec<bool>,
    sp_ratio: Vec<f64>,
    offsets: Vec<i64>,
    depth: Vec<f64>,
    depth_sigma: Vec<f64>,
}

/// The event and observation lines written by `aseis.reference.hash`.
fn read_input(path: &Path) -> Input {
    let text = std::fs::read_to_string(path).expect("input file");
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let mut d = Input {
        offsets: vec![0],
        ..Input::default()
    };
    while let Some(head) = lines.next() {
        let h: Vec<f64> = numbers(head);
        d.depth.push(h[4]);
        d.depth_sigma.push(h[6]);
        for _ in 0..h[1] as usize {
            let v: Vec<&str> = lines
                .next()
                .expect("observation")
                .split_whitespace()
                .collect();
            let f = |i: usize| v[i].parse::<f64>().expect("a number");
            d.azimuth.push(f(0));
            // The file holds HASH's takeoff (from the upward vertical).
            d.takeoff.push(180.0 - f(1));
            d.azimuth_sigma.push(f(2));
            d.takeoff_sigma.push(f(3));
            d.distance.push(f(4));
            d.polarity.push(v[5].parse().expect("polarity"));
            d.impulsive.push(v[6] == "0");
            d.sp_ratio.push(f(7));
        }
        d.offsets.push(d.azimuth.len() as i64);
    }
    d
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let ctl_path = Path::new(&args[1]);
    let dir = ctl_path.parent().expect("control file directory");
    let repeat: usize = std::env::var("HASH_REPEAT").map_or(1, |s| s.parse().expect("repeat"));
    let ctl = std::fs::read_to_string(ctl_path).expect("control file");
    let lines: Vec<&str> = ctl.lines().collect();
    let p: Vec<f64> = numbers(lines[2]);
    let amp: Vec<f64> = numbers(lines[3]);
    let use_tables = lines[4].trim() == "1";
    let params = HashParams {
        min_observations: p[0] as usize,
        max_azimuthal_gap: p[1],
        max_takeoff_gap: p[2],
        grid_spacing: p[3],
        n_trials: p[4] as usize,
        max_output: p[5] as usize,
        bad_fraction: p[6],
        max_distance: p[7],
        cutoff_angle: p[8],
        min_multiple_probability: p[9],
        use_sp_ratios: amp[0] == 1.0,
        sp_noise: amp[1],
        seed: 0,
        legacy_hash_v12: std::env::var("HASH_LEGACY").is_ok_and(|v| v == "1"),
        ..HashParams::default()
    };
    let d = read_input(&dir.join(lines[0].trim()));
    let tables: Vec<TakeoffTable> = if use_tables {
        let n: usize = lines[5].trim().parse().expect("number of models");
        (0..n)
            .map(|k| {
                let (z, v) = read_model(&dir.join(lines[6 + k].trim()));
                TakeoffTable::new(aview1(&z), aview1(&v), &TableGrid::default()).expect("table")
            })
            .collect()
    } else {
        vec![]
    };
    let table_refs: Vec<&TakeoffTable> = tables.iter().collect();
    let sp_ratio = Array1::from(d.sp_ratio.clone());
    let obs = Observations {
        azimuth: aview1(&d.azimuth),
        distance: aview1(&d.distance),
        polarity: aview1(&d.polarity),
        impulsive: aview1(&d.impulsive),
        sp_ratio: Some(sp_ratio.view()),
    };
    let events = Events {
        offsets: aview1(&d.offsets),
        stream: None,
    };
    let rays = if use_tables {
        RaySource::Tables {
            tables: &table_refs,
            depth: aview1(&d.depth),
            depth_sigma: aview1(&d.depth_sigma),
        }
    } else {
        RaySource::Given {
            takeoff: aview1(&d.takeoff),
            azimuth_sigma: aview1(&d.azimuth_sigma),
            takeoff_sigma: aview1(&d.takeoff_sigma),
        }
    };
    let mut best = f64::INFINITY;
    let mut result = None;
    for _ in 0..repeat.max(1) {
        let t = Instant::now();
        let r = focal_mechanisms(&obs, &events, &rays, &params).expect("focal_mechanisms");
        best = best.min(t.elapsed().as_secs_f64());
        result = Some(r);
    }
    let n_events = d.offsets.len() - 1;
    if let Ok(path) = std::env::var("HASH_DUMP") {
        std::fs::write(path, format!("{:?}", result.expect("a result"))).expect("dump");
    }
    eprintln!(
        "RTIME events {n_events} obs {} threads {} engine {best:.4} ev_per_s {:.1}",
        d.azimuth.len(),
        rayon::current_num_threads(),
        n_events as f64 / best
    );
}
