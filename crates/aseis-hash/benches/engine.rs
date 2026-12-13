//! Engine benchmark: `focal_mechanisms` on synthetic events.
//!
//! ```text
//! cargo bench -p aseis-hash --bench engine [-- <case>...]
//! ```
//!
//! Cases: `polarity` (given rays), `tables` (rays from a takeoff table),
//! `amplitude` (polarities and S/P ratios) and `grid2` (polarities on a 2
//! degree grid). Each runs 3 times (`HASH_BENCH_REPEAT`); the best time is
//! printed in events per second. `RAYON_NUM_THREADS=1` measures one thread
//! and `ASEIS_HASH_KERNEL=baseline` the kernels without AVX2.
use aseis_core::rng::Rng;
use aseis_hash::misfit::{predicted_polarity, predicted_sp_ratio};
use aseis_hash::{
    Events, HashParams, Observations, RaySource, TableGrid, TakeoffTable, focal_mechanisms,
};
use ndarray::aview1;
use std::time::Instant;

/// Stations per event.
const N_OBS: usize = 24;

struct Data {
    azimuth: Vec<f64>,
    distance: Vec<f64>,
    /// QuakeML takeoff angles (from the downward vertical).
    takeoff: Vec<f64>,
    polarity: Vec<i64>,
    impulsive: Vec<bool>,
    sp_ratio: Vec<f64>,
    offsets: Vec<i64>,
    depth: Vec<f64>,
}

/// Events with random mechanisms and stations, 10% of the polarities
/// flipped; with `sp_every`, every such observation is an S/P ratio.
fn synthetic(n_events: usize, table: Option<&TakeoffTable>, sp_every: usize, seed: u64) -> Data {
    let mut rng = Rng::new(seed);
    let mut d = Data {
        azimuth: vec![],
        distance: vec![],
        takeoff: vec![],
        polarity: vec![],
        impulsive: vec![],
        sp_ratio: vec![],
        offsets: vec![0],
        depth: vec![],
    };
    for _ in 0..n_events {
        let mech = [
            360.0 * rng.uniform(),
            10.0 + 80.0 * rng.uniform(),
            360.0 * rng.uniform() - 180.0,
        ];
        let depth = 4.0 + 14.0 * rng.uniform();
        for k in 0..N_OBS {
            let azimuth = 360.0 * rng.uniform();
            let distance = 5.0 + 60.0 * rng.uniform();
            // HASH's takeoff angle, from the upward vertical.
            let hash_takeoff = match table {
                Some(t) => t.takeoff(distance, depth).expect("inside the table").0,
                None => 95.0 + 80.0 * rng.uniform(),
            };
            let ratio = sp_every > 0 && k % sp_every == 0;
            let mut polarity = predicted_polarity(hash_takeoff, azimuth, mech);
            if rng.uniform() < 0.1 {
                polarity = -polarity;
            }
            d.azimuth.push(azimuth);
            d.distance.push(distance);
            d.takeoff.push(180.0 - hash_takeoff);
            d.polarity.push(if ratio { 0 } else { polarity });
            d.impulsive.push(ratio || rng.uniform() < 0.8);
            d.sp_ratio.push(if ratio {
                predicted_sp_ratio(hash_takeoff, azimuth, mech) + 0.2 * rng.normal()
            } else {
                0.0
            });
        }
        d.offsets.push(d.azimuth.len() as i64);
        d.depth.push(depth);
    }
    d
}

fn run(name: &str, n_events: usize, params: &HashParams, d: &Data, table: Option<&TakeoffTable>) {
    let repeat = std::env::var("HASH_BENCH_REPEAT").map_or(3, |s| s.parse().expect("a count"));
    let obs = Observations {
        azimuth: aview1(&d.azimuth),
        distance: aview1(&d.distance),
        polarity: aview1(&d.polarity),
        impulsive: aview1(&d.impulsive),
        sp_ratio: Some(aview1(&d.sp_ratio)),
    };
    let events = Events {
        offsets: aview1(&d.offsets),
        stream: None,
    };
    let n = d.depth.len();
    let (sigma, azimuth_sigma, takeoff_sigma) =
        (vec![1.0; n], vec![5.0; n * N_OBS], vec![5.0; n * N_OBS]);
    let tables: Vec<&TakeoffTable> = table.into_iter().collect();
    let rays = match table {
        Some(_) => RaySource::Tables {
            tables: &tables,
            depth: aview1(&d.depth),
            depth_sigma: aview1(&sigma),
        },
        None => RaySource::Given {
            takeoff: aview1(&d.takeoff),
            azimuth_sigma: aview1(&azimuth_sigma),
            takeoff_sigma: aview1(&takeoff_sigma),
        },
    };
    let mut best = f64::INFINITY;
    let mut solved = 0;
    for _ in 0..repeat {
        let t = Instant::now();
        let r = focal_mechanisms(&obs, &events, &rays, params).expect("valid input");
        best = best.min(t.elapsed().as_secs_f64());
        solved = r.failure.iter().filter(|&&f| f == 0).count();
    }
    println!(
        "{name:10} {n_events:5} events  {best:8.3} s  {:8.2} events/s  ({solved} solved, {} threads)",
        n_events as f64 / best,
        rayon::current_num_threads()
    );
}

fn main() {
    // `cargo bench` passes `--bench`; other arguments select cases.
    let cases: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with("--"))
        .collect();
    let wanted = |c: &str| cases.is_empty() || cases.iter().any(|x| x == c);
    let params = HashParams {
        n_trials: 30,
        max_output: 0,
        ..HashParams::default()
    };
    let n = 40;
    if wanted("polarity") {
        run("polarity", n, &params, &synthetic(n, None, 0, 1), None);
    }
    if wanted("tables") {
        let depth = [0.0, 4.0, 15.0, 30.0];
        let velocity = [5.0, 6.0, 6.7, 7.8];
        let table = TakeoffTable::new(aview1(&depth), aview1(&velocity), &TableGrid::default())
            .expect("table");
        run(
            "tables",
            n,
            &params,
            &synthetic(n, Some(&table), 0, 2),
            Some(&table),
        );
    }
    if wanted("amplitude") {
        let p = HashParams {
            use_sp_ratios: true,
            ..params
        };
        run("amplitude", n, &p, &synthetic(n, None, 3, 3), None);
    }
    if wanted("grid2") {
        let p = HashParams {
            grid_spacing: 2.0,
            n_trials: 5,
            ..params
        };
        run("grid2", 8, &p, &synthetic(8, None, 0, 4), None);
    }
}
