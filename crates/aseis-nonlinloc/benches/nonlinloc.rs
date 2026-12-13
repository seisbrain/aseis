//! Benchmarks of the travel-time solver and the location search on one
//! thread: `cargo bench -p aseis-nonlinloc`. Without `--bench` (as under
//! `cargo test --benches`) it exits at once.

use std::time::Instant;

use aseis_nonlinloc::{
    Events, Gaussian, Gaussian2, GridGeometry, Layer, LocateConfig, Method, ModelGridType,
    ObsOptions, OctTreeParams, Search, Station, TimeGrid, TimeGridMode, TimeGridOptions,
    TravelTimeGrid, WaveType, grid2time, locate_events, parse_nlloc_obs, vel2grid,
};

fn layers() -> Vec<Layer> {
    vec![
        Layer::constant(-1.0, 5.0, 3.0),
        Layer::constant(4.0, 6.0, 3.5),
        Layer::constant(15.0, 6.6, 3.8),
        Layer::constant(30.0, 8.0, 4.6),
    ]
}

/// Best of `reps` runs of `f` (s).
fn best(reps: usize, mut f: impl FnMut()) -> f64 {
    (0..reps)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min)
}

fn grids(
    shape: [usize; 3],
    mode: TimeGridMode,
    stations: &[Station],
    phase: &str,
) -> Vec<TimeGrid> {
    // 2D grids are indexed by distance from the station
    let origin = if mode == TimeGridMode::Grid2D {
        [0.0, 0.0, -1.0]
    } else {
        [-25.0, -25.0, -1.0]
    };
    let g = GridGeometry::new(shape, origin, [0.5; 3]).unwrap();
    let wave = if phase == "P" {
        WaveType::P
    } else {
        WaveType::S
    };
    let model = vel2grid(&layers(), &g, wave, ModelGridType::SlowLen).unwrap();
    let opts = TimeGridOptions {
        mode,
        angles: true,
        ..Default::default()
    };
    grid2time(model.view(), &g, phase, stations, &opts)
        .unwrap()
        .into_iter()
        .map(Result::unwrap)
        .collect()
}

fn main() {
    if !std::env::args().any(|a| a == "--bench") {
        return;
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let sta = [Station {
            label: "S".into(),
            x: 1.3,
            y: -2.2,
            z: 0.0,
        }];
        for (shape, mode, name) in [
            ([101, 101, 41], TimeGridMode::Grid3D, "3D 101x101x41"),
            ([2, 1001, 301], TimeGridMode::Grid2D, "2D 1001x301"),
        ] {
            let t = best(3, || {
                std::hint::black_box(grids(shape, mode, &sta, "P"));
            });
            println!("grid2time {name}, 1 station with angles: {t:.3} s");
        }
        // location: 12 stations, P and S 2D grids, 50 events
        let stations: Vec<Station> = (0..12)
            .map(|k| {
                let a = k as f64 * 0.52 + 0.1;
                let r = 6.0 + 1.3 * k as f64;
                Station {
                    label: format!("S{k}"),
                    x: r * a.cos(),
                    y: r * a.sin(),
                    z: 0.0,
                }
            })
            .collect();
        let mut gs = grids([2, 101, 61], TimeGridMode::Grid2D, &stations, "P");
        gs.extend(grids([2, 101, 61], TimeGridMode::Grid2D, &stations, "S"));
        let views: Vec<TravelTimeGrid> = gs.iter().map(TimeGrid::view).collect();
        let mut text = String::new();
        for e in 0..50 {
            let h = [
                -8.0 + (e % 7) as f64 * 2.5,
                -8.0 + (e % 5) as f64 * 3.5,
                2.0 + (e % 4) as f64 * 3.0,
            ];
            for v in &views {
                let t = 60.0 + e as f64 + v.travel_time(h[0], h[1], h[2]).unwrap();
                text += &format!(
                    "{} ? HHZ ? {} ? 20200101 0001 {:07.4} GAU 3.00e-02 -1.00e+00 -1.00e+00 -1.00e+00 1.0\n",
                    v.station.label, v.phase, t - 60.0
                );
            }
            text += "\n";
        }
        let obs = parse_nlloc_obs(&text, &ObsOptions::default()).unwrap();
        let cols = obs.picks();
        let off = obs.offsets();
        let ev = Events {
            offsets: off.view(),
            stream: None,
        };
        let search = GridGeometry::new([41, 41, 31], [-10.0, -10.0, -1.0], [0.5; 3]).unwrap();
        for (name, s, m) in [
            (
                "oct-tree EDT_OT_WT",
                Search::OctTree(OctTreeParams {
                    init_num_cells: [10, 10, 5],
                    min_node_size: 0.01,
                    max_num_nodes: 20000,
                    num_scatter: 1000,
                    stop_on_min_node_size: true,
                }),
                Method::EdtOtWt,
            ),
            ("grid GAU_ANALYTIC", Search::Grid { num_scatter: 0 }, Method::GauAnalytic),
        ] {
            let mut cfg = LocateConfig::new(
                search,
                s,
                m,
                Gaussian {
                    sigma_t: 0.05,
                    corr_len: 0.0,
                },
            );
            cfg.gaussian2 = Some(Gaussian2 {
                fraction: 0.02,
                min: 0.05,
                max: 2.0,
            });
            let t = best(3, || {
                std::hint::black_box(locate_events(&cols.view(), &ev, &views, &cfg).unwrap());
            });
            println!("locate {name}, 50 events, 24 picks: {t:.3} s ({:.1} ms per event)", t * 20.0);
        }
    });
}
