//! Travel-time and take-off angle grids (Grid2Time; `Grid2Time1.c`
//! `GenTimeGrid`, `GenAngleGrid`).

use ndarray::{Array3, ArrayView3, s};
use rayon::prelude::*;

use crate::angles::{AngleGrid, angles_from_times};
use crate::error::{NllError, Result};
use crate::geometry::GridGeometry;
use crate::grid::{GridValues, TravelTimeGrid, check_alloc};
use crate::projection::MapProjection;

/// A station (Grid2Time source, `GTSRCE`) in rectangular coordinates (km).
#[derive(Clone, Debug, PartialEq)]
pub struct Station {
    /// Station label (time grid file label).
    pub label: String,
    /// East (km).
    pub x: f64,
    /// North (km).
    pub y: f64,
    /// Depth (km, positive down; negative above sea level).
    pub z: f64,
}

impl Station {
    /// Station from geographic coordinates (`GTSRCE label LATLON lat lon
    /// depth elev`): `z = depth - elevation` (km).
    pub fn from_latlon(
        label: &str,
        lat: f64,
        lon: f64,
        depth: f64,
        elevation: f64,
        proj: &MapProjection,
    ) -> Self {
        let (x, y) = proj.to_xy(lat, lon);
        Self {
            label: label.to_string(),
            x,
            y,
            z: depth - elevation,
        }
    }

    /// Coordinates `[x, y, z]` (km).
    pub fn position(&self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }

    /// Epicentral distance (km) from the station to `(x, y)` (`GetEpiDist`).
    pub fn distance(&self, x: f64, y: f64) -> f64 {
        ((x - self.x).powi(2) + (y - self.y).powi(2)).sqrt()
    }

    /// Azimuth (deg, rectangular frame) from `(x, y)` to the station
    /// (`GetEpiAzim`).
    pub fn azimuth_from(&self, x: f64, y: f64) -> f64 {
        crate::angles::wrap360((self.x - x).atan2(self.y - y).to_degrees())
    }
}

/// Travel-time grid geometry (`GTMODE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeGridMode {
    /// Station-centred 2D grid (y = epicentral distance, z = depth) for 1D
    /// models; the model grid must have 2 nodes along x.
    Grid2D,
    /// Full 3D grid.
    Grid3D,
}

/// Options of [`grid2time`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimeGridOptions {
    /// 2D or 3D grids.
    pub mode: TimeGridMode,
    /// Also compute take-off angles (`GTMODE ... ANGLES_YES`).
    pub angles: bool,
    /// Budget (bytes) of the working memory of stations computed at the
    /// same time, [`station_bytes`] each (about [`WORK_BYTES_PER_NODE`]
    /// per model node, plus 5 MB for the refined grid around the source);
    /// at least one station runs. Finished grids are not counted (see
    /// [`grid2time_each`] to write them out as they finish).
    pub max_memory: usize,
}

/// Working memory per model node of one station: the solver's times and
/// state (12 bytes), its heap (at most 8), the output times (4) and angles
/// (4).
pub const WORK_BYTES_PER_NODE: usize = 28;

/// Working memory of one station on a model grid of `shape`: the model
/// nodes, and the source's refined grids (their slowness, 8 bytes, and
/// the solver's state), which are alive at the same time.
pub fn station_bytes(shape: [usize; 3]) -> usize {
    let nodes: usize = shape.iter().product();
    nodes * WORK_BYTES_PER_NODE + crate::fmm::refined_nodes(shape) * (8 + WORK_BYTES_PER_NODE)
}

/// Default [`TimeGridOptions::max_memory`]: 2 GiB.
pub const DEFAULT_MAX_MEMORY: usize = 2 << 30;

impl Default for TimeGridOptions {
    /// 2D grids (the model grids of [`crate::vel2grid`] are 1D, so a 3D
    /// grid repeats the same times), with angles, fast marching.
    fn default() -> Self {
        Self {
            mode: TimeGridMode::Grid2D,
            angles: true,
            max_memory: DEFAULT_MAX_MEMORY,
        }
    }
}

/// Travel times (s) from one station, with optional take-off angles
/// (owned; see [`TimeGrid::view`] for the borrowed form used by `locate`).
#[derive(Clone, Debug, PartialEq)]
pub struct TimeGrid {
    /// The station (source of the times).
    pub station: Station,
    /// Phase label (e.g. "P").
    pub phase: String,
    /// 2D or 3D.
    pub mode: TimeGridMode,
    /// Geometry of `times`; 2D grids have one node along x.
    pub geometry: GridGeometry,
    /// Times (s), shape `geometry.shape`, single precision as in
    /// NonLinLoc's time grids.
    pub times: Array3<f32>,
    /// Take-off angles on the same nodes, if computed.
    pub angles: Option<AngleGrid>,
}

impl TimeGrid {
    /// Borrowed view.
    pub fn view(&self) -> TravelTimeGrid<'_> {
        TravelTimeGrid {
            station: self.station.clone(),
            phase: self.phase.clone(),
            mode: self.mode,
            geometry: self.geometry,
            times: GridValues::F32(self.times.view()),
            angles: self.angles.as_ref().map(AngleGrid::view),
        }
    }
}

/// Compute travel-time grids for `stations` on a `SLOW_LEN` model grid
/// (Grid2Time). Stations are processed in parallel (see
/// [`TimeGridOptions::max_memory`]); the output follows `stations`. As in
/// the original, a station that fails (e.g. outside the model grid) does
/// not stop the others: its slot holds the error. The outer error reports
/// invalid parameters (model, geometry, options).
///
/// In 2D mode the model must have 2 nodes along x; each station is placed at
/// the grid's x, y origin at its own depth and only the `x = 0` sheet is
/// returned. Requires equal spacing along all axes.
pub fn grid2time(
    model: ArrayView3<f64>,
    geometry: &GridGeometry,
    phase: &str,
    stations: &[Station],
    opts: &TimeGridOptions,
) -> Result<Vec<Result<TimeGrid>>> {
    grid2time_each(model, geometry, phase, stations, opts, |_, r| r)
}

/// [`grid2time`] handing each station's result to `sink` (with the
/// station's index) as soon as it is computed, on the thread that computed
/// it; returns what `sink` returns, in station order. A sink that writes
/// the grid out and drops it keeps memory at the working memory of the
/// stations in progress.
pub fn grid2time_each<R: Send>(
    model: ArrayView3<f64>,
    geometry: &GridGeometry,
    phase: &str,
    stations: &[Station],
    opts: &TimeGridOptions,
    sink: impl Fn(usize, Result<TimeGrid>) -> R + Sync,
) -> Result<Vec<R>> {
    geometry.validate()?;
    check_alloc(geometry.shape, "model")?;
    let shape = <[usize; 3]>::try_from(model.shape()).expect("3D array");
    if shape != geometry.shape {
        return Err(NllError::InvalidGrid(format!(
            "model shape {shape:?} != geometry {:?}",
            geometry.shape
        )));
    }
    if opts.mode == TimeGridMode::Grid2D && shape[0] != 2 {
        return Err(NllError::InvalidGrid(
            "grid xNum must be 2 for gridMode GRID2D".into(),
        ));
    }
    if shape.iter().any(|&n| n < 2) {
        return Err(NllError::InvalidGrid(
            "the model grid needs at least 2 nodes per axis".into(),
        ));
    }
    if !geometry.is_cubic() {
        return Err(NllError::InvalidGrid(
            "travel-time grids require a cubic grid, i.e. dx=dy=dz".into(),
        ));
    }
    if model.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(NllError::InvalidGrid(
            "model values must be finite and >= 0".into(),
        ));
    }
    let per_station = station_bytes(shape);
    let threads = (opts.max_memory / per_station.max(1))
        .clamp(1, rayon::current_num_threads().max(1))
        .min(stations.len().max(1));
    let run = || {
        stations
            .par_iter()
            .enumerate()
            .map(|(i, sta)| sink(i, station_grid(model, geometry, phase, sta, opts)))
            .collect()
    };
    if threads >= rayon::current_num_threads() {
        return Ok(run());
    }
    // fewer stations at once: a pool of that many threads (also running
    // the stations' own parallel loops)
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| NllError::InvalidParameter(format!("thread pool: {e}")))?;
    Ok(pool.install(run))
}

fn station_grid(
    model: ArrayView3<f64>,
    geometry: &GridGeometry,
    phase: &str,
    sta: &Station,
    opts: &TimeGridOptions,
) -> Result<TimeGrid> {
    if !sta.position().iter().all(|v| v.is_finite()) {
        return Err(NllError::InvalidParameter(format!(
            "station {} has non-finite coordinates",
            sta.label
        )));
    }
    let src = match opts.mode {
        TimeGridMode::Grid2D => [geometry.origin[0], geometry.origin[1], sta.z],
        TimeGridMode::Grid3D => sta.position(),
    };
    if !geometry.contains(src) {
        return Err(NllError::OutsideGrid(format!(
            "source {} at {src:?} is not inside the model grid",
            sta.label
        )));
    }
    let igrid: [f64; 3] =
        std::array::from_fn(|a| (src[a] - geometry.origin[a]) / geometry.spacing[a]);
    let times = crate::fmm::fast_marching(model, igrid, true)?;
    let two_d = opts.mode == TimeGridMode::Grid2D;
    let angles = opts
        .angles
        .then(|| angles_from_times(times.view(), geometry.spacing, two_d));
    let (times, geom) = if two_d {
        let mut g = *geometry;
        g.shape[0] = 1;
        (times.slice(s![0..1, .., ..]).to_owned(), g)
    } else {
        (times, *geometry)
    };
    Ok(TimeGrid {
        station: sta.clone(),
        phase: phase.to_string(),
        mode: opts.mode,
        geometry: geom,
        times,
        angles,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::velocity::{Layer, ModelGridType, WaveType, vel2grid};

    fn model2d() -> (Array3<f64>, GridGeometry) {
        let g = GridGeometry::new([2, 41, 31], [0.0, 0.0, -1.0], [0.5; 3]).unwrap();
        let layers = [
            Layer::constant(-1.0, 5.0, 3.0),
            Layer::constant(6.0, 6.5, 3.7),
        ];
        (
            vel2grid(&layers, &g, WaveType::P, ModelGridType::SlowLen).unwrap(),
            g,
        )
    }

    #[test]
    fn two_d_grids() {
        let (m, g) = model2d();
        let stas = vec![
            Station {
                label: "A".into(),
                x: 3.0,
                y: 4.0,
                z: 0.0,
            },
            Station {
                label: "B".into(),
                x: -1.0,
                y: 0.0,
                z: -0.5,
            },
        ];
        let opts = TimeGridOptions {
            mode: TimeGridMode::Grid2D,
            ..Default::default()
        };
        let out = grid2time(m.view(), &g, "P", &stas, &opts).unwrap();
        assert_eq!(out.len(), 2);
        let tg = out[0].as_ref().unwrap();
        assert_eq!(tg.geometry.shape, [1, 41, 31]);
        let v = tg.view();
        // at the station
        assert!(v.travel_time(3.0, 4.0, 0.0).unwrap().abs() < 1e-12);
        // 5 km away at the same depth in the 5 km/s layer
        let t = v.travel_time(6.0, 8.0, 0.0).unwrap();
        assert!((t - 1.0).abs() < 0.01, "t = {t}");
        assert!(v.contains(6.0, 8.0, 0.0));
        assert!(!v.contains(6.0, 80.0, 0.0));
        assert!(v.travel_time(6.0, 80.0, 0.0).is_none());
        let a = v.take_off(6.0, 8.0, 2.0).unwrap();
        assert_eq!(a.azimuth, 1.0);
        assert!(a.dip > 90.0, "source below the station: ray goes up");
        assert_eq!(
            Station::from_latlon("X", 0.0, 0.0, 1.0, 0.25, &MapProjection::none()).z,
            0.75
        );
        assert!((stas[0].azimuth_from(3.0, 0.0) - 0.0).abs() < 1e-12);
        assert!((stas[0].azimuth_from(4.0, 4.0) - 270.0).abs() < 1e-12);
        // without angles
        let no = TimeGridOptions {
            angles: false,
            ..opts
        };
        let out = grid2time(m.view(), &g, "P", &stas[..1], &no).unwrap();
        assert!(out[0].as_ref().unwrap().angles.is_none());
    }

    #[test]
    fn memory_budget_and_sink() {
        let (m, g) = model2d();
        let stas: Vec<Station> = (0..6)
            .map(|i| Station {
                label: format!("S{i}"),
                x: i as f64,
                y: 0.0,
                z: 0.25 * i as f64,
            })
            .collect();
        let opts = TimeGridOptions::default();
        let all = grid2time(m.view(), &g, "P", &stas, &opts).unwrap();
        // one station at a time (budget below one station): same grids
        let one = TimeGridOptions {
            max_memory: 1,
            ..opts
        };
        let seq = grid2time(m.view(), &g, "P", &stas, &one).unwrap();
        let ok = |v: Vec<Result<TimeGrid>>| v.into_iter().map(Result::unwrap).collect::<Vec<_>>();
        assert_eq!(ok(all), ok(seq));
        // the sink sees each station once, with its index; results in order
        let seen = std::sync::Mutex::new(Vec::new());
        let labels = grid2time_each(m.view(), &g, "P", &stas, &one, |i, r| {
            seen.lock().unwrap().push(i);
            r.unwrap().station.label
        })
        .unwrap();
        assert_eq!(labels, ["S0", "S1", "S2", "S3", "S4", "S5"]);
        let mut seen = seen.into_inner().unwrap();
        seen.sort_unstable();
        assert_eq!(seen, [0, 1, 2, 3, 4, 5]);
        // no stations
        assert!(grid2time(m.view(), &g, "P", &[], &one).unwrap().is_empty());
        // the budget counts the refined grid: on a small model it dominates
        assert_eq!(
            station_bytes([14, 14, 14]),
            14 * 14 * 14 * WORK_BYTES_PER_NODE + 53 * 53 * 53 * (8 + WORK_BYTES_PER_NODE)
        );
    }

    #[test]
    fn errors() {
        let (m, g) = model2d();
        let opts2 = TimeGridOptions {
            mode: TimeGridMode::Grid2D,
            ..Default::default()
        };
        // one station outside the grid fails alone (Grid2Time goes on)
        let stas = vec![
            Station {
                label: "DEEP".into(),
                x: 0.0,
                y: 0.0,
                z: 100.0,
            },
            Station {
                label: "OK".into(),
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
        ];
        let mut stas = stas;
        stas.push(Station {
            label: "NAN".into(),
            x: f64::NAN,
            y: 0.0,
            z: 0.0,
        });
        let out = grid2time(m.view(), &g, "P", &stas, &opts2).unwrap();
        assert!(matches!(out[0], Err(NllError::OutsideGrid(_))));
        assert!(out[1].is_ok());
        // 2D grids ignore x and y, but non-finite coordinates still fail
        assert!(matches!(out[2], Err(NllError::InvalidParameter(_))));
        let sta = &stas[1..];
        let mut g2 = g;
        g2.shape = [3, 41, 31];
        assert!(grid2time(m.view(), &g2, "P", sta, &opts2).is_err());
        let m3 = Array3::from_elem((3, 41, 31), 0.1);
        assert!(grid2time(m3.view(), &g2, "P", sta, &opts2).is_err());
        let mut g3 = g;
        g3.spacing = [0.5, 0.5, 1.0];
        assert!(grid2time(m.view(), &g3, "P", sta, &opts2).is_err());
        for v in [f64::NAN, -1.0] {
            let mut bad = m.clone();
            bad[[0, 0, 0]] = v;
            assert!(grid2time(bad.view(), &g, "P", sta, &opts2).is_err());
        }
        let flat = Array3::from_elem((2, 1, 31), 0.1);
        let gf = GridGeometry::new([2, 1, 31], [0.0; 3], [0.5; 3]).unwrap();
        assert!(grid2time(flat.view(), &gf, "P", sta, &opts2).is_err());
        let gbig = GridGeometry::new([2, 1 << 14, 1 << 14], [0.0; 3], [0.5; 3]).unwrap();
        assert!(grid2time(m.view(), &gbig, "P", sta, &opts2).is_err());
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use crate::velocity::{Layer, ModelGridType, WaveType, vel2grid};

    /// One station on a 241 x 241 x 81 grid (0.5 km); run with
    /// `--ignored --nocapture` (timing) under `/usr/bin/time -v` (memory).
    #[test]
    #[ignore]
    fn bench_grid2time_3d() {
        let n: usize = std::env::var("BENCH_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(241);
        let o = -((n - 1) as f64) / 4.0;
        let g = GridGeometry::new([n, n, 81], [o, o, -1.0], [0.5; 3]).unwrap();
        let layers = [
            Layer::constant(-1.0, 5.0, 3.0),
            Layer::constant(4.0, 6.0, 3.5),
            Layer::constant(15.0, 6.6, 3.8),
            Layer::constant(30.0, 8.0, 4.6),
        ];
        let model = vel2grid(&layers, &g, WaveType::P, ModelGridType::SlowLen).unwrap();
        let sta = Station {
            label: "S".into(),
            x: 1.3,
            y: -2.2,
            z: 0.0,
        };
        let opts = TimeGridOptions {
            mode: TimeGridMode::Grid3D,
            ..Default::default()
        };
        let t0 = std::time::Instant::now();
        let out = grid2time(model.view(), &g, "P", std::slice::from_ref(&sta), &opts).unwrap();
        let tg = out.into_iter().next().unwrap().unwrap();
        eprintln!(
            "grid2time 3D {n}x{n}x81: {:.2} s",
            t0.elapsed().as_secs_f64()
        );
        assert!(tg.times.iter().all(|v| v.is_finite()));
    }
}
