//! NonLinLoc: probabilistic, non-linear earthquake location.
//!
//! A Rust port of the core of NonLinLoc (Vel2Grid, Grid2Time and NLLoc).
//!
//! Original software and copyright:
//!
//! * NonLinLoc, Copyright (C) 1999-2026 Anthony Lomax (ALomax Scientific,
//!   <http://alomax.net/nlloc>) and contributors, distributed under the
//!   GNU General Public License, version 3.
//! * Map projections adapted by A. Lomax from GMT (`map_project.c`,
//!   "Copyright (c) 1991-1995 by P. Wessel and W. H. F. Smith. See README
//!   file for copying and redistribution conditions").
//!
//! The travel-time solver ([`fmm`]) is an independent fast-marching
//! implementation, validated against NonLinLoc's C Grid2Time and analytic
//! solutions.
//!
//! This port is distributed under the GNU General Public License, version 3.
//! Deliberate differences from the original are listed in `PORTING.md`.
//!
//! # Pipeline
//!
//! 1. [`velocity::vel2grid`] builds a model grid from a 1D layered model.
//! 2. [`grid2time::grid2time`] computes travel-time (and take-off angle)
//!    grids for each station (fast marching).
//! 3. [`locate::locate`] locates events with the oct-tree or grid search,
//!    reading borrowed `f32` or `f64` travel-time grids
//!    ([`grid::TravelTimeGrid`]).
//!
//! No file I/O is needed. [`io`] reads and writes NonLinLoc grid and
//! scatter files, [`hyp`] the hypocenter-phase format, [`control`] control
//! files and [`obs`] NLLOC_OBS picks, for interoperability.

pub mod angles;
mod cfmt;
pub mod control;
pub mod error;
pub mod fmm;
pub mod geometry;
pub mod grid;
pub mod grid2time;
pub mod hyp;
pub mod interp;
pub mod io;
pub mod locate;
pub mod obs;
pub mod projection;
pub mod time;
pub mod velocity;

pub use error::{NllError, Result};
pub use geometry::GridGeometry;
pub use grid::{GridValues, MAX_GRID_NODES, TravelTimeGrid};
pub use grid2time::{Station, TimeGrid, TimeGridMode, TimeGridOptions, grid2time};
pub use locate::{
    DropReason, DuplicatePolicy, EventLocation, Events, Exclude, Gaussian, Gaussian2, IgnoreReason,
    LocateConfig, LocatedArrival, Locations, Method, OctTreeParams, Picks, Reason, Search,
    StationDelay, Status, locate, locate_events,
};
pub use obs::{Arrival, ObsOptions, Observations, PhaseIds, PickColumns, parse_nlloc_obs};
pub use projection::MapProjection;
pub use velocity::{Layer, ModelGridType, WaveType, vel2grid};
