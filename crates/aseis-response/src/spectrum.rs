//! Response spectra of many responses on one grid, each distinct stage
//! shape evaluated once.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;

use rayon::prelude::*;

use crate::error::{ResponseError, Result};
use crate::grid::Grid;
use crate::model::{C, Response};
use crate::plan::{Options, Plan, plan};
use crate::shape::{Shape, cdiv};

/// Most values (responses times frequencies) [`spectra`] returns (16 GiB).
pub const MAX_VALUES: usize = 1 << 30;

/// Plans of many responses with their distinct shapes.
#[derive(Debug)]
pub struct Plans {
    /// One plan per response.
    pub plans: Vec<Plan>,
    /// The distinct shapes.
    pub shapes: Vec<Shape>,
    /// For each response, the indices of its shapes in [`Plans::shapes`].
    pub shape_ids: Vec<Vec<usize>>,
}

impl Plans {
    /// The plans of `responses`; the error of the first failing response
    /// (tagged with its index).
    pub fn new(responses: &[Response], opts: &Options) -> Result<Self> {
        let mut plans = Vec::with_capacity(responses.len());
        for (i, r) in responses.iter().enumerate() {
            plans.push(plan(r, opts).map_err(|e| e.at_response(i))?);
        }
        Ok(Self::from_plans(plans))
    }

    /// `plans` with their shapes moved into the distinct [`Plans::shapes`].
    #[must_use]
    pub fn from_plans(mut plans: Vec<Plan>) -> Self {
        let mut index: HashMap<Vec<u64>, usize> = HashMap::new();
        let mut shapes = Vec::new();
        let mut shape_ids = Vec::with_capacity(plans.len());
        for p in &mut plans {
            let ids = std::mem::take(&mut p.shapes)
                .into_iter()
                .map(|s| {
                    *index.entry(s.key()).or_insert_with(|| {
                        shapes.push(s);
                        shapes.len() - 1
                    })
                })
                .collect();
            shape_ids.push(ids);
        }
        Self {
            plans,
            shapes,
            shape_ids,
        }
    }

    /// The shapes of plan `i`.
    #[must_use]
    pub fn shapes_of(&self, i: usize) -> Vec<&Shape> {
        self.shape_ids[i].iter().map(|&k| &self.shapes[k]).collect()
    }
}

/// Multiplies `h` by `(2 pi i f)^power` (dividing for a negative power,
/// with 0 at 0 Hz).
pub fn convert(h: &mut [C], frequencies: &[f64], power: i32) {
    if power == 0 {
        return;
    }
    for (z, &f) in h.iter_mut().zip(frequencies) {
        let w = C::new(0.0, 2.0 * PI * f);
        if power > 0 {
            for _ in 0..power {
                *z *= w;
            }
        } else if f == 0.0 {
            *z = C::new(0.0, 0.0);
        } else {
            for _ in 0..-power {
                *z = cdiv(*z, w);
            }
        }
    }
}

/// `prod(shapes) * (2 pi i f)^power` on `grid`, times `scalar`.
pub fn product(shapes: &[&[C]], scalar: f64, power: i32, grid: &Grid<'_>) -> Vec<C> {
    let mut h = vec![C::new(scalar, 0.0); grid.len()];
    for s in shapes {
        for (z, v) in h.iter_mut().zip(s.iter()) {
            *z *= v;
        }
    }
    convert(&mut h, grid.frequencies(), power);
    h
}

/// Diagnostics of one evaluated response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Diagnostics {
    /// See [`Plan::sensitivity_mismatch`].
    pub sensitivity_mismatch: bool,
    /// See [`Plan::polynomial_offset`].
    pub polynomial_offset: bool,
    /// A response list is evaluated outside its frequencies (ObsPy warns):
    /// below its lowest at the lowest positive grid frequency, or above its
    /// highest.
    pub list_extrapolated: bool,
}

/// The lowest positive and the highest frequency of `f` (infinite when
/// there are none), as ObsPy's response-list warning compares them.
#[must_use]
pub fn span(f: &[f64]) -> (f64, f64) {
    let lowest = f
        .iter()
        .copied()
        .filter(|&v| v > 0.0)
        .fold(f64::INFINITY, f64::min);
    let highest = f.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (lowest, highest)
}

impl Diagnostics {
    /// The diagnostics of plan `p` with shapes `shapes` on a grid of
    /// [`span`] `(lowest, highest)`.
    #[must_use]
    pub fn of(p: &Plan, shapes: &[&Shape], (lowest, highest): (f64, f64)) -> Self {
        let list_extrapolated = shapes
            .iter()
            .filter_map(|s| s.list_range())
            .any(|(lo, hi)| (lowest.is_finite() && lowest < lo) || highest > hi);
        Self {
            sensitivity_mismatch: p.sensitivity_mismatch,
            polynomial_offset: p.polynomial_offset,
            list_extrapolated,
        }
    }
}

/// The spectra of `responses` on `grid` (one row of `grid.len()` values per
/// response, row-major) and their diagnostics. Distinct shapes are
/// evaluated once; with `parallel`, shapes and rows are computed in the
/// current rayon pool (the results do not depend on it).
pub fn spectra(
    responses: &[Response],
    grid: &Grid<'_>,
    opts: &Options,
    parallel: bool,
) -> Result<(Vec<C>, Vec<Diagnostics>)> {
    let total = responses
        .len()
        .checked_mul(grid.len())
        .filter(|&n| n <= MAX_VALUES);
    if total.is_none() {
        return Err(ResponseError::invalid(format!(
            "{} responses at {} frequencies exceed {MAX_VALUES} values",
            responses.len(),
            grid.len()
        )));
    }
    let plans = Plans::new(responses, opts)?;
    let eval = |s: &Shape| Arc::new(s.on(grid));
    let values: Vec<Arc<Vec<C>>> = if parallel {
        plans.shapes.par_iter().map(eval).collect()
    } else {
        plans.shapes.iter().map(eval).collect()
    };
    let row = |i: usize| {
        let ids = &plans.shape_ids[i];
        let parts: Vec<&[C]> = ids.iter().map(|&k| values[k].as_slice()).collect();
        product(&parts, plans.plans[i].scalar, plans.plans[i].power, grid)
    };
    let rows: Vec<Vec<C>> = if parallel {
        (0..responses.len()).into_par_iter().map(row).collect()
    } else {
        (0..responses.len()).map(row).collect()
    };
    let bounds = span(grid.frequencies());
    let diagnostics = (0..responses.len())
        .map(|i| Diagnostics::of(&plans.plans[i], &plans.shapes_of(i), bounds))
        .collect();
    Ok((rows.concat(), diagnostics))
}
