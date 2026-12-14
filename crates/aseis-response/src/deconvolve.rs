//! ``Trace.remove_response`` on many traces: ObsPy's pipeline (float64,
//! demean, SAC cosine taper, real FFT of ObsPy's length, pre-filter, water
//! level, Nyquist magnitude, inverse FFT), with each distinct inverted
//! response computed once and shared by every trace that needs it.
//!
//! A response is a scalar times shapes ([`crate::plan`]); the inverse
//! spectrum is computed for the shapes (a "key": shapes, unit conversion
//! and frequency grid), and each trace divides by its own scalar. The water
//! level scales with the response, so this equals inverting the whole
//! response (to rounding). Traces run in key order and an inverse spectrum
//! is dropped after its last trace, so memory stays near one spectrum per
//! thread however many distinct responses there are.

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use aseis_waveform::nfft::npts_to_nfft;
use aseis_waveform::sum::mean;
use aseis_waveform::window::cosine_taper_apply;
use rayon::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::error::{ResponseError, Result};
use crate::grid::Grid;
use crate::model::{C, Response};
use crate::plan::{Options, plan};
use crate::shape::cdiv;
use crate::spectrum::{Diagnostics, Plans, product, span};

/// Bytes of stage spectra kept for sharing between distinct responses.
pub const SHAPE_CACHE_BYTES: usize = 1 << 30;

/// The FFT buffers of the traces processed at the same time take at most
/// about this many bytes (but at least two traces run at once). Long FFTs
/// are bound by memory bandwidth: past a few concurrent ones, more threads
/// only evict each other's buffers from the caches and the whole call gets
/// slower (1000 one-hour traces at 100 Hz on 8 cores: 4.4 s on 4 threads,
/// 7.3 s on 16). Only the scheduling changes, not the results.
pub const CONCURRENT_FFT_BYTES: usize = 64 << 20;

/// Bytes of the buffers one trace with an FFT of `nfft` points uses.
fn fft_bytes(nfft: usize) -> usize {
    // Input (f64), spectrum (complex, nfft / 2 + 1) and scratch (complex,
    // up to the spectrum's length).
    nfft.saturating_mul(3 * size_of::<f64>())
}

/// A counting semaphore bounding the traces processed at once.
struct Permits {
    free: Mutex<usize>,
    released: Condvar,
}

impl Permits {
    fn new(n: usize) -> Self {
        Self {
            free: Mutex::new(n),
            released: Condvar::new(),
        }
    }

    fn acquire(&self) {
        let mut free = lock(&self.free);
        while *free == 0 {
            free = self
                .released
                .wait(free)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *free -= 1;
    }

    fn release(&self) {
        *lock(&self.free) += 1;
        self.released.notify_one();
    }
}

/// The parameters of ``Trace.remove_response``.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemoveOptions {
    /// Output units and stage selection.
    pub eval: Options,
    /// Water level in dB below the response's peak (``None``: plain
    /// inversion with 0 at 0 Hz).
    pub water_level: Option<f64>,
    /// Corner frequencies of the frequency-domain cosine taper.
    pub pre_filt: Option<[f64; 4]>,
    /// Subtract the mean first.
    pub zero_mean: bool,
    /// Apply a SAC cosine taper first.
    pub taper: bool,
    /// The tapered fraction of the trace (both ends together).
    pub taper_fraction: f64,
}

impl Default for RemoveOptions {
    fn default() -> Self {
        Self {
            eval: Options::default(),
            water_level: Some(60.0),
            pre_filt: None,
            zero_mean: true,
            taper: true,
            taper_fraction: 0.05,
        }
    }
}

impl RemoveOptions {
    /// Checks the parameters (aseis checks what ObsPy would compute NaNs
    /// from or fail on halfway).
    pub fn validate(&self) -> Result<()> {
        if let Some(w) = self.water_level
            && !w.is_finite()
        {
            return Err(ResponseError::invalid(format!(
                "water_level must be finite or None, got {w}"
            )));
        }
        if let Some([f1, f2, f3, f4]) = self.pre_filt
            && !([f1, f2, f3, f4].iter().all(|f| f.is_finite()) && f1 < f2 && f2 <= f3 && f3 < f4)
        {
            return Err(ResponseError::invalid(format!(
                "pre_filt must be four finite frequencies f1 < f2 <= f3 < f4, got \
                 ({f1}, {f2}, {f3}, {f4})"
            )));
        }
        if self.taper && !(0.0..=1.0).contains(&self.taper_fraction) {
            return Err(ResponseError::invalid(format!(
                "taper_fraction must be between 0 and 1, got {}",
                self.taper_fraction
            )));
        }
        Ok(())
    }
}

/// A trace to process: its response, number of samples and sample interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TraceSpec {
    /// Index of the trace's response.
    pub response: usize,
    /// Number of samples.
    pub npts: usize,
    /// Sample interval in seconds.
    pub delta: f64,
}

/// What an inverse spectrum depends on.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Key {
    shapes: Vec<usize>,
    power: i32,
    grid: usize,
    /// The response's scalar when it cannot be divided out (0 or not
    /// finite), as bits.
    folded: Option<u64>,
}

/// An inverse spectrum while traces still need it.
#[derive(Debug, Default)]
struct Slot {
    inverse: Option<Arc<Vec<C>>>,
    remaining: usize,
}

/// FFT buffers of one trace at a time, reused by the next trace (large
/// allocations freed and made again per trace would cost page faults and
/// memory bandwidth on every thread).
#[derive(Default)]
struct Workspace {
    buf: Vec<f64>,
    spec: Vec<C>,
    scratch: Vec<C>,
}

type Forward = Arc<dyn RealToComplex<f64>>;
type Inverse = Arc<dyn ComplexToReal<f64>>;

/// A prepared ``remove_response`` of many traces.
pub struct Removal {
    opts: RemoveOptions,
    plans: Plans,
    grids: Vec<(Grid<'static>, usize)>,
    keys: Vec<Key>,
    trace_key: Vec<usize>,
    multiplier: Vec<f64>,
    slots: Vec<Mutex<Slot>>,
    /// Shared stage spectra, by (shape, grid).
    cached: HashMap<(usize, usize), Arc<Vec<C>>>,
    ffts: HashMap<usize, (Forward, Inverse)>,
    diagnostics: Vec<Diagnostics>,
    /// Idle workspaces (at most one per thread that processed a trace).
    workspaces: Mutex<Vec<Workspace>>,
    /// Bounds the traces processed at once ([`CONCURRENT_FFT_BYTES`]).
    permits: Permits,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// ObsPy's ``invert_spectrum`` (water level `wl` dB below the peak), or
/// plain inversion with 0 at 0 Hz.
fn invert(h: &mut [C], water_level: Option<f64>) {
    let one = C::new(1.0, 0.0);
    let Some(wl) = water_level else {
        if let Some(z) = h.first_mut() {
            *z = C::new(0.0, 0.0);
        }
        for z in h.iter_mut().skip(1) {
            *z = cdiv(one, *z);
        }
        return;
    };
    // np.abs(spec).max() (NaN propagates).
    let peak = h.iter().fold(f64::NEG_INFINITY, |m, z| {
        let a = z.norm();
        if m.is_nan() || a.is_nan() {
            f64::NAN
        } else {
            m.max(a)
        }
    });
    let swamp = peak * 10f64.powf(-wl / 20.0);
    for z in h.iter_mut() {
        let len = z.norm();
        if len < swamp && len > 0.0 {
            *z *= swamp / len;
        }
        // NaN stays NaN (neither branch, as in ObsPy).
        let len = z.norm();
        if len > 0.0 {
            *z = cdiv(one, *z);
        } else if len == 0.0 {
            *z = C::new(0.0, 0.0);
        }
    }
}

/// ObsPy's ``cosine_sac_taper(freqs, flimit)`` (later ranges overwrite
/// earlier ones, as its numpy assignments do).
fn sac_taper(f: f64, [f1, f2, f3, f4]: [f64; 4]) -> f64 {
    use std::f64::consts::PI;
    let mut t = 0.0;
    if f1 <= f && f <= f2 {
        t = 0.5 * (1.0 - (PI * (f - f1) / (f2 - f1)).cos());
    }
    if f2 < f && f < f3 {
        t = 1.0;
    }
    if f3 <= f && f <= f4 {
        t = 0.5 * (1.0 + (PI * (f - f3) / (f4 - f3)).cos());
    }
    t
}

impl Removal {
    /// Checks everything and plans the work; nothing is computed yet. An
    /// error names the first failing trace (a response's error, the first
    /// trace that uses it).
    pub fn new(responses: &[Response], traces: &[TraceSpec], opts: &RemoveOptions) -> Result<Self> {
        opts.validate()?;
        let mut grid_index: HashMap<(usize, u64), usize> = HashMap::new();
        let mut grids: Vec<(Grid<'static>, usize)> = Vec::new();
        let mut trace_grid = Vec::with_capacity(traces.len());
        let mut plan_of: Vec<Option<usize>> = vec![None; responses.len()];
        let mut plans = Vec::new();
        let mut plan_response = Vec::new();
        for (t, spec) in traces.iter().enumerate() {
            let err = |m: String| ResponseError::Trace {
                index: t,
                message: m,
            };
            if spec.response >= responses.len() {
                return Err(err(format!(
                    "response index {} out of range for {} responses",
                    spec.response,
                    responses.len()
                )));
            }
            if spec.npts == 0 {
                return Err(err("the trace has no samples".into()));
            }
            let nfft =
                npts_to_nfft(spec.npts).ok_or_else(|| err("the trace is too long".into()))?;
            let g = match grid_index.get(&(nfft, spec.delta.to_bits())) {
                Some(&g) => g,
                None => {
                    let grid = Grid::fft(spec.delta, nfft).map_err(|e| err(e.message().into()))?;
                    grids.push((grid, nfft));
                    grid_index.insert((nfft, spec.delta.to_bits()), grids.len() - 1);
                    grids.len() - 1
                }
            };
            trace_grid.push(g);
            if plan_of[spec.response].is_none() {
                let p = plan(&responses[spec.response], &opts.eval)
                    .map_err(|e| err(e.message().into()))?;
                plans.push(p);
                plan_response.push(spec.response);
                plan_of[spec.response] = Some(plans.len() - 1);
            }
        }
        let plans = Plans::from_plans(plans);
        let mut key_index: HashMap<Key, usize> = HashMap::new();
        let mut keys = Vec::new();
        let mut trace_key = Vec::with_capacity(traces.len());
        let mut multiplier = Vec::with_capacity(traces.len());
        let mut diagnostics = Vec::with_capacity(traces.len());
        let spans: Vec<(f64, f64)> = grids.iter().map(|(g, _)| span(g.frequencies())).collect();
        for (t, spec) in traces.iter().enumerate() {
            let p = plan_of[spec.response].expect("planned above");
            let plan = &plans.plans[p];
            let nfft = grids[trace_grid[t]].1 as f64;
            let divisible = plan.scalar.is_finite() && plan.scalar != 0.0;
            let key = Key {
                shapes: plans.shape_ids[p].clone(),
                power: plan.power,
                grid: trace_grid[t],
                folded: (!divisible).then_some(plan.scalar.to_bits()),
            };
            let k = *key_index.entry(key.clone()).or_insert_with(|| {
                keys.push(key);
                keys.len() - 1
            });
            trace_key.push(k);
            multiplier.push(if divisible {
                1.0 / plan.scalar / nfft
            } else {
                1.0 / nfft
            });
            diagnostics.push(Diagnostics::of(
                plan,
                &plans.shapes_of(p),
                spans[trace_grid[t]],
            ));
        }
        let mut slots: Vec<Mutex<Slot>> = keys.iter().map(|_| Mutex::default()).collect();
        for &k in &trace_key {
            slots[k]
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner)
                .remaining += 1;
        }
        let largest = grids.iter().map(|(_, nfft)| *nfft).max().unwrap_or(0);
        let concurrent = (CONCURRENT_FFT_BYTES / fft_bytes(largest).max(1)).max(2);
        let mut planner = RealFftPlanner::<f64>::new();
        let mut ffts = HashMap::new();
        for (_, nfft) in &grids {
            ffts.entry(*nfft).or_insert_with(|| {
                (
                    planner.plan_fft_forward(*nfft),
                    planner.plan_fft_inverse(*nfft),
                )
            });
        }
        Ok(Self {
            opts: *opts,
            plans,
            grids,
            keys,
            trace_key,
            multiplier,
            slots,
            cached: HashMap::new(),
            ffts,
            diagnostics,
            workspaces: Mutex::default(),
            permits: Permits::new(concurrent),
        })
    }

    /// The order to process traces in (by inverse spectrum), so that each
    /// spectrum is needed by one stretch of traces.
    #[must_use]
    pub fn order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.trace_key.len()).collect();
        order.sort_by_key(|&t| self.trace_key[t]);
        order
    }

    /// The diagnostics of each trace's response on its grid.
    #[must_use]
    pub fn diagnostics(&self) -> &[Diagnostics] {
        &self.diagnostics
    }

    /// Evaluates the stage spectra worth sharing: all of them when they fit
    /// in [`SHAPE_CACHE_BYTES`], else those used by several inverse
    /// spectra (in order, while they fit). With `parallel`, in the current
    /// rayon pool.
    pub fn precompute(&mut self, parallel: bool) {
        let mut uses: HashMap<(usize, usize), usize> = HashMap::new();
        let mut pairs = Vec::new();
        for key in &self.keys {
            for &s in &key.shapes {
                let n = uses.entry((s, key.grid)).or_insert(0);
                if *n == 0 {
                    pairs.push((s, key.grid));
                }
                *n += 1;
            }
        }
        let bytes = |&(_, g): &(usize, usize)| self.grids[g].0.len() * size_of::<C>();
        let total: usize = pairs.iter().map(bytes).sum();
        if total > SHAPE_CACHE_BYTES {
            let mut budget = SHAPE_CACHE_BYTES;
            pairs.retain(|p| {
                let b = bytes(p);
                let keep = uses[p] > 1 && b <= budget;
                if keep {
                    budget -= b;
                }
                keep
            });
        }
        let eval = |&(s, g): &(usize, usize)| {
            ((s, g), Arc::new(self.plans.shapes[s].on(&self.grids[g].0)))
        };
        self.cached = if parallel {
            pairs.par_iter().map(eval).collect()
        } else {
            pairs.iter().map(eval).collect()
        };
    }

    /// The inverse spectrum of key `k`, computed on first use.
    fn inverse(&self, k: usize) -> Arc<Vec<C>> {
        let mut slot = lock(&self.slots[k]);
        if let Some(inv) = &slot.inverse {
            return Arc::clone(inv);
        }
        let key = &self.keys[k];
        let grid = &self.grids[key.grid].0;
        let owned: Vec<Arc<Vec<C>>> = key
            .shapes
            .iter()
            .map(|&s| {
                self.cached
                    .get(&(s, key.grid))
                    .cloned()
                    .unwrap_or_else(|| Arc::new(self.plans.shapes[s].on(grid)))
            })
            .collect();
        let parts: Vec<&[C]> = owned.iter().map(|v| v.as_slice()).collect();
        let scalar = key.folded.map_or(1.0, f64::from_bits);
        let mut h = product(&parts, scalar, key.power, grid);
        invert(&mut h, self.opts.water_level);
        if let Some(limits) = self.opts.pre_filt {
            for (z, &f) in h.iter_mut().zip(grid.frequencies()) {
                *z *= sac_taper(f, limits);
            }
        }
        let inv = Arc::new(h);
        slot.inverse = Some(Arc::clone(&inv));
        inv
    }

    /// Releases trace's use of key `k`; the last use drops the spectrum.
    fn release(&self, k: usize) {
        let mut slot = lock(&self.slots[k]);
        slot.remaining = slot.remaining.saturating_sub(1);
        if slot.remaining == 0 {
            slot.inverse = None;
        }
    }

    /// Removes the response from trace `t`, whose float64 samples `data`
    /// (as many as the trace's `npts`) are replaced by the result.
    pub fn process(&self, t: usize, data: &mut [f64]) {
        let k = self.trace_key[t];
        let (grid, nfft) = &self.grids[self.keys[k].grid];
        let n = data.len();
        assert!(
            n > 0 && npts_to_nfft(n) == Some(*nfft),
            "trace {t} has another length"
        );
        // Nothing from here to the release may use rayon: a thread waiting
        // in a rayon join could steal another trace and block on a permit.
        self.permits.acquire();
        let inv = self.inverse(k);
        if self.opts.zero_mean {
            let m = mean(data);
            data.iter_mut().for_each(|x| *x -= m);
        }
        if self.opts.taper {
            cosine_taper_apply(data, self.opts.taper_fraction, false, true);
        }
        let (forward, backward) = &self.ffts[nfft];
        let mut ws = lock(&self.workspaces).pop().unwrap_or_default();
        let Workspace { buf, spec, scratch } = &mut ws;
        buf.clear();
        buf.extend_from_slice(data);
        buf.resize(*nfft, 0.0);
        spec.resize(nfft / 2 + 1, C::new(0.0, 0.0));
        let scratch_len = forward.get_scratch_len().max(backward.get_scratch_len());
        scratch.resize(scratch_len, C::new(0.0, 0.0));
        forward
            .process_with_scratch(buf, spec, &mut scratch[..forward.get_scratch_len()])
            .expect("buffer lengths from the plan");
        let mult = self.multiplier[t];
        for (z, v) in spec.iter_mut().zip(inv.iter()) {
            *z = *z * v * mult;
        }
        debug_assert_eq!(spec.len(), grid.len());
        let last = spec.len() - 1;
        spec[last] = C::new(spec[last].norm(), 0.0);
        spec[0].im = 0.0;
        drop(inv);
        self.release(k);
        backward
            .process_with_scratch(spec, buf, &mut scratch[..backward.get_scratch_len()])
            .expect("buffer lengths from the plan, zero imaginary ends");
        data.copy_from_slice(&buf[..n]);
        lock(&self.workspaces).push(ws);
        self.permits.release();
    }
}

/// [`Removal`] of every trace in `data` (one float64 vector per trace),
/// with `parallel` in the current rayon pool.
pub fn remove_response(
    responses: &[Response],
    traces: &[TraceSpec],
    data: &mut [Vec<f64>],
    opts: &RemoveOptions,
    parallel: bool,
) -> Result<Vec<Diagnostics>> {
    if data.len() != traces.len() || data.iter().zip(traces).any(|(d, s)| d.len() != s.npts) {
        return Err(ResponseError::invalid(
            "the data do not match the trace specifications",
        ));
    }
    let mut removal = Removal::new(responses, traces, opts)?;
    removal.precompute(parallel);
    let mut work: Vec<(usize, &mut Vec<f64>)> = data.iter_mut().enumerate().collect();
    let order = removal.order();
    let mut ordered: Vec<Option<(usize, &mut Vec<f64>)>> = work.drain(..).map(Some).collect();
    let mut queue: Vec<(usize, &mut Vec<f64>)> = order
        .iter()
        .map(|&t| ordered[t].take().expect("each trace once"))
        .collect();
    let run = |(t, d): &mut (usize, &mut Vec<f64>)| removal.process(*t, d);
    if parallel {
        queue.par_iter_mut().for_each(run);
    } else {
        queue.iter_mut().for_each(run);
    }
    Ok(removal.diagnostics().to_vec())
}
