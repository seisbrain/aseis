//! First-arrival eikonal solver: fast marching on a cell-slowness
//! grid with factored, second-order upwind updates.
//!
//! Methods (see `PORTING.md` for references):
//!
//! * Fast marching ordering (Sethian, 1996): nodes are accepted in order of
//!   increasing time from a 4-ary heap with decrease-key; each acceptance
//!   updates the tentative times of the node's six neighbours.
//! * Multiplicative factorization (Fomel, Luo & Zhao, 2009; Treister &
//!   Haber, 2016): `T = tau * d` with `d` the distance to the source, so the
//!   point-source singularity is carried by `d` and the upwind differences
//!   act on the smooth factor `tau`. In a homogeneous region `tau` is
//!   constant and the updates are exact. Where the upwind `tau` differs
//!   from the cell slowness by more than [`FACTOR_RANGE`] (fronts refracted
//!   through much faster or slower cells), the factorization amplifies the
//!   stencil error and the update is unfactored.
//! * Second-order one-sided differences where the two upwind nodes are
//!   accepted (Sethian, 1999; Rickett & Fomel, 1999), first order
//!   otherwise.
//! * Cell slowness, as in NonLinLoc's Grid2Time: value `hs[i, j, k]` is the
//!   slowness times spacing of the cell between nodes `i..i+1`, `j..j+1`,
//!   `k..k+1`. A node's tentative time is the minimum over the updates
//!   through each cell around it (Huygens' principle) and the straight
//!   paths along its cell edges at the fastest adjacent cell's slowness,
//!   which carry head waves along velocity interfaces.
//! * Source: the nodes of the cell(s) containing the source get the exact
//!   time through that cell; the box of cells around the source is solved
//!   first on a grid 4 times finer, whose times seed the box.
//!
//! Accuracy: exact (to float32 rounding) in homogeneous media; first order
//! in the cell size where fronts cross (direct and head waves), with times
//! up to about 0.02 s early on a 0.5 km grid for layered models (0.05 s at
//! a 1:5 velocity contrast). `tests/accuracy.rs` compares it with the
//! analytic solutions and with the original Grid2Time.

use ndarray::{Array3, ArrayView3};

use crate::error::{NllError, Result};

/// Min-heap of nodes keyed by their time (ties broken by index, so
/// the order is deterministic), with decrease-key: each node is in the
/// heap at most once. It also holds each node's state.
struct Heap {
    /// `(time, node)` entries.
    entries: Vec<(f32, u32)>,
    /// Per node: position in `entries` (a trial node), [`FAR`] (no time
    /// yet) or [`DONE`] (accepted).
    pos: Vec<u32>,
}

/// Children per heap node (a 4-ary heap is shallower than a binary one
/// and its children share a cache line).
const ARITY: usize = 4;

/// Node without a time.
const FAR: u32 = u32::MAX;
/// Accepted node.
const DONE: u32 = u32::MAX - 1;

#[inline]
fn before(a: (f32, u32), b: (f32, u32)) -> bool {
    a.0 < b.0 || (a.0 == b.0 && a.1 < b.1)
}

impl Heap {
    fn new(len: usize) -> Self {
        Self {
            entries: Vec::new(),
            pos: vec![FAR; len],
        }
    }

    /// Insert node `i` with time `t`, or move it up to its new, earlier
    /// time.
    fn push_or_decrease(&mut self, t: f32, i: u32) {
        let e = (t, i);
        let mut k = match self.pos[i as usize] {
            FAR => {
                self.entries.push(e);
                self.entries.len() - 1
            }
            k => k as usize,
        };
        while k > 0 {
            let parent = (k - 1) / ARITY;
            let p = self.entries[parent];
            if !before(e, p) {
                break;
            }
            self.entries[k] = p;
            self.pos[p.1 as usize] = k as u32;
            k = parent;
        }
        self.entries[k] = e;
        self.pos[i as usize] = k as u32;
    }

    /// Remove the earliest node and mark it accepted.
    fn pop(&mut self) -> Option<u32> {
        let top = self.entries.first()?.1;
        self.pos[top as usize] = DONE;
        let last = self.entries.pop().expect("not empty");
        let n = self.entries.len();
        if n > 0 {
            let mut k = 0;
            loop {
                let l = ARITY * k + 1;
                if l >= n {
                    break;
                }
                let mut c = l;
                for j in l + 1..(l + ARITY).min(n) {
                    if before(self.entries[j], self.entries[c]) {
                        c = j;
                    }
                }
                let child = self.entries[c];
                if !before(child, last) {
                    break;
                }
                self.entries[k] = child;
                self.pos[child.1 as usize] = k as u32;
                k = c;
            }
            self.entries[k] = last;
            self.pos[last.1 as usize] = k as u32;
        }
        Some(top)
    }
}

struct Marcher<'a> {
    /// Cell slowness in standard layout (indexed like the nodes).
    hs: &'a [f64],
    n: [i64; 3],
    /// Strides of `hs` and of the node arrays (standard layout).
    stride: [i64; 3],
    src: [f64; 3],
    /// Per node: the time, stored in single precision as in NonLinLoc's
    /// grids, and the factor `tau = T / d` (at a source node: the slowness
    /// of the source cells, or NaN on a refined grid).
    tt: Vec<[f32; 2]>,
    heap: Heap,
    /// Nodes `lo..=hi` whose times come from a refined grid and are final.
    frozen: Option<([i64; 3], [i64; 3])>,
    second_order: bool,
}

/// First-arrival times (s) at the nodes from a point source.
///
/// * `hs`: slowness times node spacing (`SLOW_LEN`), shape `(nx, ny, nz)`,
///   finite and non-negative. Value `[i, j, k]` belongs to the cell between
///   nodes `i..i+1`, `j..j+1`, `k..k+1`; the last index along each axis is
///   not used.
/// * `source`: source position in grid-index units (each in `[0, n-1]`).
/// * `second_order`: use second-order differences where possible.
///
/// Times are computed in double precision and stored in single precision
/// (as NonLinLoc's time grids); the working memory is 13 bytes per node
/// besides the times (and a standard-layout copy of `hs` if it is not in
/// that layout).
pub fn fast_marching(
    hs: ArrayView3<f64>,
    source: [f64; 3],
    second_order: bool,
) -> Result<Array3<f32>> {
    let (nx, ny, nz) = hs.dim();
    if nx < 2 || ny < 2 || nz < 2 {
        return Err(NllError::Eikonal(format!(
            "grid ({nx}, {ny}, {nz}) needs at least 2 nodes per axis"
        )));
    }
    let n = [nx as i64, ny as i64, nz as i64];
    for a in 0..3 {
        if !(source[a] >= 0.0 && source[a] <= (n[a] - 1) as f64) {
            return Err(NllError::OutsideGrid(format!(
                "source {source:?} not inside grid of {:?} nodes",
                [nx, ny, nz]
            )));
        }
    }
    if hs.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
        return Err(NllError::Eikonal(
            "slowness values must be finite and non-negative".into(),
        ));
    }
    let t = solve(hs, source, second_order, REFINE_LEVELS);
    Ok(Array3::from_shape_vec((nx, ny, nz), t).expect("shape kept"))
}

/// Number of nested refined grids around the source. One level halves the
/// error for an interface within the box (0.25 km under a source on a
/// 0.5 km grid: 0.041 to 0.019 s); a second level or a factor 2 instead of
/// 4 changes no tested error by more than 0.001 s.
const REFINE_LEVELS: u32 = 1;
/// Refinement factor of each nested grid.
const REFINE: i64 = 4;
/// Half-width (cells) of the refined box around the source cell.
const REFINE_RADIUS: i64 = 4;
/// Extra cells solved around the refined box, so that its faces see paths
/// through the cells just outside it.
const REFINE_HALO: i64 = 2;
/// Factored updates assume a front centred on the source in a medium like
/// the local cell (`tau` close to the cell slowness). Where an upwind
/// node's `tau` differs from the cell slowness by more than this factor
/// (a front refracted through much faster or slower cells, e.g. a head
/// wave), the factorization amplifies the stencil error and the update is
/// unfactored.
pub const FACTOR_RANGE: f64 = 2.5;

/// Most nodes of the refined grids around a source on a model grid of
/// `shape` (each level solved before the coarser one).
pub fn refined_nodes(shape: [usize; 3]) -> usize {
    let mut shape = shape;
    let mut total = 0;
    for _ in 0..REFINE_LEVELS {
        let cells = (2 * (REFINE_RADIUS + REFINE_HALO) + 1) as usize;
        shape = shape.map(|n| n.saturating_sub(1).min(cells) * REFINE as usize + 1);
        total += shape.iter().product::<usize>();
    }
    total
}

/// Times on a validated grid; with `levels > 0` the box around the source
/// is first solved on a grid `REFINE` times finer (recursively), and its
/// times are set on the coarse nodes of the box.
fn solve(hs: ArrayView3<f64>, source: [f64; 3], second_order: bool, levels: u32) -> Vec<f32> {
    let (nx, ny, nz) = hs.dim();
    let n = [nx as i64, ny as i64, nz as i64];
    let hs = hs.as_standard_layout();
    let len = nx * ny * nz;
    let mut m = Marcher {
        hs: hs.as_slice().expect("standard layout"),
        n,
        stride: [n[1] * n[2], n[2], 1],
        src: source,
        tt: vec![[f32::INFINITY, f32::NAN]; len],
        heap: Heap::new(len),
        frozen: None,
        second_order,
    };
    if levels == 0 {
        m.initialize();
    } else {
        m.refine(levels);
    }
    m.march();
    m.tt.into_iter().map(|t| t[0]).collect()
}

impl Marcher<'_> {
    /// Index of node `p` in the node arrays.
    #[inline]
    fn idx(&self, p: [i64; 3]) -> usize {
        self.hs_idx(p)
    }

    /// Index of cell `c` in `hs`.
    #[inline]
    fn hs_idx(&self, c: [i64; 3]) -> usize {
        (c[0] * self.stride[0] + c[1] * self.stride[1] + c[2] * self.stride[2]) as usize
    }

    #[inline]
    fn inside(&self, p: [i64; 3]) -> bool {
        (0..3).all(|a| p[a] >= 0 && p[a] < self.n[a])
    }

    /// Slowness of the cell with lower corner `c`, if it exists.
    #[inline]
    fn cell(&self, c: [i64; 3]) -> Option<f64> {
        if (0..3).all(|a| c[a] >= 0 && c[a] < self.n[a] - 1) {
            Some(self.hs[self.hs_idx(c)])
        } else {
            None
        }
    }

    /// Distance to the source and its unit gradient at node `p`.
    #[inline]
    fn geometry(&self, p: [i64; 3]) -> (f64, [f64; 3]) {
        let v: [f64; 3] = std::array::from_fn(|a| p[a] as f64 - self.src[a]);
        let d = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if d > 0.0 {
            (d, v.map(|x| x / d))
        } else {
            (0.0, [0.0; 3])
        }
    }

    #[inline]
    fn done(&self, i: usize) -> bool {
        self.heap.pos[i] == DONE
    }

    #[inline]
    fn is_frozen(&self, p: [i64; 3]) -> bool {
        self.frozen
            .is_some_and(|(lo, hi)| (0..3).all(|a| p[a] >= lo[a] && p[a] <= hi[a]))
    }

    /// Set the time of `p` and its factor `tau` if earlier.
    fn set(&mut self, p: [i64; 3], t: f64, tau: f64) {
        let i = self.idx(p);
        let t = t as f32;
        if t < self.tt[i][0] {
            self.tt[i] = [t, tau as f32];
            self.heap.push_or_decrease(t, i as u32);
        }
    }

    /// Solve the box of cells around the source on a finer grid and set
    /// its times on the nodes of the box (local source grid refinement).
    /// The fine grid also covers `REFINE_HALO` cells around the box, so
    /// paths leaving and re-entering the box are seen. The box's interior
    /// nodes keep their times unless an edge path from outside is faster;
    /// its faces stay correctable by the coarse march.
    fn refine(&mut self, levels: u32) {
        let mut lo = [0i64; 3];
        let mut hi = [0i64; 3];
        let mut glo = [0i64; 3];
        let mut ghi = [0i64; 3];
        for a in 0..3 {
            let c = (self.src[a].floor() as i64).min(self.n[a] - 2);
            lo[a] = (c - REFINE_RADIUS).max(0);
            hi[a] = (c + 1 + REFINE_RADIUS).min(self.n[a] - 1);
            glo[a] = (lo[a] - REFINE_HALO).max(0);
            ghi[a] = (hi[a] + REFINE_HALO).min(self.n[a] - 1);
        }
        let shape =
            std::array::from_fn::<usize, 3, _>(|a| ((ghi[a] - glo[a]) * REFINE + 1) as usize);
        let fine = Array3::from_shape_fn((shape[0], shape[1], shape[2]), |(i, j, k)| {
            let f = [i as i64, j as i64, k as i64];
            let c: [i64; 3] =
                std::array::from_fn(|a| glo[a] + (f[a] / REFINE).min(ghi[a] - glo[a] - 1));
            self.hs[self.hs_idx(c)] / REFINE as f64
        });
        let src = std::array::from_fn(|a| (self.src[a] - glo[a] as f64) * REFINE as f64);
        let t = solve(fine.view(), src, self.second_order, levels - 1);
        let fstride = [shape[1] * shape[2], shape[2], 1];
        for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    let p = [x, y, z];
                    let fi: usize = (0..3)
                        .map(|a| ((p[a] - glo[a]) * REFINE) as usize * fstride[a])
                        .sum();
                    let t = f64::from(t[fi]);
                    let (d, _) = self.geometry(p);
                    // at a source node the factor is the source cells'
                    // slowness, which the refined grid does not carry
                    self.set(p, t, if d > 0.0 { t / d } else { f64::NAN });
                }
            }
        }
        // The box's nodes are final except its faces that are not on the
        // grid boundary, which stay open to the coarse updates.
        let flo = std::array::from_fn(|a| if lo[a] > 0 { lo[a] + 1 } else { lo[a] });
        let fhi = std::array::from_fn(|a| {
            if hi[a] < self.n[a] - 1 {
                hi[a] - 1
            } else {
                hi[a]
            }
        });
        self.frozen = Some((flo, fhi));
    }

    /// Exact times at the nodes of the cells containing the source.
    fn initialize(&mut self) {
        let mut ranges = [[0i64; 2]; 3];
        for a in 0..3 {
            let f = self.src[a];
            let k = f.floor() as i64;
            ranges[a] = if f == k as f64 { [k - 1, k] } else { [k, k] };
        }
        let mut src_tau = f64::INFINITY;
        let mut src_node = None;
        for cx in ranges[0][0]..=ranges[0][1] {
            for cy in ranges[1][0]..=ranges[1][1] {
                for cz in ranges[2][0]..=ranges[2][1] {
                    let Some(s) = self.cell([cx, cy, cz]) else {
                        continue;
                    };
                    src_tau = src_tau.min(s);
                    for corner in 0..8 {
                        let p = [
                            cx + (corner >> 2 & 1),
                            cy + (corner >> 1 & 1),
                            cz + (corner & 1),
                        ];
                        let (d, _) = self.geometry(p);
                        if d == 0.0 {
                            src_node = Some(self.idx(p));
                        }
                        self.set(p, s * d, s);
                    }
                }
            }
        }
        if let Some(i) = src_node {
            // the fastest of the cells around a source node
            self.tt[i][1] = src_tau as f32;
        }
        debug_assert!(
            !self.heap.entries.is_empty(),
            "a valid source lies in a cell"
        );
    }

    fn march(&mut self) {
        while let Some(i) = self.heap.pop() {
            let i = i as usize;
            let q = self.coords(i);
            for a in 0..3 {
                for s in [-1i64, 1] {
                    let mut p = q;
                    p[a] -= s;
                    if !self.inside(p) || self.done(self.idx(p)) {
                        continue;
                    }
                    if self.is_frozen(p) {
                        // a refined node keeps its time unless a path
                        // leaving the refined grid is faster (e.g. around
                        // a slow body): only the edge paths, which are
                        // never earlier than a real path, correct it
                        let t = f64::from(self.tt[i][0]);
                        let v = self.edge_slowness(p, a, s);
                        if !v.is_nan() {
                            let (d, _) = self.geometry(p);
                            self.set(p, t + v, (t + v) / d);
                        }
                    } else {
                        self.update(p, a, s);
                    }
                }
            }
        }
    }

    fn coords(&self, i: usize) -> [i64; 3] {
        let i = i as i64;
        [
            i / self.stride[0],
            (i % self.stride[0]) / self.stride[1],
            i % self.stride[1],
        ]
    }

    /// Recompute the updates of `p` that use its newly accepted neighbour
    /// at `p + s e_a`: through each of the four cells sharing the edge to
    /// it, and along that edge.
    fn update(&mut self, p: [i64; 3], a: usize, s: i64) {
        let (b, c) = other_axes(a);
        let (d, g) = self.geometry(p);
        if d == 0.0 {
            return;
        }
        let mut best = f64::INFINITY;
        let ta = self.term(p, d, g, a, s);
        let Term::Done { t1: t_a, .. } = ta else {
            // the accepted neighbour has no usable factor (a refined
            // source node): its neighbours get times from other nodes
            return;
        };
        let slow = self.edge_cells(p, a, s);
        let v = slow[0][0];
        let mut fastest = v;
        if slow.iter().flatten().all(|&x| x == v) {
            // Equal cells (no interface): the update through the cell on
            // the upwind side of each axis is the smallest, as in
            // Godunov's scheme.
            let tb = self.term(p, d, g, b, self.upwind(p, g, b));
            let tc = self.term(p, d, g, c, self.upwind(p, g, c));
            let terms = [ta, tb, tc];
            best = if factorable(v, &terms) {
                factored(d, v, &terms)
            } else {
                unfactored(v, &terms)
            };
        } else {
            let tb = [self.term(p, d, g, b, -1), self.term(p, d, g, b, 1)];
            let tc = [self.term(p, d, g, c, -1), self.term(p, d, g, c, 1)];
            for ib in 0..2 {
                for ic in 0..2 {
                    let v = slow[ib][ic];
                    if v.is_nan() {
                        continue;
                    }
                    fastest = if fastest.is_nan() { v } else { fastest.min(v) };
                    let terms = [ta, tb[ib], tc[ic]];
                    let t = if factorable(v, &terms) {
                        factored(d, v, &terms)
                    } else {
                        unfactored(v, &terms)
                    };
                    best = best.min(t);
                }
            }
        }
        // The straight path along the edge through its fastest cell: a
        // real path, so the time is never later than this (it carries head
        // waves along interfaces where the cell updates are inaccurate).
        if !fastest.is_nan() {
            best = best.min(t_a + fastest);
        }
        if best.is_finite() {
            self.set(p, best, best / d);
        }
    }

    /// Slowness of the cells sharing the edge `p -> p + s e_a`, by side
    /// of the other two axes (NaN outside the grid).
    #[inline]
    fn edge_cells(&self, p: [i64; 3], a: usize, s: i64) -> [[f64; 2]; 2] {
        let (b, c) = other_axes(a);
        let mut lo = p;
        lo[a] += s.min(0);
        let mut slow = [[f64::NAN; 2]; 2];
        for (ib, sb) in [(0usize, -1i64), (1, 1)] {
            for (ic, sc) in [(0usize, -1i64), (1, 1)] {
                let mut cell = lo;
                cell[b] += sb.min(0);
                cell[c] += sc.min(0);
                slow[ib][ic] = self.cell(cell).unwrap_or(f64::NAN);
            }
        }
        slow
    }

    /// Slowness of the fastest cell along the edge `p -> p + s e_a` (NaN
    /// if the edge has no cell in the grid).
    fn edge_slowness(&self, p: [i64; 3], a: usize, s: i64) -> f64 {
        self.edge_cells(p, a, s)
            .into_iter()
            .flatten()
            .filter(|v| !v.is_nan())
            .fold(f64::NAN, f64::min)
    }

    /// The side (-1 or +1) of axis `i` whose term gives the smaller update
    /// through equal cells: a source tie, else the earlier accepted node.
    #[inline]
    fn upwind(&self, p: [i64; 3], g: [f64; 3], i: usize) -> i64 {
        let rank = |si: i64| {
            let mut q = p;
            q[i] += si;
            if q[i] >= 0 && q[i] < self.n[i] {
                let k = self.idx(q);
                if self.done(k) {
                    return f64::from(self.tt[k][0]);
                }
            }
            if si as f64 * g[i] <= 0.0 && (p[i] as f64 - self.src[i]).abs() <= 0.5 + 1e-9 {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        };
        if rank(1) < rank(-1) { 1 } else { -1 }
    }

    /// Upwind term of node `p` along axis `i` towards side `si`.
    #[inline]
    fn term(&self, p: [i64; 3], d: f64, g: [f64; 3], i: usize, si: i64) -> Term {
        let sf = si as f64;
        let mut q1 = p;
        q1[i] += si;
        if q1[i] >= 0 && q1[i] < self.n[i] {
            let i1 = self.idx(q1);
            if self.done(i1) {
                let [t1, tau1] = self.tt[i1].map(f64::from);
                // Second order when the second upwind node is accepted and
                // not later than the first.
                let (mut w, mut k, mut kt) = (1.0, tau1, t1);
                let mut q2 = q1;
                q2[i] += si;
                if self.second_order && q2[i] >= 0 && q2[i] < self.n[i] {
                    let i2 = self.idx(q2);
                    let [t2, tau2] = self.tt[i2].map(f64::from);
                    if self.done(i2) && t2 <= t1 {
                        let k2 = 2.0 * tau1 - 0.5 * tau2;
                        if k2.is_finite() {
                            (w, k, kt) = (1.5, k2, 2.0 * t1 - 0.5 * t2);
                        }
                    }
                }
                if !k.is_finite() {
                    return Term::Unusable;
                }
                return Term::Done {
                    alpha: g[i] - sf * w * d,
                    beta: sf * d * k,
                    t1,
                    tau1,
                    w,
                    kt,
                };
            }
        }
        if sf * g[i] <= 0.0 && (p[i] as f64 - self.src[i]).abs() <= 0.5 + 1e-9 {
            // The source lies within half a cell of p's plane: the upwind
            // node may tie with p, so use the source direction.
            Term::Tie { alpha: g[i] }
        } else {
            Term::None
        }
    }
}

/// The two axes other than `a`.
#[inline]
fn other_axes(a: usize) -> (usize, usize) {
    match a {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    }
}

/// Upwind information of one axis and side.
#[derive(Clone, Copy)]
enum Term {
    /// Accepted upwind node with time `t1` and factor `tau1`. Factored:
    /// `dT/dx_i = alpha * tau + beta`; unfactored: `|dT/dx_i| = w * T -
    /// kt` (first order `w = 1`, `kt = t1`; second order `w = 1.5`).
    Done {
        alpha: f64,
        beta: f64,
        t1: f64,
        tau1: f64,
        w: f64,
        kt: f64,
    },
    /// Source within half a cell of the node's plane (factored only):
    /// `dT/dx_i = alpha * tau`.
    Tie { alpha: f64 },
    /// No upwind information: the axis is dropped (`dT/dx_i = 0`).
    None,
    /// An upwind node without a usable factor (at the source of a refined
    /// grid): no factored update through this side.
    Unusable,
}

/// True if the factored update suits a cell of slowness `slow`: every
/// upwind node's `tau` is within [`FACTOR_RANGE`] of it.
#[inline]
fn factorable(slow: f64, terms: &[Term; 3]) -> bool {
    terms.iter().all(|t| match *t {
        Term::Done { tau1, .. } => tau1 <= FACTOR_RANGE * slow && tau1 * FACTOR_RANGE >= slow,
        _ => true,
    })
}

/// Factored update through a cell of slowness `slow`: `|grad T| = slow`
/// with `T = tau d`, causal (not earlier than the accepted nodes used);
/// infinite if there is none.
#[inline]
fn factored(d: f64, slow: f64, terms: &[Term; 3]) -> f64 {
    let (mut qa, mut qb, mut qc) = (0.0, 0.0, -slow * slow);
    let mut t_max: f64 = 0.0;
    for term in terms {
        let (alpha, beta) = match *term {
            Term::Done {
                alpha, beta, t1, ..
            } => {
                t_max = t_max.max(t1);
                (alpha, beta)
            }
            Term::Tie { alpha } => (alpha, 0.0),
            Term::None => continue,
            Term::Unusable => return f64::INFINITY,
        };
        qa += alpha * alpha;
        qb += 2.0 * alpha * beta;
        qc += beta * beta;
    }
    match larger_root(qa, qb, qc) {
        Some(tau) if tau * d >= t_max => tau * d,
        _ => f64::INFINITY,
    }
}

/// Unfactored update through a cell of slowness `slow` from the accepted
/// upwind nodes, dropping the latest node until the solution is causal;
/// infinite if there is none.
#[inline]
fn unfactored(slow: f64, terms: &[Term; 3]) -> f64 {
    let mut v = [(0.0, 0.0, 0.0); 3];
    let mut n = 0;
    for t in terms {
        if let Term::Done { t1, w, kt, .. } = *t {
            v[n] = (w, kt, t1);
            n += 1;
        }
    }
    v[..n].sort_unstable_by(|x, y| x.2.total_cmp(&y.2));
    while n > 0 {
        let (mut qa, mut qb, mut qc) = (0.0, 0.0, -slow * slow);
        for &(w, k, _) in &v[..n] {
            qa += w * w;
            qb -= 2.0 * w * k;
            qc += k * k;
        }
        if let Some(t) = larger_root(qa, qb, qc)
            && t >= v[n - 1].2
        {
            return t;
        }
        n -= 1;
    }
    f64::INFINITY
}

/// Larger root of `a x^2 + b x + c`, if real and finite.
#[inline]
fn larger_root(a: f64, b: f64, c: f64) -> Option<f64> {
    let disc = b * b - 4.0 * a * c;
    let r = (-b + disc.sqrt()) / (2.0 * a);
    (a > 0.0 && disc >= 0.0 && r.is_finite()).then_some(r)
}

#[cfg(test)]
mod tests {
    //! Exactness and input checks; the accuracy against analytic solutions
    //! and the original Grid2Time is in `tests/accuracy.rs`.
    use super::*;
    use proptest::prelude::*;

    /// Largest error relative to the exact time `hs * distance`.
    fn homogeneous_err(t: &Array3<f32>, hs: f64, src: [f64; 3]) -> f64 {
        let mut err: f64 = 0.0;
        for ((i, j, k), &v) in t.indexed_iter() {
            let p = [i as f64, j as f64, k as f64];
            let d = (0..3).map(|a| (p[a] - src[a]).powi(2)).sum::<f64>().sqrt();
            let exact = hs * d;
            let e = (f64::from(v) - exact).abs() / exact.max(hs);
            assert!(e.is_finite(), "non-finite time {v} at {:?}", (i, j, k));
            err = err.max(e);
        }
        err
    }

    /// Single-precision storage: exact to a few float32 roundings (the
    /// factor `tau` is stored in float32 too).
    const F32_REL: f64 = 8.0 * f32::EPSILON as f64;

    #[test]
    fn homogeneous_is_exact_for_node_face_edge_and_interior_sources() {
        let m = Array3::from_elem((14, 15, 13), 0.2);
        for src in [
            [5.0, 6.0, 7.0],  // node
            [5.0, 6.0, 7.5],  // edge (x, y on nodes)
            [5.0, 6.25, 7.5], // face (x on a node)
            [5.3, 6.7, 2.2],  // interior
            [0.0, 0.0, 0.0],  // grid corner
            [13.0, 14.0, 12.0],
        ] {
            for order in [false, true] {
                let t = fast_marching(m.view(), src, order).unwrap();
                let e = homogeneous_err(&t, 0.2, src);
                assert!(e < F32_REL, "src {src:?} order2 {order} err {e}");
            }
        }
    }

    #[test]
    fn errors() {
        let m = Array3::from_elem((3, 3, 3), 0.1);
        assert!(fast_marching(m.view(), [3.0, 0.0, 0.0], true).is_err());
        assert!(fast_marching(m.view(), [f64::NAN, 0.0, 0.0], true).is_err());
        let small = Array3::from_elem((1, 3, 3), 0.1);
        assert!(fast_marching(small.view(), [0.0; 3], true).is_err());
        let mut bad = m.clone();
        bad[[1, 1, 1]] = -1.0;
        assert!(fast_marching(bad.view(), [0.0; 3], true).is_err());
        bad[[1, 1, 1]] = f64::INFINITY;
        assert!(fast_marching(bad.view(), [0.0; 3], true).is_err());
    }

    /// A slow wall through the refined box: nodes behind it inside the box
    /// take the path around the wall, which leaves the refined grid.
    #[test]
    fn paths_leaving_the_refined_box() {
        let mut hs = Array3::from_elem((25, 25, 25), 1.0);
        hs.slice_mut(ndarray::s![11, ..18, ..]).fill(100.0);
        let t = fast_marching(hs.view(), [10.0, 10.0, 10.0], true).unwrap();
        // around the wall's end at y = 18: at least the straight lines
        // via (11..12, 18), at most the path along the grid lines
        let shortest = 2.0 * (8.0f64 * 8.0 + 1.5 * 1.5).sqrt();
        let v = f64::from(t[[13, 10, 10]]);
        assert!(v >= shortest - 0.5 && v <= 19.0 + 1e-4, "{v}");
    }

    #[test]
    fn refined_grid_size() {
        // 13 coarse cells (box and halo) at 4 times finer, or the whole grid
        assert_eq!(refined_nodes([14, 14, 14]), 53 * 53 * 53);
        assert_eq!(refined_nodes([100, 3, 2]), 53 * 9 * 5);
    }

    #[test]
    fn zero_slowness_cells() {
        // zero slowness (infinite velocity) carries the source time
        let m = Array3::from_elem((4, 4, 4), 0.0);
        let t = fast_marching(m.view(), [1.5, 1.5, 1.5], true).unwrap();
        assert!(t.iter().all(|&v| v == 0.0));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]
        #[test]
        fn homogeneous_random_sources(
            sx in 0.0f64..11.0, sy in 0.0f64..11.0, sz in 0.0f64..11.0,
            hs in 0.01f64..2.0, snap in 0usize..4,
        ) {
            // Snap some coordinates to nodes so that node, edge and face
            // sources are drawn too.
            let mut src = [sx, sy, sz];
            for (a, v) in src.iter_mut().enumerate() {
                if snap > a {
                    *v = v.round();
                }
            }
            let m = Array3::from_elem((12, 12, 12), hs);
            let t = fast_marching(m.view(), src, true).unwrap();
            let e = homogeneous_err(&t, hs, src);
            prop_assert!(e <= F32_REL, "err {}", e);
        }
    }
}
