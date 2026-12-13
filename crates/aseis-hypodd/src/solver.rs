//! Least-squares solvers of the double-difference system: a sparse matrix
//! type, LSQR (Paige & Saunders, 1982) and a dense SVD solver.
//!
//! All reductions run in a fixed order, so results do not depend on the
//! number of rayon threads.

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

use crate::error::{Error, Result};

/// Rows per chunk of parallel dense work; fixed so that results do not
/// depend on the thread count.
const CHUNK: usize = 2048;

/// Sparse matrix in compressed sparse row format.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SparseMatrix {
    ncols: usize,
    indptr: Vec<usize>,
    indices: Vec<usize>,
    values: Vec<f64>,
}

impl SparseMatrix {
    /// Empty matrix with `ncols` columns.
    pub fn new(ncols: usize) -> Self {
        Self {
            ncols,
            indptr: vec![0],
            indices: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Append a row given as (column, value) entries.
    pub fn push_row(&mut self, entries: &[(usize, f64)]) -> Result<()> {
        if let Some(&(c, _)) = entries.iter().find(|e| e.0 >= self.ncols) {
            return Err(Error::Numerical(format!(
                "column {c} out of range ({} columns)",
                self.ncols
            )));
        }
        for &(c, v) in entries {
            self.indices.push(c);
            self.values.push(v);
        }
        self.indptr.push(self.indices.len());
        Ok(())
    }

    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.indptr.len() - 1
    }

    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Entries of row `i`.
    pub fn row(&self, i: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let (a, b) = (self.indptr[i], self.indptr[i + 1]);
        self.indices[a..b]
            .iter()
            .copied()
            .zip(self.values[a..b].iter().copied())
    }

    /// y = A x.
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        (0..self.nrows())
            .into_par_iter()
            .with_min_len(256)
            .map(|i| self.row(i).map(|(c, v)| v * x[c]).sum())
            .collect()
    }

    /// Transposed copy (rows of the result are the columns of `self`, each
    /// in increasing row order).
    pub fn transpose(&self) -> SparseMatrix {
        let mut count = vec![0usize; self.ncols + 1];
        for &c in &self.indices {
            count[c + 1] += 1;
        }
        for k in 0..self.ncols {
            count[k + 1] += count[k];
        }
        let indptr = count.clone();
        let mut next = count;
        let mut indices = vec![0; self.indices.len()];
        let mut values = vec![0.0; self.values.len()];
        for i in 0..self.nrows() {
            for (c, v) in self.row(i) {
                indices[next[c]] = i;
                values[next[c]] = v;
                next[c] += 1;
            }
        }
        SparseMatrix {
            ncols: self.nrows(),
            indptr,
            indices,
            values,
        }
    }

    /// Euclidean norm of every column.
    pub fn column_norms(&self) -> Vec<f64> {
        let mut s = vec![0.0; self.ncols];
        for (c, v) in self.indices.iter().zip(&self.values) {
            s[*c] += v * v;
        }
        s.into_iter().map(f64::sqrt).collect()
    }

    /// Multiply column `c` by `scale[c]`.
    pub fn scale_columns(&mut self, scale: &[f64]) {
        for (c, v) in self.indices.iter().zip(self.values.iter_mut()) {
            *v *= scale[*c];
        }
    }

    /// Dense copy of rows `a..b`.
    fn dense_rows(&self, a: usize, b: usize, extra: Option<&[f64]>) -> DMatrix<f64> {
        let nc = self.ncols + usize::from(extra.is_some());
        let mut m = DMatrix::zeros(b - a, nc);
        for i in a..b {
            for (c, v) in self.row(i) {
                m[(i - a, c)] += v;
            }
            if let Some(rhs) = extra {
                m[(i - a, self.ncols)] = rhs[i];
            }
        }
        m
    }
}

/// Euclidean norm, summed in a fixed order.
fn norm(x: &[f64]) -> f64 {
    let scale = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    x.iter()
        .map(|v| (v / scale) * (v / scale))
        .sum::<f64>()
        .sqrt()
        * scale
}

/// Why LSQR stopped (the `istop` codes of Paige & Saunders).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LsqrStop {
    /// x = 0 is the exact solution (0).
    ZeroSolution,
    /// The system is compatible within `atol`/`btol` (1).
    Compatible,
    /// A least-squares solution within `atol` (2).
    LeastSquares,
    /// The condition estimate exceeded `conlim` (3).
    ConditionLimit,
    /// Compatible to machine precision (4).
    CompatibleMachine,
    /// Least squares to machine precision (5).
    LeastSquaresMachine,
    /// Condition estimate too large for machine precision (6).
    ConditionMachine,
    /// The iteration limit was reached (7).
    IterationLimit,
}

/// LSQR tolerances.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LsqrOptions {
    /// Damping factor.
    pub damp: f64,
    /// Relative error in A.
    pub atol: f64,
    /// Relative error in b.
    pub btol: f64,
    /// Limit on the condition number estimate.
    pub conlim: f64,
    /// Iteration limit (0 = 4 * number of columns).
    pub iter_lim: usize,
}

impl Default for LsqrOptions {
    fn default() -> Self {
        Self {
            damp: 0.0,
            atol: 1e-6,
            btol: 1e-6,
            conlim: 1e8,
            iter_lim: 0,
        }
    }
}

/// Result of [`lsqr`].
#[derive(Clone, Debug, PartialEq)]
pub struct LsqrResult {
    /// Solution.
    pub x: Vec<f64>,
    /// Stopping reason.
    pub stop: LsqrStop,
    /// Iterations used.
    pub iterations: usize,
    /// Estimate of the Frobenius norm of [A; damp I].
    pub anorm: f64,
    /// Estimate of the condition number of [A; damp I].
    pub acond: f64,
    /// Norm of [b - A x; damp x].
    pub rnorm: f64,
    /// Norm of A^T (b - A x) - damp^2 x.
    pub arnorm: f64,
    /// Norm of x.
    pub xnorm: f64,
    /// Standard error estimates of the components of x.
    pub se: Vec<f64>,
}

/// Solve min ||A x - b||^2 + damp^2 ||x||^2 by LSQR (Paige & Saunders,
/// 1982, ACM TOMS 8(1), 43-71 and 8(2), 195-209), with their estimates of
/// the norms, the condition number and the standard errors.
pub fn lsqr(a: &SparseMatrix, b: &[f64], opts: &LsqrOptions) -> Result<LsqrResult> {
    let (m, n) = (a.nrows(), a.ncols());
    if b.len() != m {
        return Err(Error::Numerical(format!(
            "rhs has length {}, matrix has {m} rows",
            b.len()
        )));
    }
    if b.iter().any(|v| !v.is_finite())
        || a.values.iter().any(|v| !v.is_finite())
        || !opts.damp.is_finite()
    {
        return Err(Error::Numerical("non-finite input to LSQR".into()));
    }
    let at = a.transpose();
    let iter_lim = if opts.iter_lim == 0 {
        4 * n.max(1)
    } else {
        opts.iter_lim
    };
    let damp = opts.damp;
    let ctol = if opts.conlim > 0.0 {
        1.0 / opts.conlim
    } else {
        0.0
    };
    let mut x = vec![0.0; n];
    let mut var = vec![0.0; n];

    let mut u = b.to_vec();
    let mut beta = norm(&u);
    if beta > 0.0 {
        u.iter_mut().for_each(|v| *v /= beta);
    }
    let mut v = at.matvec(&u);
    let mut alpha = norm(&v);
    if alpha > 0.0 {
        v.iter_mut().for_each(|e| *e /= alpha);
    }
    let mut w = v.clone();
    let mut rhobar = alpha;
    let mut phibar = beta;
    let bnorm = beta;
    let (mut anorm, mut acond, mut ddnorm, mut res2, mut xnorm, mut xxnorm, mut z) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut cs2, mut sn2) = (-1.0, 0.0);
    let mut rnorm = beta;
    let mut arnorm = alpha * beta;
    let mut stop = LsqrStop::ZeroSolution;
    let mut itn = 0;
    if arnorm == 0.0 {
        return Ok(LsqrResult {
            x,
            stop,
            iterations: 0,
            anorm,
            acond,
            rnorm,
            arnorm,
            xnorm,
            se: vec![0.0; n],
        });
    }
    while itn < iter_lim {
        itn += 1;
        // Bidiagonalization.
        let av = a.matvec(&v);
        for (ui, avi) in u.iter_mut().zip(&av) {
            *ui = avi - alpha * *ui;
        }
        beta = norm(&u);
        if beta > 0.0 {
            u.iter_mut().for_each(|e| *e /= beta);
            anorm = (anorm * anorm + alpha * alpha + beta * beta + damp * damp).sqrt();
            let atu = at.matvec(&u);
            for (vi, ai) in v.iter_mut().zip(&atu) {
                *vi = ai - beta * *vi;
            }
            alpha = norm(&v);
            if alpha > 0.0 {
                v.iter_mut().for_each(|e| *e /= alpha);
            }
        }
        // Eliminate the damping parameter.
        let rhobar1 = (rhobar * rhobar + damp * damp).sqrt();
        let cs1 = rhobar / rhobar1;
        let sn1 = damp / rhobar1;
        let psi = sn1 * phibar;
        phibar *= cs1;
        // Plane rotation eliminating the subdiagonal.
        let rho = (rhobar1 * rhobar1 + beta * beta).sqrt();
        let cs = rhobar1 / rho;
        let sn = beta / rho;
        let theta = sn * alpha;
        rhobar = -cs * alpha;
        let phi = cs * phibar;
        phibar *= sn;
        let tau = sn * phi;
        // Update x and w.
        let t1 = phi / rho;
        let t2 = -theta / rho;
        let mut dk2 = 0.0;
        for k in 0..n {
            let dk = w[k] / rho;
            x[k] += t1 * w[k];
            w[k] = v[k] + t2 * w[k];
            dk2 += dk * dk;
            var[k] += dk * dk;
        }
        ddnorm += dk2;
        // Estimate of ||x||.
        let delta = sn2 * rho;
        let gambar = -cs2 * rho;
        let rhs = phi - delta * z;
        let zbar = rhs / gambar;
        xnorm = (xxnorm + zbar * zbar).sqrt();
        let gamma = (gambar * gambar + theta * theta).sqrt();
        cs2 = gambar / gamma;
        sn2 = theta / gamma;
        z = rhs / gamma;
        xxnorm += z * z;
        // Norm and condition estimates.
        acond = anorm * ddnorm.sqrt();
        let res1 = phibar * phibar;
        res2 += psi * psi;
        rnorm = (res1 + res2).sqrt();
        arnorm = alpha * tau.abs();
        // Convergence tests.
        let test1 = rnorm / bnorm;
        let test2 = if anorm * rnorm > 0.0 {
            arnorm / (anorm * rnorm)
        } else {
            0.0
        };
        let test3 = 1.0 / acond;
        let t1 = test1 / (1.0 + anorm * xnorm / bnorm);
        let rtol = opts.btol + opts.atol * anorm * xnorm / bnorm;
        stop = if itn >= iter_lim {
            LsqrStop::IterationLimit
        } else if 1.0 + test3 <= 1.0 {
            LsqrStop::ConditionMachine
        } else if 1.0 + test2 <= 1.0 {
            LsqrStop::LeastSquaresMachine
        } else if 1.0 + t1 <= 1.0 {
            LsqrStop::CompatibleMachine
        } else if test3 <= ctol {
            LsqrStop::ConditionLimit
        } else if test2 <= opts.atol {
            LsqrStop::LeastSquares
        } else if test1 <= rtol {
            LsqrStop::Compatible
        } else {
            LsqrStop::ZeroSolution
        };
        if stop != LsqrStop::ZeroSolution {
            break;
        }
    }
    // Standard errors (Paige & Saunders): se_j = s sqrt(var_j) with
    // s = rnorm / sqrt(dof).
    let dof = if damp > 0.0 {
        m as f64
    } else if m > n {
        (m - n) as f64
    } else {
        1.0
    };
    let s = rnorm / dof.sqrt();
    let se = var.iter().map(|v| s * v.sqrt()).collect();
    Ok(LsqrResult {
        x,
        stop,
        iterations: itn,
        anorm,
        acond,
        rnorm,
        arnorm,
        xnorm,
        se,
    })
}

/// Result of [`svd_solve`].
#[derive(Clone, Debug, PartialEq)]
pub struct SvdResult {
    /// Least-squares solution V S^+ U^T b.
    pub x: Vec<f64>,
    /// Singular values, largest first.
    pub singular_values: Vec<f64>,
    /// Diagonal of V S^-2 V^T over the retained singular values (the
    /// unscaled covariance of x).
    pub cov_diag: Vec<f64>,
    /// Number of singular values treated as zero.
    pub rank_deficiency: usize,
    /// Largest over smallest retained singular value (0 if none).
    pub condition: f64,
}

/// Blocks of [`CHUNK`] rows factored concurrently before they are folded
/// into the running triangular factor; fixed so that results do not depend
/// on the thread count, and small so that memory stays bounded.
const GROUP: usize = 4;

/// Upper-triangular factor R (with Q^T b in the last column) of [A | b]
/// by tall-skinny QR. Blocks of rows are factored in parallel, a few at a
/// time, and folded in order into the running factor: R <- qr([R; R_k]).
/// Memory is O(GROUP chunk n + n^2) for n columns, whatever the number of
/// rows.
fn tsqr(a: &SparseMatrix, b: &[f64]) -> DMatrix<f64> {
    let m = a.nrows();
    let nc = a.ncols() + 1;
    let chunk = CHUNK.max(nc);
    let starts: Vec<usize> = (0..m).step_by(chunk).collect();
    let mut r = DMatrix::zeros(0, nc);
    for group in starts.chunks(GROUP) {
        let factors: Vec<DMatrix<f64>> = group
            .par_iter()
            .map(|&s| triangular_factor(a.dense_rows(s, (s + chunk).min(m), Some(b))))
            .collect();
        for f in factors {
            let mut stacked = DMatrix::zeros(r.nrows() + f.nrows(), nc);
            stacked.view_mut((0, 0), (r.nrows(), nc)).copy_from(&r);
            stacked
                .view_mut((r.nrows(), 0), (f.nrows(), nc))
                .copy_from(&f);
            r = triangular_factor(stacked);
        }
    }
    // Square up to nc x nc (rows beyond the data are zero).
    if r.nrows() < nc {
        r = r.resize_vertically(nc, 0.0);
    }
    r
}

/// The R factor of the QR decomposition of `m` (min(rows, cols) rows).
fn triangular_factor(m: DMatrix<f64>) -> DMatrix<f64> {
    if m.nrows() == 0 {
        return DMatrix::zeros(0, m.ncols());
    }
    m.qr().r()
}

/// Iterations per column the dense SVD may take before it is declared not
/// to converge (nalgebra's default, 0, never gives up, which badly scaled
/// matrices can turn into an endless loop).
const SVD_MAX_SWEEPS: usize = 1000;

/// Least-squares solution of A x = b by singular value decomposition.
///
/// A = Q R by tall-skinny QR, then R = U S V^T by the dense SVD of
/// nalgebra; singular values at or below `rcond` times the largest are
/// treated as zero.
pub fn svd_solve(a: &SparseMatrix, b: &[f64], rcond: f64) -> Result<SvdResult> {
    let n = a.ncols();
    if b.len() != a.nrows() {
        return Err(Error::Numerical(format!(
            "rhs has length {}, matrix has {} rows",
            b.len(),
            a.nrows()
        )));
    }
    if b.iter().any(|v| !v.is_finite()) || a.values.iter().any(|v| !v.is_finite()) {
        return Err(Error::Numerical("non-finite input to the SVD".into()));
    }
    if !(0.0..1.0).contains(&rcond) {
        return Err(Error::Numerical(format!(
            "rcond must be in [0, 1), not {rcond}"
        )));
    }
    if n == 0 {
        return Ok(SvdResult {
            x: Vec::new(),
            singular_values: Vec::new(),
            cov_diag: Vec::new(),
            rank_deficiency: 0,
            condition: 0.0,
        });
    }
    let r = tsqr(a, b);
    if r.iter().any(|v| !v.is_finite()) {
        return Err(Error::Numerical(
            "the system overflows: matrix or data values too large".into(),
        ));
    }
    // R x = Q^T b is solved as (R / c) x = Q^T b / c, with c = 2^e the
    // power of two at or below the largest |R_ij|: exact, and it keeps the
    // dense SVD's intermediate values from overflowing (on which nalgebra
    // panics). Its singular values are then those of R divided by c. The
    // scaling is done in two halves so that 2^-e itself never overflows.
    const TINY: f64 = 1e-100;
    let big = r.view((0, 0), (n, n)).amax();
    let e = if big > 0.0 {
        big.log2().floor() as i32
    } else {
        0
    };
    let (e1, e2) = (e / 2, e - e / 2);
    let down = |v: f64| v * 2f64.powi(-e1) * 2f64.powi(-e2);
    let up = |v: f64| v * 2f64.powi(e1) * 2f64.powi(e2);
    // Entries below 1e-100 of the largest are set to 0: that changes the
    // singular values by far less than the SVD's own rounding (1e-16 of
    // the largest), and their products would underflow into NaN inside
    // nalgebra, on which it panics.
    let rr = r
        .view((0, 0), (n, n))
        .map(|v| if v.abs() < big * TINY { 0.0 } else { down(v) });
    let qtb = DVector::from_iterator(n, (0..n).map(|i| down(r[(i, n)])));
    if qtb.iter().any(|v| !v.is_finite()) {
        return Err(Error::Numerical(
            "the system overflows: data too large for the matrix".into(),
        ));
    }
    // try_svd returns the singular values sorted, largest first.
    let svd = rr
        .try_svd(true, true, f64::EPSILON, SVD_MAX_SWEEPS * n.max(1))
        .ok_or_else(|| Error::Numerical("SVD did not converge".into()))?;
    let scaled: Vec<f64> = svd.singular_values.iter().copied().collect();
    let x = svd
        .solve(&qtb, scaled[0] * rcond)
        .map_err(|e| Error::Numerical(e.into()))?;
    if x.iter().any(|v| !v.is_finite()) {
        return Err(Error::Numerical("the solution overflows".into()));
    }
    let s: Vec<f64> = scaled.iter().map(|&v| up(v)).collect();
    let cut = s[0] * rcond;
    let vt = svd
        .v_t
        .as_ref()
        .map_or_else(|| DMatrix::zeros(0, n), |v| v.clone());
    let kept = s.iter().take_while(|&&v| v > cut).count();
    let mut cov_diag = vec![0.0; n];
    for k in 0..kept {
        let inv2 = 1.0 / (s[k] * s[k]);
        for (j, c) in cov_diag.iter_mut().enumerate() {
            *c += vt[(k, j)] * vt[(k, j)] * inv2;
        }
    }
    Ok(SvdResult {
        x: x.iter().copied().collect(),
        condition: if kept > 0 { s[0] / s[kept - 1] } else { 0.0 },
        singular_values: s,
        cov_diag,
        rank_deficiency: n - kept,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use proptest::prelude::*;

    fn random_sparse(m: usize, n: usize, seed: u64) -> (SparseMatrix, Vec<f64>) {
        let mut rng = aseis_core::rng::Rng::new(seed);
        let mut a = SparseMatrix::new(n);
        for i in 0..m {
            let mut row = vec![(i % n, 1.0 + rng.uniform())];
            for _ in 0..3 {
                row.push((rng.below(n), rng.normal()));
            }
            a.push_row(&row).unwrap();
        }
        let b = (0..m).map(|_| rng.normal()).collect();
        (a, b)
    }

    #[test]
    fn sparse_basics() {
        let mut a = SparseMatrix::new(3);
        a.push_row(&[(0, 1.0), (2, 2.0)]).unwrap();
        a.push_row(&[(1, 3.0)]).unwrap();
        assert!(a.push_row(&[(3, 1.0)]).is_err());
        assert_eq!(a.nrows(), 2);
        assert_eq!(a.matvec(&[1.0, 1.0, 1.0]), vec![3.0, 3.0]);
        let t = a.transpose();
        assert_eq!(t.nrows(), 3);
        assert_eq!(t.matvec(&[1.0, 2.0]), vec![1.0, 6.0, 2.0]);
        assert_eq!(a.column_norms(), vec![1.0, 3.0, 2.0]);
        a.scale_columns(&[2.0, 1.0, 0.5]);
        assert_eq!(a.matvec(&[1.0, 1.0, 1.0]), vec![3.0, 3.0]);
        assert_eq!(norm(&[0.0, 0.0]), 0.0);
        assert_abs_diff_eq!(norm(&[3.0, 4.0]), 5.0);
    }

    #[test]
    fn lsqr_matches_svd_on_well_conditioned_system() {
        let (a, b) = random_sparse(60, 12, 3);
        let l = lsqr(
            &a,
            &b,
            &LsqrOptions {
                atol: 1e-14,
                btol: 1e-14,
                ..Default::default()
            },
        )
        .unwrap();
        let s = svd_solve(&a, &b, 1e-12).unwrap();
        for k in 0..12 {
            assert_abs_diff_eq!(l.x[k], s.x[k], epsilon = 1e-8);
        }
        assert_eq!(s.rank_deficiency, 0);
        let cond = s.singular_values[0] / s.singular_values[11];
        assert!(
            l.acond > 0.5 && l.acond < 20.0 * cond,
            "{} {}",
            l.acond,
            cond
        );
        // Standard errors match sqrt(cov_ii) s.
        let r: Vec<f64> = a.matvec(&s.x).iter().zip(&b).map(|(p, q)| q - p).collect();
        let s2 = r.iter().map(|v| v * v).sum::<f64>() / 48.0;
        for k in 0..12 {
            assert_abs_diff_eq!(
                l.se[k],
                (s.cov_diag[k] * s2).sqrt(),
                epsilon = 1e-3 * l.se[k]
            );
        }
    }

    #[test]
    fn damped_lsqr_matches_augmented_svd() {
        let (a, b) = random_sparse(40, 10, 9);
        let damp = 0.7;
        let mut aug = a.clone();
        let mut baug = b.clone();
        for k in 0..10 {
            aug.push_row(&[(k, damp)]).unwrap();
            baug.push(0.0);
        }
        let l = lsqr(
            &a,
            &b,
            &LsqrOptions {
                damp,
                atol: 1e-14,
                btol: 1e-14,
                ..Default::default()
            },
        )
        .unwrap();
        let s = svd_solve(&aug, &baug, 1e-12).unwrap();
        for k in 0..10 {
            assert_abs_diff_eq!(l.x[k], s.x[k], epsilon = 1e-8);
        }
    }

    #[test]
    fn degenerate_inputs() {
        let a = SparseMatrix::new(2);
        let r = lsqr(&a, &[], &LsqrOptions::default()).unwrap();
        assert_eq!(r.stop, LsqrStop::ZeroSolution);
        assert_eq!(r.x, vec![0.0, 0.0]);
        let mut a = SparseMatrix::new(2);
        a.push_row(&[(0, 1.0)]).unwrap();
        assert!(lsqr(&a, &[1.0, 2.0], &LsqrOptions::default()).is_err());
        assert!(lsqr(&a, &[f64::NAN], &LsqrOptions::default()).is_err());
        let mut inf = SparseMatrix::new(1);
        inf.push_row(&[(0, f64::NAN)]).unwrap();
        assert!(lsqr(&inf, &[1.0], &LsqrOptions::default()).is_err());
        assert!(svd_solve(&a, &[1.0, 2.0], 1e-12).is_err());
        assert!(svd_solve(&a, &[f64::INFINITY], 1e-12).is_err());
        // Rank-deficient: column 1 is empty.
        let s = svd_solve(&a, &[2.0], 1e-12).unwrap();
        assert_eq!(s.rank_deficiency, 1);
        assert_abs_diff_eq!(s.x[0], 2.0, epsilon = 1e-12);
        assert_abs_diff_eq!(s.x[1], 0.0);
        let s = svd_solve(&SparseMatrix::new(0), &[], 1e-12).unwrap();
        assert!(s.x.is_empty());
        let mut inf = SparseMatrix::new(1);
        inf.push_row(&[(0, f64::INFINITY)]).unwrap();
        assert!(svd_solve(&inf, &[1.0], 1e-12).is_err());
        // Iteration limit.
        let (a, b) = random_sparse(30, 10, 1);
        let r = lsqr(
            &a,
            &b,
            &LsqrOptions {
                iter_lim: 2,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(r.stop, LsqrStop::IterationLimit);
        assert_eq!(r.iterations, 2);
        // Compatible system stops on test 1.
        let mut a = SparseMatrix::new(2);
        a.push_row(&[(0, 1.0)]).unwrap();
        a.push_row(&[(1, 2.0)]).unwrap();
        let r = lsqr(&a, &[1.0, 2.0], &LsqrOptions::default()).unwrap();
        assert!(matches!(
            r.stop,
            LsqrStop::Compatible | LsqrStop::CompatibleMachine
        ));
        assert_abs_diff_eq!(r.x[1], 1.0, epsilon = 1e-10);
        // Condition limit.
        let mut a = SparseMatrix::new(2);
        a.push_row(&[(0, 1.0), (1, 1.0)]).unwrap();
        a.push_row(&[(0, 1.0), (1, 1.0 + 1e-9)]).unwrap();
        a.push_row(&[(0, 1.0), (1, 1.0 - 1e-9)]).unwrap();
        let r = lsqr(
            &a,
            &[1.0, 0.0, 3.0],
            &LsqrOptions {
                conlim: 10.0,
                atol: 0.0,
                btol: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            matches!(
                r.stop,
                LsqrStop::ConditionLimit
                    | LsqrStop::ConditionMachine
                    | LsqrStop::LeastSquaresMachine
                    | LsqrStop::IterationLimit
            ),
            "{:?}",
            r.stop
        );
    }

    #[test]
    fn tsqr_spans_several_chunks() {
        let (a, b) = random_sparse(3 * CHUNK + 17, 8, 5);
        let s = svd_solve(&a, &b, 1e-12).unwrap();
        let l = lsqr(
            &a,
            &b,
            &LsqrOptions {
                atol: 1e-14,
                btol: 1e-14,
                ..Default::default()
            },
        )
        .unwrap();
        for k in 0..8 {
            assert_abs_diff_eq!(l.x[k], s.x[k], epsilon = 1e-9);
        }
    }

    /// Columns 0 and 1 of a 3-column system are nearly parallel: their
    /// small singular value, `eps` relative, is cut or kept by `rcond`.
    fn near_parallel(eps: f64) -> (SparseMatrix, Vec<f64>) {
        let mut a = SparseMatrix::new(3);
        a.push_row(&[(0, 1.0), (1, 1.0), (2, 0.5)]).unwrap();
        a.push_row(&[(0, 1.0), (1, 1.0 + eps), (2, -0.5)]).unwrap();
        a.push_row(&[(0, 2.0), (1, 2.0), (2, 1.0)]).unwrap();
        a.push_row(&[(0, -1.0), (1, -1.0 - eps), (2, 2.0)]).unwrap();
        (a, vec![1.0, 2.0, 0.5, -1.0])
    }

    #[test]
    fn rank_cutoff_truncates_small_singular_values() {
        let (a, b) = near_parallel(1e-12);
        // Cut: the minimum-norm solution splits the parallel columns
        // evenly and stays small.
        let cut = svd_solve(&a, &b, 1e-10).unwrap();
        assert_eq!(cut.rank_deficiency, 1);
        assert_abs_diff_eq!(cut.x[0], cut.x[1], epsilon = 1e-6);
        assert!(cut.x.iter().all(|v| v.abs() < 10.0));
        assert!(cut.condition > 1.0 && cut.condition < 1e3);
        assert_eq!(cut.cov_diag.len(), 3);
        assert!(cut.cov_diag.iter().all(|v| *v < 10.0));
        // Kept: the tiny singular value blows the solution up.
        let kept = svd_solve(&a, &b, 1e-14).unwrap();
        assert_eq!(kept.rank_deficiency, 0);
        assert!(kept.x[0].abs() > 1e6, "{:?}", kept.x);
        assert!(kept.condition > 1e10);
        // The smallest singular value lies between the two cutoffs.
        let s = &cut.singular_values;
        assert!(s[2] < 1e-10 * s[0] && s[2] > 1e-14 * s[0]);
        assert!(s.windows(2).all(|w| w[0] >= w[1]));
    }

    #[test]
    fn badly_scaled_systems_end() {
        // Fuzz regression: this system with rcond NaN never returned.
        const T: f64 = f64::MIN_POSITIVE;
        let rows: Vec<Vec<(usize, f64)>> = vec![
            vec![(2, T), (10, 7.25)],
            vec![(6, -2.148e139), (8, 7.25)],
            vec![(2, T), (6, T)],
            vec![(6, T), (10, -9.6)],
            vec![(8, 7.25), (8, 7.25)],
            vec![(6, 1.2e-279), (6, T)],
            vec![(9, 9.98)],
            vec![(3, 10.0), (3, -9.6)],
            vec![(1, 7.25), (8, 5.77)],
            vec![(3, 5.76)],
        ];
        let mut a = SparseMatrix::new(11);
        for r in &rows {
            a.push_row(r).unwrap();
        }
        let b: Vec<f64> = (0..rows.len()).map(|i| 0.1 * i as f64 - 0.4).collect();
        assert!(svd_solve(&a, &b, f64::NAN).is_err());
        assert!(svd_solve(&a, &b, 1.0).is_err());
        // A valid rcond returns, with a solution or an error.
        let _ = svd_solve(&a, &b, 1e-10);
        // Fuzz regression: an entry of 1e139 made nalgebra's SVD panic on
        // a NaN singular value; scaled, it solves.
        let rows: Vec<Vec<(usize, f64)>> = vec![
            vec![],
            vec![],
            vec![(7, -9.76470586372649), (3, 0.0)],
            vec![(3, 0.0)],
            vec![(7, -9.764705882352942)],
            vec![(3, 0.0)],
            vec![(3, 0.0), (3, 0.0), (3, 0.0), (7, 0.0)],
            vec![(0, 0.0)],
            vec![(6, -2.1482046286597442e139), (8, 7.2555123123469585)],
            vec![],
            vec![],
            vec![(9, 9.999935375526533), (3, 9.983455883335196)],
            vec![],
            vec![(9, 5.764503482674366)],
            vec![],
            vec![(0, 1.40780185149233)],
        ];
        let b = [
            0.7254901960784315,
            0.7254901960784315,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.9529178654665402,
            0.7254901960784315,
            0.7254901960784315,
            -0.9602725761850068,
            1.0,
            -0.829779412092124,
            0.7254812744738257,
            0.7254901960784315,
            -1.0,
        ];
        let mut a = SparseMatrix::new(11);
        for r in &rows {
            a.push_row(r).unwrap();
        }
        let s = svd_solve(&a, &b, 0.000024200843885587723).unwrap();
        assert!(s.x.iter().all(|v| v.is_finite()));
        assert!((s.singular_values[0] / 2.1482046286597442e139 - 1.0).abs() < 1e-12);
        // Fuzz regression: a single subnormal entry made the scale 2^-1040
        // overflow to infinity.
        let mut a = SparseMatrix::new(2);
        a.push_row(&[(1, 1.70425387447e-313)]).unwrap();
        let s = svd_solve(&a, &[f64::MIN_POSITIVE], 0.0).unwrap();
        assert!((s.x[1] - f64::MIN_POSITIVE / 1.70425387447e-313).abs() < 1e-9);
        assert_eq!(s.singular_values[0], 1.70425387447e-313);
        let err = svd_solve(&a, &[1.0], 0.0).unwrap_err();
        assert!(err.to_string().contains("overflows"), "{err}");
    }

    #[test]
    fn overflowing_systems_are_errors() {
        // Fuzz regression: finite but huge values overflowed the QR to NaN,
        // on which the dense SVD panicked.
        let mut a = SparseMatrix::new(2);
        a.push_row(&[(0, f64::MAX), (1, f64::MAX)]).unwrap();
        a.push_row(&[(0, f64::MAX), (1, 1.0)]).unwrap();
        a.push_row(&[(1, 1.0)]).unwrap();
        let err = svd_solve(&a, &[1.0, 1.0, 1.0], 1e-12).unwrap_err();
        assert!(err.to_string().contains("overflows"), "{err}");
    }

    proptest! {
        #[test]
        fn rank_cutoff_bounds_the_solution(seed in 0u64..500, eps in 1e-13f64..1e-11) {
            // A random well-posed system with one column duplicated up to
            // `eps`: the truncated solution stays bounded by the data.
            let (mut a, b) = random_sparse(30, 5, seed);
            let mut aug = SparseMatrix::new(6);
            for i in 0..a.nrows() {
                let mut row: Vec<(usize, f64)> = a.row(i).collect();
                let v0: f64 = row.iter().filter(|e| e.0 == 0).map(|e| e.1).sum();
                row.push((5, v0 * (1.0 + eps * ((i % 3) as f64 - 1.0))));
                aug.push_row(&row).unwrap();
            }
            a = aug;
            let s = svd_solve(&a, &b, 1e-10).unwrap();
            prop_assert_eq!(s.rank_deficiency, 1);
            let bn = b.iter().map(|v| v * v).sum::<f64>().sqrt();
            let smin = s.singular_values[4];
            let xn = s.x.iter().map(|v| v * v).sum::<f64>().sqrt();
            prop_assert!(xn <= bn / smin * (1.0 + 1e-6), "{} {}", xn, bn / smin);
        }

        #[test]
        fn lsqr_against_svd(seed in 0u64..1000, n in 2usize..10, extra in 5usize..40) {
            let (a, b) = random_sparse(n + extra, n, seed);
            let s = svd_solve(&a, &b, 1e-12).unwrap();
            let cond = s.singular_values[0] / s.singular_values[n - 1];
            prop_assume!(s.rank_deficiency == 0 && cond < 1e3);
            let l = lsqr(&a, &b, &LsqrOptions { atol: 1e-15, btol: 1e-15, iter_lim: 50 * n, ..Default::default() }).unwrap();
            let scale = s.x.iter().fold(1.0f64, |m, v| m.max(v.abs()));
            for k in 0..n {
                prop_assert!((l.x[k] - s.x[k]).abs() < 1e-7 * scale * cond);
            }
        }
    }
}
