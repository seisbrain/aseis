//! The taper windows of ``Trace.taper``: SciPy's ``scipy.signal.windows``
//! (symmetric by default, ``sym=False`` for periodic) and ObsPy's
//! ``cosine_taper``.

use std::f64::consts::PI;

use crate::error::{Result, WaveformError};

/// A window type with its parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Window {
    /// ``barthann``
    Barthann,
    /// ``bartlett``
    Bartlett,
    /// ``blackman``
    Blackman,
    /// ``blackmanharris``
    Blackmanharris,
    /// ``bohman``
    Bohman,
    /// ``boxcar``
    Boxcar,
    /// ObsPy's ``cosine_taper`` with ``p = 1`` (as ``Trace.taper`` calls it).
    Cosine {
        /// Half-cosine (``True``, the default) or quarter-cosine taper.
        halfcosine: bool,
        /// SAC's convention: the second and third indices are already
        /// tapered.
        sactaper: bool,
    },
    /// ``flattop``
    Flattop,
    /// ``gaussian`` with standard deviation ``std`` (samples).
    Gaussian {
        /// Standard deviation in samples.
        std: f64,
    },
    /// ``general_gaussian`` with shape ``p`` and width ``sig``.
    GeneralGaussian {
        /// Shape parameter (1 is a Gaussian).
        p: f64,
        /// Standard deviation in samples.
        sig: f64,
    },
    /// ``hamming``
    Hamming,
    /// ``hann``
    Hann,
    /// ``kaiser`` with shape ``beta``.
    Kaiser {
        /// Shape parameter.
        beta: f64,
    },
    /// ``nuttall``
    Nuttall,
    /// ``parzen``
    Parzen,
    /// ``triang``
    Triang,
}

/// ``np.linspace(start, stop, num)``.
pub(crate) fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 0 {
        return Vec::new();
    }
    let div = num.saturating_sub(1) as f64;
    let delta = stop - start;
    if num == 1 {
        // numpy: an undefined step; y = [0] * delta + start.
        return vec![0.0 * delta + start];
    }
    let step = delta / div;
    let mut y: Vec<f64> = if step == 0.0 {
        (0..num).map(|i| i as f64 / div * delta + start).collect()
    } else {
        (0..num).map(|i| i as f64 * step + start).collect()
    };
    y[num - 1] = stop;
    y
}

fn general_cosine(m: usize, a: &[f64]) -> Vec<f64> {
    let fac = linspace(-PI, PI, m);
    fac.iter()
        .map(|&f| {
            let mut w = 0.0;
            for (k, &ak) in a.iter().enumerate() {
                w += ak * (k as f64 * f).cos();
            }
            w
        })
        .collect()
}

/// The modified Bessel function of the first kind of order 0 (power
/// series; every term is positive, so it is accurate to a few ulp).
fn i0(x: f64) -> f64 {
    let q = x * x / 4.0;
    let (mut term, mut sum, mut k) = (1.0_f64, 1.0_f64, 1.0_f64);
    loop {
        term *= q / (k * k);
        sum += term;
        if term <= sum * 1e-17 || !sum.is_finite() {
            return sum;
        }
        k += 1.0;
    }
}

/// ObsPy's ``cosine_taper(npts, p=1.0, halfcosine=..., sactaper=...)``.
fn cosine_taper(npts: usize, halfcosine: bool, sactaper: bool) -> Vec<f64> {
    let n = npts as i64;
    let frac = (npts as f64 / 2.0) as i64; // int(npts * 1.0 / 2.0)
    let (idx1, mut idx2, mut idx3, idx4) = (0_i64, frac - 1, n - frac, n - 1);
    if sactaper {
        idx2 += 1;
        idx3 -= 1;
    }
    if idx1 == idx2 {
        idx2 += 1;
    }
    if idx3 == idx4 {
        idx3 -= 1;
    }
    let mut w = vec![0.0; npts];
    // numpy slice assignment with Python slice semantics.
    let range = |a: i64, b: i64| crate::pyslice::range(npts, Some(a), Some(b));
    for i in range(idx1, idx2 + 1) {
        let x = i as f64;
        w[i] = if halfcosine {
            0.5 * (1.0 - (PI * (x - idx1 as f64) / (idx2 - idx1) as f64).cos())
        } else {
            (-(PI / 2.0 * (idx2 as f64 - x) / (idx2 - idx1) as f64)).cos()
        };
    }
    for i in range(idx2 + 1, idx3) {
        w[i] = 1.0;
    }
    for i in range(idx3, idx4 + 1) {
        let x = i as f64;
        w[i] = if halfcosine {
            0.5 * (1.0 + (PI * (idx3 as f64 - x) / (idx4 - idx3) as f64).cos())
        } else {
            (PI / 2.0 * (idx3 as f64 - x) / (idx4 - idx3) as f64).cos()
        };
    }
    w
}

impl Window {
    /// The window of `m` points; `sym = false` gives the periodic window
    /// (SciPy's ``sym=False``; ignored by ``cosine``).
    pub fn values(&self, m: usize, sym: bool) -> Vec<f64> {
        if let Self::Cosine {
            halfcosine,
            sactaper,
        } = *self
        {
            return cosine_taper(m, halfcosine, sactaper);
        }
        if m <= 1 {
            return vec![1.0; m];
        }
        let mm = if sym { m } else { m + 1 };
        let mf = mm as f64;
        let n = || (0..mm).map(|i| i as f64);
        let mut w: Vec<f64> = match *self {
            Self::Boxcar => vec![1.0; mm],
            Self::Hann => general_cosine(mm, &[0.5, 0.5]),
            Self::Hamming => general_cosine(mm, &[0.54, 0.46]),
            Self::Blackman => general_cosine(mm, &[0.42, 0.5, 0.08]),
            Self::Nuttall => {
                general_cosine(mm, &[0.363_581_9, 0.489_177_5, 0.136_599_5, 0.010_641_1])
            }
            Self::Blackmanharris => general_cosine(mm, &[0.358_75, 0.488_29, 0.141_28, 0.011_68]),
            Self::Flattop => general_cosine(
                mm,
                &[
                    0.215_578_95,
                    0.416_631_58,
                    0.277_263_158,
                    0.083_578_947,
                    0.006_947_368,
                ],
            ),
            Self::Triang => {
                let half = mm.div_ceil(2);
                let w: Vec<f64> = (1..=half)
                    .map(|k| {
                        let k = k as f64;
                        if mm % 2 == 0 {
                            (2.0 * k - 1.0) / mf
                        } else {
                            2.0 * k / (mf + 1.0)
                        }
                    })
                    .collect();
                let tail = if mm % 2 == 0 { half } else { half - 1 };
                let mut out = w.clone();
                out.extend(w[..tail].iter().rev());
                out
            }
            Self::Parzen => n()
                .map(|i| {
                    let a = (i - (mf - 1.0) / 2.0).abs();
                    let r = a / (mf / 2.0);
                    if a <= (mf - 1.0) / 4.0 {
                        1.0 - 6.0 * (r * r) + 6.0 * r.powf(3.0)
                    } else {
                        2.0 * (1.0 - r).powf(3.0)
                    }
                })
                .collect(),
            Self::Bohman => {
                let fac = linspace(-1.0, 1.0, mm);
                let mut w = vec![0.0; mm];
                for i in 1..mm - 1 {
                    let f = fac[i].abs();
                    w[i] = (1.0 - f) * (PI * f).cos() + 1.0 / PI * (PI * f).sin();
                }
                w
            }
            Self::Bartlett => n()
                .map(|i| {
                    if i <= (mf - 1.0) / 2.0 {
                        2.0 * i / (mf - 1.0)
                    } else {
                        2.0 - 2.0 * i / (mf - 1.0)
                    }
                })
                .collect(),
            Self::Barthann => n()
                .map(|i| {
                    let fac = (i / (mf - 1.0) - 0.5).abs();
                    0.62 - 0.48 * fac + 0.38 * (2.0 * PI * fac).cos()
                })
                .collect(),
            Self::Kaiser { beta } => {
                let alpha = (mf - 1.0) / 2.0;
                let d = i0(beta);
                n().map(|i| {
                    let r = (i - alpha) / alpha;
                    i0(beta * (1.0 - r * r).sqrt()) / d
                })
                .collect()
            }
            Self::Gaussian { std } => {
                let sig2 = 2.0 * std * std;
                n().map(|i| {
                    let x = i - (mf - 1.0) / 2.0;
                    (-(x * x) / sig2).exp()
                })
                .collect()
            }
            Self::GeneralGaussian { p, sig } => n()
                .map(|i| {
                    let x = i - (mf - 1.0) / 2.0;
                    (-0.5 * (x / sig).abs().powf(2.0 * p)).exp()
                })
                .collect(),
            Self::Cosine { .. } => unreachable!("handled above"),
        };
        if !sym {
            w.pop();
        }
        w
    }

    /// The window named as in ObsPy's ``taper`` entry points, with its
    /// parameters (``None`` where it takes none or one is missing).
    pub fn from_name(name: &str, params: &WindowParams) -> Result<Self> {
        let need = |v: Option<f64>, what: &str| {
            v.ok_or_else(|| WaveformError::invalid(format!("taper type '{name}' needs '{what}'")))
        };
        Ok(match name {
            "barthann" => Self::Barthann,
            "bartlett" => Self::Bartlett,
            "blackman" => Self::Blackman,
            "blackmanharris" => Self::Blackmanharris,
            "bohman" => Self::Bohman,
            "boxcar" => Self::Boxcar,
            "cosine" => Self::Cosine {
                halfcosine: params.halfcosine,
                sactaper: params.sactaper,
            },
            "flattop" => Self::Flattop,
            "gaussian" => Self::Gaussian {
                std: need(params.std, "std")?,
            },
            "general_gaussian" => Self::GeneralGaussian {
                p: need(params.p, "p")?,
                sig: need(params.sig, "sig")?,
            },
            "hamming" => Self::Hamming,
            "hann" => Self::Hann,
            "kaiser" => Self::Kaiser {
                beta: need(params.beta, "beta")?,
            },
            "nuttall" => Self::Nuttall,
            "parzen" => Self::Parzen,
            "triang" => Self::Triang,
            other => {
                return Err(WaveformError::invalid(format!(
                    "unknown taper type '{other}'"
                )));
            }
        })
    }
}

/// Parameters of the windows that take any (see [`Window::from_name`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowParams {
    /// ``gaussian`` standard deviation.
    pub std: Option<f64>,
    /// ``general_gaussian`` shape.
    pub p: Option<f64>,
    /// ``general_gaussian`` width.
    pub sig: Option<f64>,
    /// ``kaiser`` shape.
    pub beta: Option<f64>,
    /// ``cosine``: half-cosine taper.
    pub halfcosine: bool,
    /// ``cosine``: SAC convention.
    pub sactaper: bool,
}

impl Default for WindowParams {
    fn default() -> Self {
        Self {
            std: None,
            p: None,
            sig: None,
            beta: None,
            halfcosine: true,
            sactaper: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn close(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert_abs_diff_eq!(*x, *y, epsilon = 1e-12);
        }
    }

    #[test]
    fn known_windows() {
        // Values from scipy.signal.windows 1.18.
        close(&Window::Hann.values(5, true), &[0.0, 0.5, 1.0, 0.5, 0.0]);
        close(&Window::Hann.values(4, false), &[0.0, 0.5, 1.0, 0.5]);
        close(&Window::Triang.values(4, true), &[0.25, 0.75, 0.75, 0.25]);
        close(
            &Window::Triang.values(5, true),
            &[1.0 / 3.0, 2.0 / 3.0, 1.0, 2.0 / 3.0, 1.0 / 3.0],
        );
        close(
            &Window::Bartlett.values(5, true),
            &[0.0, 0.5, 1.0, 0.5, 0.0],
        );
        close(&Window::Boxcar.values(3, true), &[1.0; 3]);
        close(&Window::Bohman.values(3, true), &[0.0, 1.0, 0.0]);
        close(&Window::Kaiser { beta: 0.0 }.values(4, true), &[1.0; 4]);
        close(&Window::Hann.values(1, true), &[1.0]);
        assert!(Window::Hann.values(0, true).is_empty());
        close(
            &Window::Cosine {
                halfcosine: true,
                sactaper: false,
            }
            .values(2, true),
            &[1.0, 0.0],
        );
        close(
            &Window::Cosine {
                halfcosine: true,
                sactaper: false,
            }
            .values(5, true),
            &[0.0, 1.0, 1.0, 1.0, 0.0],
        );
        assert_abs_diff_eq!(i0(1.0), 1.266_065_877_752_008_4, epsilon = 1e-15);
        assert_abs_diff_eq!(i0(20.0) / 4.355_828_255_955_353e7, 1.0, epsilon = 1e-14);
    }

    #[test]
    fn names() {
        let p = WindowParams::default();
        assert_eq!(Window::from_name("hann", &p).unwrap(), Window::Hann);
        assert!(Window::from_name("kaiser", &p).is_err());
        assert!(Window::from_name("chebwin", &p).is_err());
        let p = WindowParams {
            beta: Some(2.0),
            ..p
        };
        assert_eq!(
            Window::from_name("kaiser", &p).unwrap(),
            Window::Kaiser { beta: 2.0 }
        );
    }

    #[test]
    fn linspace_matches_numpy() {
        assert_eq!(linspace(0.0, 1.0, 5), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(linspace(2.0, 2.0, 3), vec![2.0; 3]);
        assert_eq!(linspace(0.0, 1.0, 1), vec![0.0]);
        assert!(linspace(0.0, 1.0, 0).is_empty());
    }
}
