//! ``Trace.taper``.

use crate::error::{Result, WaveformError};
use crate::window::Window;

/// Which ends of the trace to taper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// Both ends.
    Both,
    /// The start only.
    Left,
    /// The end only.
    Right,
}

/// The parameters of ``Trace.taper``.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Taper {
    /// Largest taper half-length as a fraction of the trace length.
    pub max_percentage: Option<f64>,
    /// Largest taper half-length in seconds.
    pub max_length: Option<f64>,
    /// The window whose halves form the taper.
    pub window: Window,
    /// SciPy's ``sym`` (``false``: periodic window).
    pub sym: bool,
    /// Which ends to taper.
    pub side: Side,
}

/// What [`taper`] reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TaperOutcome {
    /// Every requested half-length exceeded half the trace (ObsPy warns
    /// "The requested taper is longer than the trace").
    pub shortened: bool,
}

/// ``int(x)`` of a finite float (saturating beyond the ``i64`` range).
fn py_int(x: f64, what: &str) -> Result<i64> {
    if !x.is_finite() {
        return Err(WaveformError::invalid(format!("{what} is not finite")));
    }
    Ok(x.trunc() as i64)
}

/// The taper multipliers of a trace of `npts` samples at `sampling_rate`,
/// or ``None`` when the trace is empty.
pub fn taper_window(
    npts: usize,
    sampling_rate: f64,
    t: &Taper,
) -> Result<(Vec<f64>, TaperOutcome)> {
    let (wlen, outcome) = half_length(npts, sampling_rate, t)?;
    let m = if 2 * wlen == npts {
        2 * wlen
    } else {
        2 * wlen + 1
    };
    let sides = t.window.values(m, t.sym);
    let mut w = vec![1.0; npts];
    let right = &sides[sides.len() - wlen..];
    if t.side != Side::Right {
        w[..wlen].copy_from_slice(&sides[..wlen]);
    }
    if t.side != Side::Left {
        w[npts - wlen..].copy_from_slice(right);
    }
    Ok((w, outcome))
}

/// The taper half-length in samples (checks the lengths without building
/// the window; [`taper`] fails exactly when this does).
pub fn half_length(npts: usize, sampling_rate: f64, t: &Taper) -> Result<(usize, TaperOutcome)> {
    let n = i64::try_from(npts).map_err(|_| WaveformError::invalid("trace too long"))?;
    let mut lengths = Vec::with_capacity(3);
    if let Some(p) = t.max_percentage {
        lengths.push(py_int(p * npts as f64, "max_percentage * npts")?);
    }
    if let Some(l) = t.max_length {
        lengths.push(py_int(l * sampling_rate, "max_length * sampling_rate")?);
    }
    let shortened = lengths.iter().all(|&h| h.saturating_mul(2) > n);
    lengths.push(n / 2);
    let wlen = *lengths.iter().min().expect("at least one length");
    if wlen < 0 {
        return Err(WaveformError::invalid(
            "the taper length is negative (negative max_percentage or max_length)",
        ));
    }
    Ok((wlen as usize, TaperOutcome { shortened }))
}

/// Tapers `data` in place; masked samples (`mask` true) are left as they
/// are, as numpy's masked in-place multiply does.
pub fn taper(
    data: &mut [f64],
    mask: Option<&[bool]>,
    sampling_rate: f64,
    t: &Taper,
) -> Result<TaperOutcome> {
    if data.is_empty() {
        return Ok(TaperOutcome::default());
    }
    let (w, outcome) = taper_window(data.len(), sampling_rate, t)?;
    match mask {
        Some(mask) => {
            for ((x, w), &m) in data.iter_mut().zip(&w).zip(mask) {
                if !m {
                    *x *= w;
                }
            }
        }
        None => data.iter_mut().zip(&w).for_each(|(x, w)| *x *= w),
    }
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(p: Option<f64>, l: Option<f64>, side: Side) -> Taper {
        Taper {
            max_percentage: p,
            max_length: l,
            window: Window::Hann,
            sym: true,
            side,
        }
    }

    #[test]
    fn lengths_and_sides() {
        let mut d = vec![1.0; 10];
        let out = taper(&mut d, None, 1.0, &spec(Some(0.2), None, Side::Both)).unwrap();
        assert!(!out.shortened);
        // wlen 2, window of 5 points: 0, 0.5, 1, 0.5, 0.
        assert_eq!(d, vec![0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0]);
        let mut d = vec![1.0; 10];
        taper(&mut d, None, 1.0, &spec(Some(0.2), Some(1.0), Side::Left)).unwrap();
        assert_eq!(
            d,
            vec![0.0; 1]
                .into_iter()
                .chain(vec![1.0; 9])
                .collect::<Vec<_>>()
        );
        let mut d = vec![1.0; 10];
        taper(&mut d, None, 1.0, &spec(Some(0.2), None, Side::Right)).unwrap();
        assert_eq!(&d[7..], &[1.0, 0.5, 0.0]);
        // No limit: ObsPy warns and tapers the whole trace.
        let mut d = vec![1.0; 4];
        let out = taper(&mut d, None, 1.0, &spec(None, None, Side::Both)).unwrap();
        assert!(out.shortened);
        let mut d = vec![1.0; 4];
        let mask = [true, false, false, true];
        taper(&mut d, Some(&mask), 1.0, &spec(Some(0.5), None, Side::Both)).unwrap();
        assert_eq!(d[0], 1.0);
        assert!(taper(&mut d, None, 1.0, &spec(Some(-0.5), None, Side::Both)).is_err());
        assert!(taper(&mut d, None, 1.0, &spec(Some(f64::NAN), None, Side::Both)).is_err());
        let mut empty: Vec<f64> = vec![];
        taper(&mut empty, None, 1.0, &spec(Some(0.1), None, Side::Both)).unwrap();
    }
}
