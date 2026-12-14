//! ``Trace.max`` and ``Trace.normalize``.

/// ``Trace.max()``: the sample with the largest absolute value (the
/// maximum unless the minimum is larger in magnitude), skipping masked
/// samples, with its index; NaN propagates as in ``np.max``. ``None`` when
/// no sample is unmasked.
#[must_use]
pub fn trace_max(data: &[f64], mask: Option<&[bool]>) -> Option<(f64, usize)> {
    let mut hi: Option<(f64, usize)> = None;
    let mut lo: Option<(f64, usize)> = None;
    for (i, &x) in data.iter().enumerate() {
        if mask.is_some_and(|m| m[i]) {
            continue;
        }
        // np.max/np.min return the first NaN; once NaN, it stays.
        let better = |cur: Option<(f64, usize)>, greater: bool| match cur {
            None => true,
            Some((c, _)) if c.is_nan() => false,
            Some(_) if x.is_nan() => true,
            Some((c, _)) => {
                if greater {
                    x > c
                } else {
                    x < c
                }
            }
        };
        if better(hi, true) {
            hi = Some((x, i));
        }
        if better(lo, false) {
            lo = Some((x, i));
        }
    }
    let (hi, lo) = (hi?, lo?);
    Some(if lo.0.abs() > hi.0.abs() { lo } else { hi })
}

/// Divides the unmasked samples by ``|norm|`` (masked samples are left as
/// they are, as numpy's masked in-place division does).
pub fn normalize(data: &mut [f64], mask: Option<&[bool]>, norm: f64) {
    let d = norm.abs();
    match mask {
        Some(m) => data
            .iter_mut()
            .zip(m)
            .filter(|(_, m)| !**m)
            .for_each(|(x, _)| *x /= d),
        None => data.iter_mut().for_each(|x| *x /= d),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_and_normalize() {
        assert_eq!(trace_max(&[1.0, -3.0, 2.0], None), Some((-3.0, 1)));
        assert_eq!(trace_max(&[3.0, -3.0], None), Some((3.0, 0)));
        assert_eq!(
            trace_max(&[1.0, -3.0], Some(&[false, true])),
            Some((1.0, 0))
        );
        assert_eq!(trace_max(&[1.0], Some(&[true])), None);
        assert_eq!(trace_max(&[], None), None);
        let (v, i) = trace_max(&[1.0, f64::NAN, 5.0], None).unwrap();
        assert!(v.is_nan() && i == 1);
        let mut d = vec![2.0, -4.0];
        normalize(&mut d, None, -4.0);
        assert_eq!(d, vec![0.5, -1.0]);
        let mut d = vec![2.0, -4.0];
        normalize(&mut d, Some(&[true, false]), 2.0);
        assert_eq!(d, vec![2.0, -2.0]);
    }
}
