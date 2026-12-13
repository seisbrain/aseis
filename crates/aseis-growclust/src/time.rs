//! Conversion between calendar dates and seconds since 1970-01-01 (UTC,
//! proleptic Gregorian calendar, no leap seconds).

/// Days since 1970-01-01 of a civil date (H. Hinnant's algorithm).
fn days_from_civil(y: i128, m: i128, d: i128) -> i128 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Civil date of a day count since 1970-01-01.
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (
        if m <= 2 {
            yoe + era * 400 + 1
        } else {
            yoe + era * 400
        },
        m,
        d,
    )
}

/// Seconds since 1970-01-01 of a calendar time. Out-of-range fields
/// (month 13, day 0, second 61.5, ...) carry over arithmetically; any i64
/// field values are accepted without overflow.
pub fn epoch_seconds(year: i64, month: i64, day: i64, hour: i64, minute: i64, second: f64) -> f64 {
    let month = i128::from(month);
    let y = i128::from(year) + (month - 1).div_euclid(12);
    let m = (month - 1).rem_euclid(12) + 1;
    let days = days_from_civil(y, m, 1) + i128::from(day) - 1;
    ((days * 24 + i128::from(hour)) * 60 + i128::from(minute)) as f64 * 60.0 + second
}

/// Largest field magnitude accepted by [`file_time`] for the month, day,
/// hour and minute.
const MAX_FIELD: i64 = 1_000_000;

/// [`epoch_seconds`] of a date read from a file: `None` unless the year is
/// in 0..=9999 (the original reads it as `i4`), the other integer fields
/// are within +-10^6, the second is finite and the normalized date (e.g.
/// month 0 is December of the year before) is still in years 0..=9999, so
/// that the writers can print it.
pub(crate) fn file_time(y: i64, mo: i64, d: i64, h: i64, mi: i64, s: f64) -> Option<f64> {
    let small = [mo, d, h, mi].iter().all(|v| v.abs() <= MAX_FIELD);
    if !((0..=9999).contains(&y) && small && s.is_finite()) {
        return None;
    }
    let t = epoch_seconds(y, mo, d, h, mi, s);
    (0..=9999).contains(&calendar_ms(t).year).then_some(t)
}

/// [`calendar`] of `t` rounded to the millisecond, as the writers print
/// it: a second of 59.9996 becomes 0.000 of the next minute, not 60.000.
pub(crate) fn calendar_ms(t: f64) -> CalendarTime {
    calendar((t * 1000.0).round() / 1000.0)
}

/// Largest |t| (s) that [`calendar`] converts; larger values are clamped
/// (about 3 million years).
const MAX_CALENDAR_SECONDS: f64 = 1e14;

/// A calendar time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CalendarTime {
    /// Year.
    pub year: i64,
    /// Month (1-12).
    pub month: i64,
    /// Day (1-31).
    pub day: i64,
    /// Hour (0-23).
    pub hour: i64,
    /// Minute (0-59).
    pub minute: i64,
    /// Second in [0, 60).
    pub second: f64,
}

/// Calendar time of `t` seconds since 1970-01-01. `t` is clamped to
/// +-10^14 s; NaN gives 1970-01-01 00:00 with a NaN second.
pub fn calendar(t: f64) -> CalendarTime {
    if t.is_nan() {
        let mut c = calendar(0.0);
        c.second = f64::NAN;
        return c;
    }
    let t = t.clamp(-MAX_CALENDAR_SECONDS, MAX_CALENDAR_SECONDS);
    let minutes = (t / 60.0).floor();
    let mut second = t - minutes * 60.0;
    let mut minutes = minutes as i64;
    if second >= 60.0 {
        second -= 60.0;
        minutes += 1;
    }
    let days = minutes.div_euclid(1440);
    let rem = minutes.rem_euclid(1440);
    let (year, month, day) = civil_from_days(days);
    CalendarTime {
        year,
        month,
        day,
        hour: rem / 60,
        minute: rem % 60,
        second,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn known_dates() {
        assert_eq!(epoch_seconds(1970, 1, 1, 0, 0, 0.0), 0.0);
        assert_eq!(epoch_seconds(2000, 3, 1, 0, 0, 0.0), 951_868_800.0);
        // carries: Dec 31 23:59:60.5 is Jan 1 00:00:00.5
        let t = epoch_seconds(2011, 12, 31, 23, 59, 60.5);
        let c = calendar(t);
        assert_eq!(
            (c.year, c.month, c.day, c.hour, c.minute),
            (2012, 1, 1, 0, 0)
        );
        assert!((c.second - 0.5).abs() < 1e-6);
        assert_eq!(
            epoch_seconds(2012, 13, 1, 0, 0, 0.0),
            epoch_seconds(2013, 1, 1, 0, 0, 0.0)
        );
        assert_eq!(
            epoch_seconds(2012, 3, 0, 0, 0, 0.0),
            epoch_seconds(2012, 2, 29, 0, 0, 0.0)
        );
        let c = calendar(-0.25);
        assert_eq!(
            (c.year, c.month, c.day, c.hour, c.minute),
            (1969, 12, 31, 23, 59)
        );
    }

    #[test]
    fn extreme_fields_do_not_overflow() {
        let t = epoch_seconds(i64::MAX, i64::MAX, i64::MAX, i64::MAX, i64::MAX, 0.0);
        assert!(t.is_finite() && t > 1e20);
        assert!(epoch_seconds(i64::MIN, i64::MIN, i64::MIN, 0, 0, 0.0) < -1e20);
        assert_eq!(file_time(99_999, 1, 1, 0, 0, 0.0), None);
        assert_eq!(file_time(-1, 1, 1, 0, 0, 0.0), None);
        assert_eq!(file_time(2000, 1, 2_000_000, 0, 0, 0.0), None);
        assert_eq!(file_time(2000, 1, 1, 0, 0, f64::NAN), None);
        assert_eq!(file_time(1970, 1, 1, 0, 1, 0.5), Some(60.5));
        // Normalized dates must stay printable (fuzz/growclust inputs).
        assert_eq!(file_time(0, 0, 0, 0, 0, 0.0), None);
        assert_eq!(file_time(9999, 13, 1, 0, 0, 0.0), None);
        assert_eq!(file_time(2000, 1, 1, 0, 0, 1e300), None);
        assert!(file_time(0, 1, 1, 0, 0, 0.0).is_some());
        let c = calendar_ms(epoch_seconds(2000, 1, 1, 0, 0, 59.9996));
        assert_eq!((c.minute, c.second), (1, 0.0));
        for t in [f64::INFINITY, -1e300, 1e300] {
            let c = calendar(t);
            assert!(c.year.abs() > 1_000_000 && c.second.is_finite());
        }
        assert!(calendar(f64::NAN).second.is_nan());
    }

    proptest! {
        #[test]
        fn round_trip(y in 1800i64..2200, mo in 1i64..=12, d in 1i64..=28, h in 0i64..24, mi in 0i64..60, s in 0.0f64..59.999) {
            let c = calendar(epoch_seconds(y, mo, d, h, mi, s));
            prop_assert_eq!((c.year, c.month, c.day, c.hour, c.minute), (y, mo, d, h, mi));
            prop_assert!((c.second - s).abs() < 1e-5);
        }
    }
}
