//! Calendar helpers: times are seconds relative to 1970-01-01T00:00:00
//! (proleptic Gregorian, no leap seconds).

/// Days since 1970-01-01 of a civil date (Howard Hinnant's algorithm).
pub fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = month as i64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + day as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Civil date (year, month, day) of a day count since 1970-01-01.
pub fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Broken-down date and time, as written in NonLinLoc files.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DateTime {
    /// Year.
    pub year: i64,
    /// Month 1-12.
    pub month: u32,
    /// Day of month 1-31.
    pub day: u32,
    /// Hour. [`day_time`] and [`epoch_time`] keep it in 0-23;
    /// [`split_time`] returns more than 23 for an offset beyond one day.
    pub hour: i64,
    /// Minute 0-59.
    pub minute: i64,
    /// Seconds.
    pub sec: f64,
}

/// Split `day_start + offset` into date and hour/minute/second relative to
/// the day starting at `day_start` (seconds since the epoch, a multiple of
/// 86400), following `hypotime2hrminsec`: hours and minutes are truncated
/// toward zero, so a negative offset gives a negative second.
pub fn split_time(day_start: f64, offset: f64) -> DateTime {
    let (year, month, day) = civil_from_days((day_start / 86400.0).round() as i64);
    let hour = (offset / 3600.0).trunc();
    let rem = offset - hour * 3600.0;
    let minute = (rem / 60.0).trunc();
    let sec = rem - minute * 60.0;
    DateTime {
        year,
        month,
        day,
        hour: hour as i64,
        minute: minute as i64,
        sec,
    }
}

/// Date and time of `offset` seconds after the start of day `day` (days
/// since 1970-01-01), normalized to `0 <= hour*3600 + minute*60 + sec <
/// 86400` (`reset_hypodatetime`).
pub fn day_time(day: i64, offset: f64) -> DateTime {
    let shift = (offset / 86400.0).floor();
    let rem = offset - shift * 86400.0;
    let mut t = split_time((day + shift as i64) as f64 * 86400.0, rem);
    // Guard against rounding of `rem` to exactly one day.
    if t.hour >= 24 {
        t = split_time((day + shift as i64 + 1) as f64 * 86400.0, 0.0);
    }
    t
}

/// Date and time of `t` seconds since 1970-01-01.
pub fn epoch_time(t: f64) -> DateTime {
    day_time(0, t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn day_time_normalizes() {
        let t = day_time(1, -1.5);
        assert_eq!(
            (t.year, t.month, t.day, t.hour, t.minute),
            (1970, 1, 1, 23, 59)
        );
        assert!((t.sec - 58.5).abs() < 1e-9);
        let t = day_time(0, 86400.0 + 3661.25);
        assert_eq!((t.day, t.hour, t.minute), (2, 1, 1));
        let t = day_time(0, -1e-12);
        assert_eq!((t.day, t.hour), (1, 0));
    }

    #[test]
    fn civil_round_trip() {
        for days in [-800_000, -1, 0, 1, 59, 365, 11_016, 18_262, 2_000_000] {
            let (y, m, d) = civil_from_days(days);
            assert_eq!(days_from_civil(y, m, d), days);
        }
        assert_eq!(days_from_civil(2020, 1, 1), 18_262);
        assert_eq!(civil_from_days(18_262), (2020, 1, 1));
        assert_eq!(civil_from_days(18_262 + 59), (2020, 2, 29));
        let t = epoch_time(18_262.0 * 86400.0 + 3661.5);
        assert_eq!(
            (t.year, t.month, t.day, t.hour, t.minute),
            (2020, 1, 1, 1, 1)
        );
        assert_eq!(t.sec, 1.5);
    }

    #[test]
    fn split() {
        let t = split_time(86400.0, 3723.25);
        assert_eq!(
            (t.year, t.month, t.day, t.hour, t.minute),
            (1970, 1, 2, 1, 2)
        );
        assert!((t.sec - 3.25).abs() < 1e-12);
        let t = split_time(86400.0, -1.5);
        assert_eq!((t.hour, t.minute), (0, 0));
        assert!((t.sec + 1.5).abs() < 1e-12);
    }
}
