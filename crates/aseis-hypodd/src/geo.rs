//! Local Cartesian coordinates and civil time.
//!
//! HypoDD works in a flat Cartesian frame centred on each cluster: x east,
//! y north (km) and z the depth (km, positive down). The original's map
//! projection is not documented. Black-box probes of the reference binary
//! (PORTING.md) show that distant stations east and west of a cluster are
//! displaced northward as in a polyconic projection, so this module uses
//! the ellipsoidal American polyconic projection (Snyder, 1987, USGS
//! Professional Paper 1395, ch. 18) on the WGS-84 ellipsoid, with the
//! frame origin on the central meridian.

/// WGS-84 semi-major axis (km).
const A: f64 = 6378.137;
/// WGS-84 first eccentricity squared.
const E2: f64 = 6.694_379_990_14e-3;

/// Meridian arc length from the equator (km) at latitude `phi` (rad).
fn meridian_arc(phi: f64) -> f64 {
    let e4 = E2 * E2;
    let e6 = e4 * E2;
    A * ((1.0 - E2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * phi
        - (3.0 * E2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * (2.0 * phi).sin()
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * (4.0 * phi).sin()
        - (35.0 * e6 / 3072.0) * (6.0 * phi).sin())
}

/// sin(u) / u.
fn sinc(u: f64) -> f64 {
    if u.abs() < 1e-4 {
        1.0 - u * u / 6.0
    } else {
        u.sin() / u
    }
}

/// Wrap a longitude difference into [-180, 180) degrees.
pub(crate) fn wrap_dlon(d: f64) -> f64 {
    (d + 180.0).rem_euclid(360.0) - 180.0
}

/// Mean of longitudes, robust to the antimeridian (0 for none).
pub(crate) fn mean_longitude(lon: impl IntoIterator<Item = f64>) -> f64 {
    let mut it = lon.into_iter();
    let Some(first) = it.next() else {
        return 0.0;
    };
    let (mut sum, mut n) = (0.0, 1.0);
    for l in it {
        sum += wrap_dlon(l - first);
        n += 1.0;
    }
    wrap_dlon(first + sum / n)
}

/// A local east-north frame anchored at an origin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalFrame {
    /// Origin latitude (degrees).
    pub lat0: f64,
    /// Origin longitude (degrees).
    pub lon0: f64,
}

impl LocalFrame {
    /// Frame with origin at (`lat0`, `lon0`).
    pub fn new(lat0: f64, lon0: f64) -> Self {
        Self { lat0, lon0 }
    }

    /// Frame at the centroid of points (`lat`, `lon`): the mean latitude
    /// and the antimeridian-safe mean longitude.
    pub(crate) fn centroid(points: impl Iterator<Item = (f64, f64)> + Clone) -> Self {
        let n = points.clone().count().max(1) as f64;
        let lat0 = points.clone().map(|p| p.0).sum::<f64>() / n;
        Self::new(lat0, mean_longitude(points.map(|p| p.1)))
    }

    /// East and north offsets (km) of a point from the origin.
    pub fn to_xy(&self, lat: f64, lon: f64) -> (f64, f64) {
        let phi = lat.to_radians();
        let dl = wrap_dlon(lon - self.lon0).to_radians();
        let (sp, cp) = phi.sin_cos();
        let n = A / (1.0 - E2 * sp * sp).sqrt();
        // Polyconic: x = N cot(phi) sin(E), y = M - M0 + N cot(phi) (1 -
        // cos E) with E = dl sin(phi), written without dividing by sin(phi).
        let e = dl * sp;
        let x = n * cp * dl * sinc(e);
        let y = meridian_arc(phi) - meridian_arc(self.lat0.to_radians())
            + n * cp * dl * (0.5 * e).sin() * sinc(0.5 * e);
        (x, y)
    }

    /// Whether the east-north offset (km) of `p` maps to a latitude and
    /// longitude that map back to within a metre of it.
    pub fn maps(&self, p: [f64; 3]) -> bool {
        let (lat, lon) = self.to_latlon(p[0], p[1]);
        let (x, y) = self.to_xy(lat, lon);
        (x - p[0]).hypot(y - p[1]) <= 1e-3
    }

    /// Latitude and longitude (degrees) of an east-north offset (km), by
    /// Newton iteration on [`LocalFrame::to_xy`].
    pub fn to_latlon(&self, x: f64, y: f64) -> (f64, f64) {
        let (mut lat, mut lon) = (
            self.lat0 + y / 111.0,
            self.lon0 + x / (111.0 * self.lat0.to_radians().cos().max(0.01)),
        );
        let h = 1e-6;
        for _ in 0..30 {
            let (fx, fy) = self.to_xy(lat, lon);
            let (rx, ry) = (x - fx, y - fy);
            if rx.abs() < 1e-10 && ry.abs() < 1e-10 {
                break;
            }
            let (ax, ay) = self.to_xy(lat + h, lon);
            let (bx, by) = self.to_xy(lat, lon + h);
            let (j11, j21) = ((ax - fx) / h, (ay - fy) / h);
            let (j12, j22) = ((bx - fx) / h, (by - fy) / h);
            let det = j11 * j22 - j12 * j21;
            lat += (j22 * rx - j12 * ry) / det;
            lon += (-j21 * rx + j11 * ry) / det;
            lat = lat.clamp(-90.0, 90.0);
        }
        (lat, wrap_dlon(lon))
    }
}

/// Largest absolute epoch time (s, about 31 million years) that the civil
/// time conversions accept.
pub const MAX_EPOCH: f64 = 1e15;
/// Largest absolute year the file readers accept.
pub const MAX_YEAR: i64 = 1_000_000;

/// Days since 1970-01-01 of a proleptic Gregorian date.
pub fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = month as i64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + day as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Proleptic Gregorian date of a day number since 1970-01-01.
pub fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Civil date and time of an epoch time: (year, month, day, hour, minute,
/// second). Times beyond [`MAX_EPOCH`] (and NaN, read as 0) are clamped.
pub fn epoch_to_civil(t: f64) -> (i64, u32, u32, u32, u32, f64) {
    let t = if t.is_nan() {
        0.0
    } else {
        t.clamp(-MAX_EPOCH, MAX_EPOCH)
    };
    let days = (t / 86_400.0).floor();
    let mut sod = t - days * 86_400.0;
    let mut days = days as i64;
    if sod >= 86_400.0 {
        sod -= 86_400.0;
        days += 1;
    }
    let (y, mo, d) = civil_from_days(days);
    let hour = (sod / 3600.0).floor().min(23.0);
    let minute = ((sod - hour * 3600.0) / 60.0).floor().min(59.0);
    let sec = sod - hour * 3600.0 - minute * 60.0;
    (y, mo, d, hour as u32, minute as u32, sec)
}

/// Civil time of an epoch time with the seconds rounded to `decimals`
/// decimals, carrying into minutes, hours, days, months and years.
pub fn epoch_to_civil_rounded(t: f64, decimals: i32) -> (i64, u32, u32, u32, u32, f64) {
    let f = 10f64.powi(decimals);
    let (y, mo, d, h, mi, s) = epoch_to_civil(t);
    let s = (s * f).round() / f;
    if s >= 60.0 {
        epoch_to_civil(civil_to_epoch(y, mo, d, h, mi, 0.0) + 60.0)
    } else {
        (y, mo, d, h, mi, s)
    }
}

/// Epoch time (s since 1970) of a civil date and time. Out-of-range hours,
/// minutes and seconds carry over (as in a time of 60.0 seconds).
pub fn civil_to_epoch(year: i64, month: u32, day: u32, hour: u32, minute: u32, sec: f64) -> f64 {
    days_from_civil(year, month, day) as f64 * 86_400.0
        + hour as f64 * 3600.0
        + minute as f64 * 60.0
        + sec
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use proptest::prelude::*;

    #[test]
    fn known_scales() {
        let f = LocalFrame::new(37.88, -122.24);
        let (x, y) = f.to_xy(37.89, -122.24);
        assert_abs_diff_eq!(x, 0.0, epsilon = 1e-12);
        // One hundredth of a degree of latitude at 37.9 N is about 1.110 km.
        assert_abs_diff_eq!(y, 1.1100, epsilon = 2e-3);
        let (x, _) = f.to_xy(37.88, -122.23);
        assert_abs_diff_eq!(x, 0.8795, epsilon = 2e-3);
        // Longitudes are wrapped across the antimeridian.
        let g = LocalFrame::new(0.0, 179.99);
        let (x, _) = g.to_xy(0.0, -179.99);
        assert_abs_diff_eq!(x, 2.0 * 1.113_195, epsilon = 1e-4);
    }

    #[test]
    fn civil_round_trip() {
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(days_from_civil(2000, 3, 1), 11_017);
        assert_eq!(civil_from_days(-1), (1969, 12, 31));
        let t = civil_to_epoch(1985, 1, 24, 2, 19, 58.71);
        let (y, mo, d, h, mi, s) = epoch_to_civil(t);
        assert_eq!((y, mo, d, h, mi), (1985, 1, 24, 2, 19));
        assert_abs_diff_eq!(s, 58.71, epsilon = 1e-6);
        // 60 s carry over into the next minute.
        let t = civil_to_epoch(1999, 12, 31, 23, 59, 60.0);
        assert_eq!(epoch_to_civil(t).0, 2000);
        // Just below midnight stays on the same day.
        let t = civil_to_epoch(2001, 2, 28, 0, 0, 0.0) - 1e-3;
        let (_, mo, d, h, mi, s) = epoch_to_civil(t);
        assert_eq!((mo, d, h, mi), (2, 27, 23, 59));
        assert!(s < 60.0);
    }

    #[test]
    fn rounding_carries_into_the_next_day_and_year() {
        let t = civil_to_epoch(1999, 12, 31, 23, 59, 59.9996);
        assert_eq!(epoch_to_civil_rounded(t, 3), (2000, 1, 1, 0, 0, 0.0));
        let t = civil_to_epoch(2001, 2, 28, 23, 59, 59.996);
        assert_eq!(epoch_to_civil_rounded(t, 2), (2001, 3, 1, 0, 0, 0.0));
        let t = civil_to_epoch(2001, 2, 28, 12, 0, 1.234);
        let r = epoch_to_civil_rounded(t, 2);
        assert_eq!((r.3, r.4), (12, 0));
        assert_abs_diff_eq!(r.5, 1.23, epsilon = 1e-9);
        // Out-of-range times are clamped, not overflowed.
        assert!(epoch_to_civil(f64::INFINITY).0 > 1_000_000);
        assert_eq!(epoch_to_civil(f64::NAN).0, 1970);
    }

    #[test]
    fn longitude_mean_and_centroid() {
        assert_abs_diff_eq!(mean_longitude([179.0, -179.0]), -180.0, epsilon = 1e-9);
        assert_abs_diff_eq!(mean_longitude([10.0, 20.0]), 15.0, epsilon = 1e-9);
        assert_abs_diff_eq!(mean_longitude([]), 0.0);
        let f = LocalFrame::centroid([(10.0, 179.5), (20.0, -179.5)].into_iter());
        assert_abs_diff_eq!(f.lat0, 15.0);
        assert_abs_diff_eq!(f.lon0.abs(), 180.0, epsilon = 1e-9);
        assert_abs_diff_eq!(wrap_dlon(190.0), -170.0);
    }

    proptest! {
        #[test]
        fn projection_round_trip(lat0 in -80.0f64..80.0, lon0 in -180.0f64..180.0,
                                 dx in -200.0f64..200.0, dy in -200.0f64..200.0) {
            let f = LocalFrame::new(lat0, lon0);
            let (lat, lon) = f.to_latlon(dx, dy);
            let (x, y) = f.to_xy(lat, lon);
            prop_assert!((x - dx).abs() < 1e-6 && (y - dy).abs() < 1e-6);
        }

        #[test]
        fn days_round_trip(days in -1_000_000i64..1_000_000) {
            let (y, m, d) = civil_from_days(days);
            prop_assert_eq!(days_from_civil(y, m, d), days);
        }
    }
}
