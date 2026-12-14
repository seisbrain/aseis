//! Flat-earth distances and angle wrapping shared by the program rewrites.
//!
//! The expressions are the ones the ports use, operation for operation, so
//! that switching to these functions leaves results bit-identical. Each
//! original keeps its own kilometres-per-degree constant; the constants are
//! named after the program that defines them.

/// Kilometres per degree on a sphere of radius 6371 km, as GrowClust
/// writes it (`degkm`, ten significant digits).
pub const DEGKM: f64 = 111.194_926_6;

/// Kilometres per degree of Hypoinverse (`111.19`).
pub const KM_PER_DEG_HYPOINVERSE: f64 = 111.19;

/// Kilometres per degree of HypoDD's ph2dt event separations (`111.195`,
/// from black-box probes of the binary).
pub const KM_PER_DEG_HYPODD: f64 = 111.195;

/// NonLinLoc's mean Earth radius (km), GMT's "Sphere" (`AVG_ERAD`).
pub const AVG_ERAD_NONLINLOC: f64 = 6371.0087714;

/// Kilometres per degree of NonLinLoc (`DEG2KM`, `c111`).
pub const KM_PER_DEG_NONLINLOC: f64 = std::f64::consts::PI * AVG_ERAD_NONLINLOC / 180.0;

/// Flat-earth epicentral distance (km) of a latitude and a longitude
/// difference (degrees), the longitude scaled by `coslat`:
/// `sqrt((dlon * coslat)^2 + dlat^2) * km_per_deg`. With [`DEGKM`] this is
/// GrowClust's `flat_km`.
#[inline]
pub fn flat_km(dlat: f64, dlon: f64, coslat: f64, km_per_deg: f64) -> f64 {
    let dx = dlon * coslat;
    (dx * dx + dlat * dlat).sqrt() * km_per_deg
}

/// Flat-earth east and north offsets (km) of a latitude and a longitude
/// difference (degrees): `(dlon * km_per_deg * coslat, dlat *
/// km_per_deg)`, the order of operations of GrowClust (`run.rs`,
/// `cluster.rs`) and HypoDD's ph2dt separations (whose callers wrap `dlon`
/// with [`wrap_dlon`] first).
#[inline]
pub fn flat_xy_km(dlat: f64, dlon: f64, coslat: f64, km_per_deg: f64) -> (f64, f64) {
    (dlon * km_per_deg * coslat, dlat * km_per_deg)
}

/// A longitude difference in [-180, 180] degrees, for any finite input:
/// `(d + 180) mod 360 - 180` (HypoDD, GrowClust's projections, Hypoinverse's
/// UTM conversion). 180 maps to -180; 180 comes out only for `d` a rounding
/// error below -180 (mod 360), where `rem_euclid` returns 360, as the
/// originals' `mod` does.
#[inline]
pub fn wrap_dlon(d: f64) -> f64 {
    (d + 180.0).rem_euclid(360.0) - 180.0
}

/// A longitude in (-180, 180] degrees (Hypoinverse `normalize_longitude`):
/// the remainder of `lon / 360`, moved by one turn when outside. 180 stays
/// 180 and -180 maps to 180.
#[inline]
pub fn normalize_longitude(lon: f64) -> f64 {
    let l = lon % 360.0;
    if l > 180.0 {
        l - 360.0
    } else if l <= -180.0 {
        l + 360.0
    } else {
        l
    }
}

/// An angle within one turn of [-180, 180] moved into it by at most one
/// turn (NonLinLoc's `wrap180` in its projections): above 180 subtract
/// 360, then below -180 add 360. Both 180 and -180 are kept as they are.
#[inline]
pub fn wrap180_single_turn(d: f64) -> f64 {
    let mut d = d;
    if d > 180.0 {
        d -= 360.0;
    }
    if d < -180.0 {
        d += 360.0;
    }
    d
}

/// An angle within one turn of [0, 360) moved into it (NonLinLoc's
/// `wrap360`): add 360 below 0, subtract 360 at or above 360. Inputs in
/// [-360, 720) give [0, 360], 360 only for a negative input that rounds to
/// 360 when 360 is added (e.g. -1e-20).
#[inline]
pub fn wrap360(a: f64) -> f64 {
    if a < 0.0 {
        a + 360.0
    } else if a >= 360.0 {
        a - 360.0
    } else {
        a
    }
}

/// An axis direction in [0, 180] (NonLinLoc's `fold180`): [`wrap360`],
/// then subtract 180 at or above 180; 180 only where [`wrap360`] gives
/// 360.
#[inline]
pub fn fold180(a: f64) -> f64 {
    let a = wrap360(a);
    if a >= 180.0 { a - 180.0 } else { a }
}

/// Mean of longitudes (degrees) that is safe across the antimeridian: the
/// mean of the wrapped differences from the first longitude, added to it
/// and wrapped into [-180, 180] (180 only at the rounding edge of
/// [`wrap_dlon`]). 0 for no longitudes (HypoDD).
pub fn mean_longitude(lon: impl IntoIterator<Item = f64>) -> f64 {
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

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// The ports' original expressions.
    mod original {
        pub fn growclust_flat_km(dlat: f64, dlon: f64, coslat: f64) -> f64 {
            let dx = dlon * coslat;
            (dx * dx + dlat * dlat).sqrt() * 111.194_926_6
        }
        pub fn hypodd_separation(a: &[f64; 3], b: &[f64; 3]) -> f64 {
            let dx =
                super::wrap_dlon(a[1] - b[1]) * 111.195 * (0.5 * (a[0] + b[0])).to_radians().cos();
            let dy = (a[0] - b[0]) * 111.195;
            (dx * dx + dy * dy + (a[2] - b[2]).powi(2)).sqrt()
        }
    }

    #[test]
    fn constants() {
        assert!((DEGKM - std::f64::consts::PI * 6371.0 / 180.0).abs() < 1e-7);
        assert!((KM_PER_DEG_NONLINLOC - 111.19508).abs() < 1e-5);
        assert_eq!(KM_PER_DEG_HYPOINVERSE, 111.19);
        assert_eq!(KM_PER_DEG_HYPODD, 111.195);
    }

    #[test]
    fn boundaries() {
        assert_eq!(wrap_dlon(180.0), -180.0);
        assert_eq!(wrap_dlon(-180.0), -180.0);
        assert_eq!(wrap_dlon(190.0), -170.0);
        assert_eq!(wrap_dlon(-540.0), -180.0);
        assert_eq!(normalize_longitude(180.0), 180.0);
        assert_eq!(normalize_longitude(-180.0), 180.0);
        assert_eq!(normalize_longitude(540.0), 180.0);
        assert_eq!(normalize_longitude(-190.0), 170.0);
        assert_eq!(normalize_longitude(181.0), -179.0);
        assert_eq!(wrap180_single_turn(180.0), 180.0);
        assert_eq!(wrap180_single_turn(-180.0), -180.0);
        assert_eq!(wrap180_single_turn(181.0), -179.0);
        assert_eq!(wrap180_single_turn(-181.0), 179.0);
        assert_eq!(wrap360(-1.0), 359.0);
        assert_eq!(wrap360(360.0), 0.0);
        assert_eq!(wrap360(359.5), 359.5);
        assert_eq!(fold180(180.0), 0.0);
        assert_eq!(fold180(-90.0), 90.0);
        assert_eq!(fold180(179.0), 179.0);
        assert_eq!(mean_longitude([]), 0.0);
        assert!((mean_longitude([179.0, -179.0]) + 180.0).abs() < 1e-9);
        assert!((mean_longitude([10.0, 20.0]) - 15.0).abs() < 1e-9);
    }

    proptest! {
        #[test]
        fn flat_km_matches_growclust(dlat in -2.0f64..2.0, dlon in -2.0f64..2.0, lat in -80.0f64..80.0) {
            let c = lat.to_radians().cos();
            prop_assert_eq!(flat_km(dlat, dlon, c, DEGKM), original::growclust_flat_km(dlat, dlon, c));
            let (x, y) = flat_xy_km(dlat, dlon, c, DEGKM);
            prop_assert!(((x * x + y * y).sqrt() - flat_km(dlat, dlon, c, DEGKM)).abs() < 1e-9);
        }

        #[test]
        fn flat_xy_matches_hypodd(a0 in -80.0f64..80.0, a1 in -180.0f64..180.0, a2 in 0.0f64..30.0,
                                  b0 in -80.0f64..80.0, b1 in -180.0f64..180.0, b2 in 0.0f64..30.0) {
            let c = (0.5 * (a0 + b0)).to_radians().cos();
            let (dx, dy) = flat_xy_km(a0 - b0, wrap_dlon(a1 - b1), c, KM_PER_DEG_HYPODD);
            let ours = (dx * dx + dy * dy + (a2 - b2).powi(2)).sqrt();
            prop_assert_eq!(ours, original::hypodd_separation(&[a0, a1, a2], &[b0, b1, b2]));
        }

        #[test]
        fn wrapping_ranges(d in -1e4f64..1e4) {
            let w = wrap_dlon(d);
            prop_assert!((-180.0..180.0).contains(&w));
            prop_assert!(((d - w) / 360.0 - ((d - w) / 360.0).round()).abs() < 1e-9);
            let n = normalize_longitude(d);
            prop_assert!(n > -180.0 && n <= 180.0);
            prop_assert!(((d - n) / 360.0 - ((d - n) / 360.0).round()).abs() < 1e-9);
        }

        #[test]
        fn single_turn_ranges(a in -360.0f64..720.0, d in -540.0f64..540.0) {
            prop_assert!((0.0..360.0).contains(&wrap360(a)));
            prop_assert!((0.0..180.0).contains(&fold180(a)));
            let w = wrap180_single_turn(d);
            prop_assert!((-180.0..=180.0).contains(&w));
        }
    }
}
