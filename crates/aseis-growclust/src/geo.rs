//! Flat-Earth geometry shared by all routines.

/// Kilometres per degree of latitude (the original's `degkm`).
pub const DEGKM: f64 = 111.194_926_6;

/// Flat-Earth epicentral distance (km) of a latitude and longitude
/// difference (degrees), with longitude scaled by `coslat`. The expression
/// is the original's, `sqrt(dx*dx + dy*dy)*degkm`, kept bit for bit.
#[inline]
pub(crate) fn flat_km(dlat: f64, dlon: f64, coslat: f64) -> f64 {
    let dx = dlon * coslat;
    (dx * dx + dlat * dlat).sqrt() * DEGKM
}
