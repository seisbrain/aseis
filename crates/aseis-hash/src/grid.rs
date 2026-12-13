//! Grid of trial double-couple orientations (HASH FOCALMC set-up).

use crate::error::HashError;
use aseis_core::geom::{Vec3, cross, vectors_to_sdr};

/// Smallest accepted grid spacing (degrees). One degree already gives about
/// 3.7 million orientations; finer grids would need gigabytes of memory.
pub const MIN_GRID_SPACING: f64 = 1.0;

/// Trial orientations, each a right-handed frame: ``b3`` is the fault normal,
/// ``b1`` the slip vector and ``b2 = b3 x b1`` the null axis.
///
/// The fault normal samples the lower half of the focal sphere at roughly
/// ``spacing`` degrees and the slip vector is rotated about it in
/// ``spacing`` steps over 180 degrees, exactly as in HASH.
#[derive(Clone, Debug)]
pub struct RotationGrid {
    spacing: f64,
    b1: Vec<Vec3>,
    b2: Vec<Vec3>,
    b3: Vec<Vec3>,
}

impl RotationGrid {
    /// Build the grid for a spacing in degrees, at least
    /// [`MIN_GRID_SPACING`].
    pub fn new(spacing: f64) -> Result<Self, HashError> {
        if !(spacing.is_finite() && spacing >= MIN_GRID_SPACING) {
            return Err(HashError::param(
                "grid_spacing",
                format!(
                    "must be a finite angle of at least {MIN_GRID_SPACING} degrees, got {spacing}"
                ),
            ));
        }
        let mut grid = Self {
            spacing,
            b1: Vec::new(),
            b2: Vec::new(),
            b3: Vec::new(),
        };
        let nthe = (90.1 / spacing) as usize;
        let nzeta = (179.9 / spacing) as usize;
        for ithe in 0..=nthe {
            let the = (ithe as f64 * spacing).to_radians();
            let (sinthe, costhe) = the.sin_cos();
            let numphi = (360.0 / spacing * sinthe).round();
            let dphi = if numphi != 0.0 {
                360.0 / numphi
            } else {
                10000.0
            };
            let nphi = (359.9 / dphi) as usize;
            for iphi in 0..=nphi {
                let (sinphi, cosphi) = (iphi as f64 * dphi).to_radians().sin_cos();
                let bb3 = [sinthe * cosphi, sinthe * sinphi, costhe];
                let bb1 = [costhe * cosphi, costhe * sinphi, -sinthe];
                let bb2 = cross(&bb3, &bb1);
                for izeta in 0..=nzeta {
                    let (sinz, cosz) = (izeta as f64 * spacing).to_radians().sin_cos();
                    grid.b3.push(bb3);
                    grid.b1.push([
                        bb1[0] * cosz + bb2[0] * sinz,
                        bb1[1] * cosz + bb2[1] * sinz,
                        bb1[2] * cosz + bb2[2] * sinz,
                    ]);
                    grid.b2.push([
                        bb2[0] * cosz - bb1[0] * sinz,
                        bb2[1] * cosz - bb1[1] * sinz,
                        bb2[2] * cosz - bb1[2] * sinz,
                    ]);
                }
            }
        }
        Ok(grid)
    }

    /// Grid spacing in degrees.
    pub fn spacing(&self) -> f64 {
        self.spacing
    }

    /// Number of trial orientations.
    pub fn len(&self) -> usize {
        self.b3.len()
    }

    /// True if the grid is empty (never, for a valid spacing).
    pub fn is_empty(&self) -> bool {
        self.b3.is_empty()
    }

    /// Slip vectors (``b1``) of all orientations.
    pub fn slips(&self) -> &[Vec3] {
        &self.b1
    }

    /// Null axes (``b2``) of all orientations.
    pub fn null_axes(&self) -> &[Vec3] {
        &self.b2
    }

    /// Fault normals (``b3``) of all orientations.
    pub fn normals(&self) -> &[Vec3] {
        &self.b3
    }

    /// Strike, dip and rake (degrees) of orientation ``index`` (HASH FPCOOR).
    pub fn sdr(&self, index: usize) -> (f64, f64, f64) {
        vectors_to_sdr(&self.b3[index], &self.b1[index])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aseis_core::geom::{dot, norm};

    #[test]
    fn sizes_match_hash_rot_inc() {
        // ncoor values documented in HASH rot.inc for these spacings.
        assert_eq!(RotationGrid::new(10.0).unwrap().len(), 4032);
        assert_eq!(RotationGrid::new(7.0).unwrap().len(), 10426);
        assert_eq!(RotationGrid::new(5.0).unwrap().len(), 31032);
        assert_eq!(RotationGrid::new(3.0).unwrap().len(), 141180);
        assert!(RotationGrid::new(2.0).unwrap().len() <= 472410);
    }

    #[test]
    fn rejects_bad_spacing() {
        for s in [0.0, -5.0, 0.5, f64::NAN, f64::INFINITY] {
            assert!(RotationGrid::new(s).is_err(), "{s}");
        }
    }

    #[test]
    fn frames_are_orthonormal() {
        let g = RotationGrid::new(7.0).unwrap();
        assert!(!g.is_empty());
        assert_eq!(g.spacing(), 7.0);
        for i in 0..g.len() {
            for v in [&g.b1[i], &g.b2[i], &g.b3[i]] {
                assert!((norm(v) - 1.0).abs() < 1e-12);
            }
            assert!(dot(&g.b1[i], &g.b3[i]).abs() < 1e-12);
            assert!(dot(&g.b2[i], &g.b3[i]).abs() < 1e-12);
            let b2 = cross(&g.b3[i], &g.b1[i]);
            assert!((dot(&b2, &g.null_axes()[i]) - 1.0).abs() < 1e-12);
            assert!(g.b3[i][2] >= -1e-12, "normals on the lower hemisphere");
        }
        let (s, d, r) = g.sdr(0);
        assert!(s.is_finite() && d.abs() < 1e-9 && r.is_finite());
        assert_eq!(g.slips().len(), g.normals().len());
    }
}
