//! Grid of trial double-couple orientations (HASH FOCALMC set-up).

use aseis_core::geom::{Vec3, cross};

/// Trial orientations, each a right-handed frame: ``b3`` is the fault normal,
/// ``b1`` the slip vector and ``b2 = b3 x b1`` the null axis.
///
/// The fault normal samples the lower half of the focal sphere at roughly
/// ``spacing`` degrees and the slip vector is rotated about it in
/// ``spacing`` steps over 180 degrees, exactly as in HASH.
#[derive(Clone, Debug)]
pub struct RotationGrid {
    pub spacing: f64,
    pub b1: Vec<Vec3>,
    pub b2: Vec<Vec3>,
    pub b3: Vec<Vec3>,
}

impl RotationGrid {
    /// Build the grid for a spacing in degrees (must be positive).
    pub fn new(spacing: f64) -> Self {
        assert!(
            spacing > 0.0 && spacing.is_finite(),
            "grid spacing must be positive"
        );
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
        grid
    }

    /// Number of trial orientations.
    pub fn len(&self) -> usize {
        self.b3.len()
    }

    /// True if the grid is empty (never, for a valid spacing).
    pub fn is_empty(&self) -> bool {
        self.b3.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aseis_core::geom::{dot, norm};

    #[test]
    fn sizes_match_hash_rot_inc() {
        // ncoor values documented in HASH rot.inc for these spacings.
        assert_eq!(RotationGrid::new(10.0).len(), 4032);
        assert_eq!(RotationGrid::new(5.0).len(), 31032);
        assert!(RotationGrid::new(2.0).len() <= 472410);
    }

    #[test]
    fn frames_are_orthonormal() {
        let g = RotationGrid::new(7.0);
        for i in 0..g.len() {
            for v in [&g.b1[i], &g.b2[i], &g.b3[i]] {
                assert!((norm(v) - 1.0).abs() < 1e-12);
            }
            assert!(dot(&g.b1[i], &g.b3[i]).abs() < 1e-12);
            assert!(dot(&g.b2[i], &g.b3[i]).abs() < 1e-12);
            assert!(g.b3[i][2] >= -1e-12, "normals on the lower hemisphere");
        }
    }
}
