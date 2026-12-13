//! Average mechanism, rotation angles and solution probability (HASH
//! MECH_ROT, MECH_AVG and MECH_PROB).

use aseis_core::geom::{Vec3, acos_clamped, cross, dot, unit, vectors_to_sdr};
use std::f64::consts::FRAC_PI_2;

/// Minimum rotation angle (degrees) between mechanism 1 (normal ``n1``,
/// slip ``s1``) and mechanism 2. Mechanism 2 is ambiguous up to swapping
/// normal and slip and flipping both, so the four equivalent forms are tried;
/// the form giving the smallest rotation is returned with the angle.
pub fn mech_rot(n1: &Vec3, s1: &Vec3, n2: &Vec3, s2: &Vec3) -> (f64, Vec3, Vec3) {
    let b1 = cross(n1, s1);
    let mut best = (f64::INFINITY, *n2, *s2);
    for iter in 0..4 {
        let (mut nt, mut st) = if iter < 2 { (*n2, *s2) } else { (*s2, *n2) };
        if iter % 2 == 1 {
            nt = nt.map(|v| -v);
            st = st.map(|v| -v);
        }
        let rot = rotation_angle(n1, s1, &b1, &nt, &st).abs();
        if rot < best.0 {
            best = (rot, nt, st);
        }
    }
    best
}

fn rotation_angle(n1: &Vec3, s1: &Vec3, b1: &Vec3, n2: &Vec3, s2: &Vec3) -> f64 {
    let b2 = cross(n2, s2);
    let phi = [
        acos_clamped(dot(n1, n2)),
        acos_clamped(dot(s1, s2)),
        acos_clamped(dot(b1, &b2)),
    ];
    let small = |x: f64| x < 1e-4;
    if small(phi[0]) && small(phi[1]) && small(phi[2]) {
        return 0.0;
    }
    if small(phi[0]) {
        return phi[1].to_degrees();
    }
    if small(phi[1]) {
        return phi[2].to_degrees();
    }
    if small(phi[2]) {
        return phi[0].to_degrees();
    }
    // The rotation axis is orthogonal to the three difference vectors.
    let diffs = [
        [n1[0] - n2[0], n1[1] - n2[1], n1[2] - n2[2]],
        [s1[0] - s2[0], s1[1] - s2[1], s1[2] - s2[2]],
        [b1[0] - b2[0], b1[1] - b2[1], b1[2] - b2[2]],
    ];
    let scale = diffs.map(|d| dot(&d, &d).sqrt());
    let n = [unit(&diffs[0]), unit(&diffs[1]), unit(&diffs[2])];
    let qdot = [dot(&n[1], &n[2]), dot(&n[0], &n[2]), dot(&n[0], &n[1])];
    // Use the two largest difference vectors, unless two are parallel.
    let mut iout = None;
    for (i, q) in qdot.iter().enumerate() {
        if *q > 0.9999 {
            iout = Some(i);
        }
    }
    let iout = iout.unwrap_or_else(|| {
        let mut imin = 0;
        for i in 1..3 {
            if scale[i] < scale[imin] {
                imin = i;
            }
        }
        imin
    });
    let others: Vec<usize> = (0..3).filter(|&j| j != iout).collect();
    let axis = cross(&n[others[0]], &n[others[1]]);
    if dot(&axis, &axis) == 0.0 {
        return phi[0].to_degrees();
    }
    let axis = unit(&axis);
    let theta = [
        acos_clamped(dot(n1, &axis)),
        acos_clamped(dot(s1, &axis)),
        acos_clamped(dot(b1, &axis)),
    ];
    let mut iuse = 0;
    for i in 1..3 {
        if (theta[i] - FRAC_PI_2).abs() < (theta[iuse] - FRAC_PI_2).abs() {
            iuse = i;
        }
    }
    let (st, ct) = theta[iuse].sin_cos();
    let c = ((phi[iuse].cos() - ct * ct) / (st * st)).clamp(-1.0, 1.0);
    c.acos().to_degrees()
}

/// Average of a set of mechanisms (normals and slips). Each mechanism is
/// first put in the form closest to the first one; the averaged vectors are
/// then made orthogonal, adjusting the more scattered one more.
pub fn mech_avg(normals: &[Vec3], slips: &[Vec3]) -> (Vec3, Vec3) {
    assert!(!normals.is_empty() && normals.len() == slips.len());
    let nf = normals.len();
    if nf == 1 {
        return (normals[0], slips[0]);
    }
    let (r1, r2) = (normals[0], slips[0]);
    let mut a1 = r1;
    let mut a2 = r2;
    for i in 1..nf {
        let (_, t1, t2) = mech_rot(&r1, &r2, &normals[i], &slips[i]);
        for j in 0..3 {
            a1[j] += t1[j];
            a2[j] += t2[j];
        }
    }
    a1 = unit(&a1);
    a2 = unit(&a2);
    let (mut av1, mut av2) = (0.0, 0.0);
    for i in 0..nf {
        let (_, t1, t2) = mech_rot(&a1, &a2, &normals[i], &slips[i]);
        let x1 = acos_clamped(dot(&t1, &a1));
        let x2 = acos_clamped(dot(&t2, &a2));
        av1 += x1 * x1;
        av2 += x2 * x2;
    }
    let av1 = (av1 / nf as f64).sqrt();
    let av2 = (av2 / nf as f64).sqrt();
    if av1 + av2 < 1e-4 {
        return (a1, a2);
    }
    let fract1 = av1 / (av1 + av2);
    for _ in 0..100 {
        let misf = 90.0 - acos_clamped(dot(&a1, &a2)).to_degrees();
        if misf.abs() <= 0.01 {
            break;
        }
        let s1 = (misf * fract1).to_radians().sin();
        let s2 = (misf * (1.0 - fract1)).to_radians().sin();
        let old1 = a1;
        for j in 0..3 {
            a1[j] -= a2[j] * s1;
            a2[j] -= old1[j] * s2;
        }
        a1 = unit(&a1);
        a2 = unit(&a2);
    }
    (a1, a2)
}

/// One preferred solution of [`mech_prob`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solution {
    pub strike: f64,
    pub dip: f64,
    pub rake: f64,
    /// Fraction of the acceptable mechanisms within the cutoff angle.
    pub probability: f64,
    /// RMS angular difference (degrees) of the fault planes from the average.
    pub rms_fault: f64,
    /// RMS angular difference (degrees) of the auxiliary planes.
    pub rms_aux: f64,
}

/// Preferred mechanism(s) of a set of acceptable mechanisms.
///
/// The average is found by repeatedly removing the mechanism farthest from
/// the average until all are within ``cutoff`` degrees. The removed outliers
/// are searched the same way for up to four further solutions, kept while
/// their probability is at least ``min_probability``.
pub fn mech_prob(
    normals: &[Vec3],
    slips: &[Vec3],
    cutoff: f64,
    min_probability: f64,
) -> Vec<Solution> {
    assert_eq!(normals.len(), slips.len());
    let nfault = normals.len();
    if nfault == 0 {
        return Vec::new();
    }
    if nfault == 1 {
        let (strike, dip, rake) = vectors_to_sdr(&normals[0], &slips[0]);
        return vec![Solution {
            strike,
            dip,
            rake,
            probability: 1.0,
            rms_fault: 0.0,
            rms_aux: 0.0,
        }];
    }
    let mut wn = normals.to_vec();
    let mut ws = slips.to_vec();
    let mut nf = nfault;
    let mut nc = nfault;
    let mut out = Vec::new();
    for imult in 0..5 {
        if nc < 1 {
            break;
        }
        let mut avg = mech_avg(&wn[..nc], &ws[..nc]);
        for icount in 0..nf {
            if icount > 0 {
                avg = mech_avg(&wn[..nc], &ws[..nc]);
            }
            let mut maxrot = 0.0;
            let mut imax = 0;
            for i in 0..nc {
                let rot = mech_rot(&avg.0, &avg.1, &wn[i], &ws[i]).0.abs();
                if rot > maxrot {
                    maxrot = rot;
                    imax = i;
                }
            }
            if maxrot <= cutoff {
                break;
            }
            nc -= 1;
            wn[imax..=nc].rotate_left(1);
            ws[imax..=nc].rotate_left(1);
        }
        let probability = nc as f64 / nfault as f64;
        if imult > 0 && probability < min_probability {
            break;
        }
        wn.copy_within(nc..nf, 0);
        ws.copy_within(nc..nf, 0);
        nc = nf - nc;
        nf = nc;
        let (mut r1, mut r2) = (0.0, 0.0);
        for i in 0..nfault {
            let (_, t1, t2) = mech_rot(&avg.0, &avg.1, &normals[i], &slips[i]);
            let x1 = acos_clamped(dot(&t1, &avg.0));
            let x2 = acos_clamped(dot(&t2, &avg.1));
            r1 += x1 * x1;
            r2 += x2 * x2;
        }
        let (strike, dip, rake) = vectors_to_sdr(&avg.0, &avg.1);
        out.push(Solution {
            strike,
            dip,
            rake,
            probability,
            rms_fault: (r1 / nfault as f64).sqrt().to_degrees(),
            rms_aux: (r2 / nfault as f64).sqrt().to_degrees(),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use aseis_core::geom::sdr_to_vectors;
    use proptest::prelude::*;

    fn mech(s: f64, d: f64, r: f64) -> (Vec3, Vec3) {
        sdr_to_vectors(s, d, r)
    }

    #[test]
    fn rotation_is_zero_for_equivalent_forms() {
        let (n, s) = mech(30.0, 60.0, 90.0);
        assert!(mech_rot(&n, &s, &n, &s).0 < 1e-6);
        // auxiliary plane description of the same double couple
        assert!(mech_rot(&n, &s, &s, &n).0 < 1e-6);
        let neg = |v: Vec3| v.map(|x| -x);
        assert!(mech_rot(&n, &s, &neg(n), &neg(s)).0 < 1e-6);
    }

    #[test]
    fn rotation_about_null_axis() {
        // Same null axis; rotating the normal by 20 degrees about it.
        let (n1, s1) = mech(0.0, 90.0, 0.0);
        let (n2, s2) = mech(20.0, 90.0, 0.0);
        let rot = mech_rot(&n1, &s1, &n2, &s2).0;
        assert!((rot - 20.0).abs() < 1e-6, "{rot}");
    }

    #[test]
    fn prob_of_tight_cluster() {
        let (ns, ss): (Vec<_>, Vec<_>) =
            [(30.0, 60.0, 90.0), (32.0, 58.0, 92.0), (28.0, 61.0, 88.0)]
                .iter()
                .map(|&(a, b, c)| mech(a, b, c))
                .unzip();
        let sol = mech_prob(&ns, &ss, 45.0, 0.1);
        assert_eq!(sol.len(), 1);
        assert_eq!(sol[0].probability, 1.0);
        let rot = {
            let (n, s) = mech(sol[0].strike, sol[0].dip, sol[0].rake);
            mech_rot(&ns[0], &ss[0], &n, &s).0
        };
        assert!(rot < 5.0);
    }

    #[test]
    fn prob_finds_two_families() {
        let mut ns = Vec::new();
        let mut ss = Vec::new();
        for k in 0..6 {
            let (n, s) = mech(30.0 + k as f64, 60.0, 90.0);
            ns.push(n);
            ss.push(s);
        }
        for k in 0..4 {
            let (n, s) = mech(120.0 + k as f64, 80.0, 0.0);
            ns.push(n);
            ss.push(s);
        }
        let sol = mech_prob(&ns, &ss, 30.0, 0.1);
        assert_eq!(sol.len(), 2);
        assert!((sol[0].probability - 0.6).abs() < 1e-12);
        assert!((sol[1].probability - 0.4).abs() < 1e-12);
    }

    proptest! {
        #[test]
        fn rotation_symmetric_and_bounded(
            a in (0.0f64..360.0, 1.0f64..89.0, -179.0f64..179.0),
            b in (0.0f64..360.0, 1.0f64..89.0, -179.0f64..179.0),
        ) {
            let (n1, s1) = mech(a.0, a.1, a.2);
            let (n2, s2) = mech(b.0, b.1, b.2);
            let r12 = mech_rot(&n1, &s1, &n2, &s2).0;
            let r21 = mech_rot(&n2, &s2, &n1, &s1).0;
            prop_assert!((0.0..=180.0).contains(&r12));
            prop_assert!(r12 <= 120.0 + 1e-6, "max double-couple rotation is 120: {}", r12);
            prop_assert!((r12 - r21).abs() < 1e-3, "{} {}", r12, r21);
        }

        #[test]
        fn avg_is_orthonormal(seed in proptest::collection::vec((0.0f64..360.0, 1.0f64..89.0, -179.0f64..179.0), 1..12)) {
            let (ns, ss): (Vec<_>, Vec<_>) = seed.iter().map(|&(a, b, c)| mech(a, b, c)).unzip();
            let (a1, a2) = mech_avg(&ns, &ss);
            prop_assert!((dot(&a1, &a1) - 1.0).abs() < 1e-9);
            prop_assert!((dot(&a2, &a2) - 1.0).abs() < 1e-9);
            let sol = mech_prob(&ns, &ss, 45.0, 0.1);
            prop_assert!(!sol.is_empty() && sol.len() <= 5);
            let total: f64 = sol.iter().map(|s| s.probability).sum();
            prop_assert!(total <= 1.0 + 1e-12);
        }
    }
}
