//! Golden values of the unit tests.
//!
//! A digest pins every bit of a result, so a change meant to keep the
//! results (an optimization, a refactoring) is checked to keep them. Bits
//! that pass through the platform's math library (`exp`, `ln`, `atan2`,
//! `hypot`, `sin`, `cos`) may differ in the last place elsewhere (another
//! libm, or another rounding of the same function) without any regression,
//! so digests are checked only on the platform that recorded them,
//! [`GOLDEN_PLATFORM`] (glibc on x86-64 Linux). On every platform,
//! summaries of the same results are pinned to a relative tolerance, so a
//! real change still fails everywhere.
//!
//! A change meant to alter results updates both: with
//! `ASEIS_GOLDEN_PRINT=1` (on: set, not empty or "0") the tests print the
//! values to paste instead of checking them.

/// The platform whose math library recorded the digests.
pub(crate) const GOLDEN_PLATFORM: bool = cfg!(all(target_os = "linux", target_arch = "x86_64"));

/// FNV-1a digest of `bytes`.
pub(crate) fn fnv1a(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// True when the golden values are printed instead of checked.
pub(crate) fn printing() -> bool {
    !matches!(
        std::env::var("ASEIS_GOLDEN_PRINT").ok().as_deref(),
        None | Some("") | Some("0")
    )
}

/// `digest` of `case` against `want`, on [`GOLDEN_PLATFORM`].
#[track_caller]
pub(crate) fn check_digest(case: &str, digest: u64, want: u64) {
    if printing() {
        eprintln!("{case}: digest {digest:#x}");
    } else if GOLDEN_PLATFORM {
        assert_eq!(digest, want, "{case}: digest {digest:#x}, golden {want:#x}");
    }
}

/// `values` of `case` against `want`, each within `tol` relative to
/// max(|want|, 1), on every platform.
#[track_caller]
pub(crate) fn check_pinned(case: &str, values: &[f64], want: &[f64], tol: f64) {
    if printing() {
        eprintln!("{case}: pinned {values:?}");
        return;
    }
    assert_eq!(values.len(), want.len(), "{case}");
    for (k, (&v, &w)) in values.iter().zip(want).enumerate() {
        assert!(
            (v - w).abs() <= tol * w.abs().max(1.0),
            "{case}: value {k} is {v:e}, pinned {w:e}"
        );
    }
}
