//! Golden values of the unit tests.
//!
//! A digest pins every bit of a result, so a change meant to keep the
//! results (an optimization, a refactoring) is checked to keep them. Bits
//! that pass through the math library (`exp`, `ln`, `atan2`, `hypot`,
//! `sin`, `cos`) may differ in the last place without any regression: on
//! another platform, and on the same machine with another of glibc's
//! implementations (e.g. without FMA, `GLIBC_TUNABLES=
//! glibc.cpu.hwcaps=-FMA`). So digests are asserted only when
//! `ASEIS_GOLDEN_EXACT` is on, on the platform that recorded them
//! ([`GOLDEN_PLATFORM`], glibc on x86-64 Linux); otherwise a digest that
//! differs is printed as a note. Summaries of the same results are pinned
//! to a relative tolerance always, so a real change fails everywhere.
//!
//! A change meant to alter results updates both: with
//! `ASEIS_GOLDEN_PRINT` on the tests print the values to paste instead of
//! checking them. An environment flag is on when it is set and neither
//! empty nor "0".

/// The platform whose math library recorded the digests.
pub(crate) const GOLDEN_PLATFORM: bool = cfg!(all(target_os = "linux", target_arch = "x86_64"));

/// True when the environment variable `name` is set and neither empty nor
/// "0".
fn flag(name: &str) -> bool {
    !matches!(
        std::env::var(name).ok().as_deref(),
        None | Some("") | Some("0")
    )
}

/// FNV-1a digest of `bytes`.
pub(crate) fn fnv1a(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// True when the golden values are printed instead of checked.
pub(crate) fn printing() -> bool {
    flag("ASEIS_GOLDEN_PRINT")
}

/// True when digests are asserted (`ASEIS_GOLDEN_EXACT` on, on
/// [`GOLDEN_PLATFORM`]).
fn exact() -> bool {
    GOLDEN_PLATFORM && flag("ASEIS_GOLDEN_EXACT")
}

/// `digest` of `case` against `want`: asserted when [`exact`], else a
/// difference is printed as a note.
#[track_caller]
pub(crate) fn check_digest(case: &str, digest: u64, want: u64) {
    if printing() {
        eprintln!("{case}: digest {digest:#x}");
    } else if exact() {
        assert_eq!(digest, want, "{case}: digest {digest:#x}, golden {want:#x}");
    } else if digest != want {
        eprintln!(
            "note: {case}: digest {digest:#x}, golden {want:#x} (not asserted: \
             ASEIS_GOLDEN_EXACT is off or this is not the golden platform)"
        );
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
