//! Golden results of the unit tests.
//!
//! Each case is checked three ways (PORTING.md, "Golden values"):
//!
//! - one thread gives the same as several, bit for bit (by each test,
//!   always);
//! - tolerance pins from a fixture in `tests/data/golden/<case>.txt`
//!   (always): every integer column value by value, exactly; every float
//!   column of at most [`SAMPLE`] values value by value within the case's
//!   tolerance, NaN matching NaN; a longer float column at [`SAMPLE`] fixed
//!   pseudo-random rows value by value, by [`N_SUMS`] sums with fixed
//!   pseudo-random weights over all its rows, and by where it is NaN (a
//!   digest); every column's length exactly;
//! - an exact digest of every value's bits, asserted only when
//!   `ASEIS_GOLDEN_EXACT` is on, on the platform that recorded it
//!   ([`GOLDEN_PLATFORM`], glibc on x86-64 Linux); otherwise a digest that
//!   differs is printed as a note. Bits that pass through the math library
//!   (`exp`, `ln`, `atan2`, `hypot`, `sin`, `cos`) may differ in the last
//!   place without any regression: on another platform, and on the same
//!   machine with another of glibc's implementations (e.g. without FMA,
//!   `GLIBC_TUNABLES=glibc.cpu.hwcaps=-FMA`).
//!
//! A change meant to keep the results bit for bit (an optimization, a
//! refactoring) is proven to keep them only by a run with
//! `ASEIS_GOLDEN_EXACT=1` on x86-64 Linux. A change meant to alter results
//! rewrites the fixtures with `ASEIS_GOLDEN_PRINT` on (the tests then
//! write instead of checking), stating why the results moved. An
//! environment flag is on when it is set and neither empty nor "0".

use std::fmt::Write as _;
use std::path::PathBuf;

use aseis_core::rng::Rng;

/// The platform whose math library recorded the digests.
pub(crate) const GOLDEN_PLATFORM: bool = cfg!(all(target_os = "linux", target_arch = "x86_64"));

/// Values of a float column pinned one by one: all of a column this long
/// or shorter, else this many fixed pseudo-random rows.
pub(crate) const SAMPLE: usize = 256;

/// Weighted sums pinned per float column longer than [`SAMPLE`].
pub(crate) const N_SUMS: usize = 4;

/// Seed of the sampled rows and of the weights.
const SEED: u64 = 0x6e11_0c00;

/// True when the environment variable `name` is set and neither empty nor
/// "0".
fn flag(name: &str) -> bool {
    !matches!(
        std::env::var(name).ok().as_deref(),
        None | Some("") | Some("0")
    )
}

/// True when the golden values are written instead of checked.
fn printing() -> bool {
    flag("ASEIS_GOLDEN_PRINT")
}

/// True when digests are asserted (`ASEIS_GOLDEN_EXACT` on, on
/// [`GOLDEN_PLATFORM`]).
fn exact() -> bool {
    GOLDEN_PLATFORM && flag("ASEIS_GOLDEN_EXACT")
}

/// FNV-1a, a fixed hash with no dependency.
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0 ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

/// The [`SAMPLE`] rows of a column of `n` values pinned one by one
/// (all rows if there are no more), distinct and in increasing order.
fn sample_rows(n: usize) -> Vec<usize> {
    if n <= SAMPLE {
        return (0..n).collect();
    }
    let mut rng = Rng::for_stream(SEED, 0);
    let mut taken = vec![false; n];
    let mut rows = Vec::with_capacity(SAMPLE);
    while rows.len() < SAMPLE {
        let k = rng.below(n);
        if !taken[k] {
            taken[k] = true;
            rows.push(k);
        }
    }
    rows.sort_unstable();
    rows
}

/// [`N_SUMS`] sums of float column number `c`, each with its own fixed
/// weights, uniform in [1, 2), NaN values left out. Weights of at least 1
/// make a sum change by at least as much as any one value; random weights
/// make values moved between rows (a reorder, a transpose, swaps) change
/// it, whatever the moves, unlike weights that follow a pattern.
fn weighted_sums(column: &[f64], c: usize) -> [f64; N_SUMS] {
    std::array::from_fn(|s| {
        let mut rng = Rng::for_stream(SEED, 1 + (N_SUMS * c + s) as u64);
        column
            .iter()
            .map(|x| (1.0 + rng.uniform(), x))
            .filter(|(_, x)| !x.is_nan())
            .map(|(w, x)| w * x)
            .sum()
    })
}

/// Digest of where `column` is NaN.
fn nan_digest(column: &[f64]) -> u64 {
    let mut h = Fnv::new();
    let nan: Vec<u8> = column.iter().map(|x| u8::from(x.is_nan())).collect();
    h.bytes(&nan);
    h.0
}

/// The results of one golden case: named integer and float columns.
#[derive(Default)]
pub(crate) struct Golden {
    ints: Vec<(String, Vec<i64>)>,
    floats: Vec<(String, Vec<f64>)>,
}

impl Golden {
    /// Add an integer column, pinned exactly.
    pub(crate) fn int(&mut self, name: &str, values: impl IntoIterator<Item = i64>) {
        self.ints
            .push((name.to_string(), values.into_iter().collect()));
    }

    /// Add a float column, pinned within the case's tolerance.
    pub(crate) fn float(&mut self, name: &str, values: impl IntoIterator<Item = f64>) {
        self.floats
            .push((name.to_string(), values.into_iter().collect()));
    }

    /// The float column `name`, to change in tests of the pins.
    pub(crate) fn column_mut(&mut self, name: &str) -> &mut Vec<f64> {
        &mut self
            .floats
            .iter_mut()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("no column {name}"))
            .1
    }

    /// Digest of every value's bits, in order.
    fn digest(&self) -> u64 {
        let mut h = Fnv::new();
        for (name, v) in &self.ints {
            h.bytes(name.as_bytes());
            h.bytes(&(v.len() as u64).to_le_bytes());
            v.iter().for_each(|x| h.bytes(&x.to_le_bytes()));
        }
        for (name, v) in &self.floats {
            h.bytes(name.as_bytes());
            h.bytes(&(v.len() as u64).to_le_bytes());
            v.iter().for_each(|x| h.bytes(&x.to_bits().to_le_bytes()));
        }
        h.0
    }

    /// The fixture text (floats as shortest round-trip decimals).
    fn text(&self, case: &str) -> String {
        let join = |v: Vec<String>| v.join(" ");
        let mut t = format!(
            "# Golden pins of {case} (crate::testutil), written by ASEIS_GOLDEN_PRINT=1.\n"
        );
        writeln!(t, "digest {:#018x}", self.digest()).unwrap();
        for (name, v) in &self.ints {
            writeln!(
                t,
                "int {name} {}",
                join(v.iter().map(i64::to_string).collect())
            )
            .unwrap();
        }
        for (c, (name, v)) in self.floats.iter().enumerate() {
            writeln!(t, "len {name} {}", v.len()).unwrap();
            let rows = sample_rows(v.len());
            let values = rows.iter().map(|&k| format!("{:?}", v[k])).collect();
            writeln!(t, "value {name} {}", join(values)).unwrap();
            if v.len() > SAMPLE {
                writeln!(t, "nan {name} {:#018x}", nan_digest(v)).unwrap();
                let sums = weighted_sums(v, c).map(|x| format!("{x:?}"));
                writeln!(t, "sum {name} {}", sums.join(" ")).unwrap();
            }
        }
        t
    }

    /// The mismatches of these results against the fixture text `want`,
    /// as messages (none: they match), floats within `tol(want)` (NaN
    /// matching NaN). The digest line is not compared here.
    fn mismatches(
        &self,
        case: &str,
        want: &str,
        tol: &dyn Fn(f64) -> f64,
        prefix: bool,
    ) -> Vec<String> {
        let got = self.text(case);
        let lines = |t: &str| -> Vec<String> {
            t.lines()
                .filter(|l| !l.starts_with('#') && !l.starts_with("digest"))
                .map(str::to_string)
                .collect()
        };
        let (got, mut want) = (lines(&got), lines(want));
        if prefix {
            want.truncate(got.len());
        }
        if got.len() != want.len() {
            return vec![format!(
                "{} pinned lines, fixture {}",
                got.len(),
                want.len()
            )];
        }
        let close = |g: f64, w: f64| (g.is_nan() && w.is_nan()) || (g - w).abs() <= tol(w);
        let mut bad = Vec::new();
        for (g, w) in got.iter().zip(&want) {
            let (gk, wk): (Vec<&str>, Vec<&str>) = (
                g.split_whitespace().collect(),
                w.split_whitespace().collect(),
            );
            let float = matches!(gk[0], "value" | "sum");
            if gk.len() != wk.len() || gk[..2] != wk[..2] {
                bad.push(format!(
                    "{} != {}",
                    &g[..g.len().min(60)],
                    &w[..w.len().min(60)]
                ));
            } else if float {
                let parse = |x: &str| x.parse::<f64>().unwrap();
                if let Some(k) = (2..gk.len()).find(|&k| !close(parse(gk[k]), parse(wk[k]))) {
                    bad.push(format!(
                        "{} {}[{}]: {} != {}",
                        gk[0],
                        gk[1],
                        k - 2,
                        gk[k],
                        wk[k]
                    ));
                }
            } else if let Some(k) = (2..gk.len()).find(|&k| gk[k] != wk[k]) {
                bad.push(format!(
                    "{} {}[{}]: {} != {}",
                    gk[0],
                    gk[1],
                    k - 2,
                    gk[k],
                    wk[k]
                ));
            }
        }
        bad
    }

    /// Check these results of `case` against its fixture: the tolerance
    /// pins always (floats within `tol(pinned value)`), the digest when
    /// [`exact`] (else a differing digest is printed as a note). With
    /// `ASEIS_GOLDEN_PRINT` on, write the fixture instead.
    #[track_caller]
    pub(crate) fn check(&self, case: &str, tol: &dyn Fn(f64) -> f64) {
        let path = fixture(case);
        if printing() {
            std::fs::write(&path, self.text(case)).unwrap();
            eprintln!("{case}: wrote {}", path.display());
            return;
        }
        let want = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("{case}: {}: {e}", path.display()));
        let bad = self.mismatches(case, &want, tol, false);
        assert!(bad.is_empty(), "{case}: pins differ: {bad:#?}");
        let pinned = want
            .lines()
            .find_map(|l| l.strip_prefix("digest "))
            .and_then(|d| u64::from_str_radix(d.trim_start_matches("0x"), 16).ok())
            .unwrap_or_else(|| panic!("{case}: no digest in {}", path.display()));
        let digest = self.digest();
        if exact() {
            assert_eq!(
                digest, pinned,
                "{case}: digest {digest:#x}, golden {pinned:#x}"
            );
        } else if digest != pinned {
            eprintln!(
                "note: {case}: digest {digest:#x}, golden {pinned:#x}: the results moved \
                 within the pinned tolerances (not asserted: ASEIS_GOLDEN_EXACT is off or \
                 this is not the golden platform)"
            );
        }
    }

    /// Whether the pins of `case` catch these results, which hold the
    /// first columns of the case (for tests of the pins themselves).
    pub(crate) fn caught_prefix(&self, case: &str, tol: &dyn Fn(f64) -> f64) -> bool {
        let want = std::fs::read_to_string(fixture(case)).unwrap();
        !self.mismatches(case, &want, tol, true).is_empty()
    }
}

/// Swap two pairs of neighbouring values of `v` that are not sampled
/// ([`sample_rows`]), `(a, a + 1)` and `(c, c + 1)` with `v[a] - v[a + 1]
/// == v[c + 1] - v[c] != 0`, so that the plain sum and the index-weighted
/// sum `sum(k * v[k])` stay the same, bit for bit; false if there are no
/// such pairs.
pub(crate) fn cancelling_double_swap(v: &mut [f64]) -> bool {
    let sampled = sample_rows(v.len());
    let free =
        |k: usize| sampled.binary_search(&k).is_err() && sampled.binary_search(&(k + 1)).is_err();
    let mut by_diff = std::collections::HashMap::new();
    for a in 0..v.len().saturating_sub(1) {
        let d = v[a] - v[a + 1];
        if d == 0.0 || !d.is_finite() || !free(a) {
            continue;
        }
        if let Some(&c) = by_diff.get(&(-d).to_bits()) {
            let c: usize = c;
            if c + 1 < a {
                let linear =
                    |v: &[f64]| -> f64 { v.iter().enumerate().map(|(k, x)| k as f64 * x).sum() };
                let (plain, lin) = (v.iter().sum::<f64>(), linear(v));
                v.swap(a, a + 1);
                v.swap(c, c + 1);
                assert_eq!((v.iter().sum::<f64>(), linear(v)), (plain, lin));
                return true;
            }
        }
        by_diff.entry(d.to_bits()).or_insert(a);
    }
    false
}

/// The fixture file of `case`.
fn fixture(case: &str) -> PathBuf {
    let name: String = case
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/golden")
        .join(format!("{name}.txt"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_and_sums_are_fixed() {
        let rows = sample_rows(10_000);
        assert_eq!(rows.len(), SAMPLE);
        assert!(rows.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(rows, sample_rows(10_000));
        assert_eq!(sample_rows(5), vec![0, 1, 2, 3, 4]);
        let v: Vec<f64> = (0..1000).map(f64::from).collect();
        assert_eq!(weighted_sums(&v, 0), weighted_sums(&v, 0));
        assert_ne!(weighted_sums(&v, 0), weighted_sums(&v, 1));
        // NaN values are left out of the sums, and their positions pinned
        let mut w = v.clone();
        w[3] = f64::NAN;
        assert!(weighted_sums(&w, 0).iter().all(|s| s.is_finite()));
        assert_ne!(nan_digest(&w), nan_digest(&v));
    }
}
