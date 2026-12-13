# aseis agent guide

aseis rewrites established seismology programs in Rust, exposes them to Python through pyo3 with zero-copy numpy arrays, and wraps them in an ObsPy-level API. The programs:

| Program | Rust crate | Python package | Original (reference oracle) |
|---|---|---|---|
| HASH v1.2 | `crates/aseis-hash` | `aseis.hash` | `vendor/hash` (Fortran 77, public domain) |
| GrowClust | `crates/aseis-growclust` | `aseis.growclust` | `vendor/growclust` (Fortran 90, GPL-3) |
| Hypoinverse 1.41 | `crates/aseis-hypoinverse` | `aseis.hypoinverse` | `vendor/hypoinverse` (Fortran, public domain) |
| NonLinLoc | `crates/aseis-nonlinloc` | `aseis.nonlinloc` | `vendor/nonlinloc` (C, GPL-3) |
| HypoDD | `crates/aseis-hypodd` | `aseis.hypodd` | not vendored; black-box binary only (see Licensing) |

## Layout

- `crates/aseis-core`: shared Rust code (geometry, deterministic RNG).
- `crates/aseis-<prog>`: the pure-Rust rewrite of one program. No Python types here.
- `crates/aseis-py/src/<prog>.rs`: pyo3 bindings for one program, registered as `aseis._aseis.<prog>`. `common.rs` is the reference example of the binding pattern.
- `src/aseis/<prog>/`: the ObsPy-level Python API (`Catalog` in, `Catalog` out) calling `aseis._aseis.<prog>`.
- `src/aseis/core/`: shared Python helpers (pick tables, station lookup, velocity models, differential times).
- `src/aseis/testing.py`: synthetic datasets with known truth (`make_synthetic_dataset`).
- `src/aseis/reference/<prog>/`: wrappers that run the original compiled programs as subprocesses. They are the oracles for differential tests and stay working.
- `tests/<prog>/`: Python tests. `fuzz/<prog>/`: a cargo-fuzz crate per program.
- `vendor/`: original sources, built only for testing by `scripts/build_reference.sh` into `build/reference/aseis/bin`. Never shipped in wheels.

## Rules for program work

- Stay inside your program's paths: `crates/aseis-<prog>/`, `crates/aseis-py/src/<prog>.rs`, `src/aseis/<prog>/`, `tests/<prog>/`, `fuzz/<prog>/`. You may add dependencies to your own crate's `Cargo.toml`. Do not edit shared files (root `Cargo.toml`, `crates/aseis-core`, `crates/aseis-py/src/lib.rs`, `crates/aseis-py/Cargo.toml`, `pyproject.toml`, `src/aseis/core/`, `src/aseis/testing.py`, `src/aseis/reference/`, `AGENTS.md`); describe needed shared changes in your report instead.
- Do not commit, push, or add AI attribution anywhere.
- Port the algorithm, not the accidents. Use f64 throughout. Where the rewrite deliberately differs from the original (bug fixes, NaN guards, removed fixed array limits, different RNG), record each difference in `crates/aseis-<prog>/PORTING.md` with the original location (file and routine), the reason, and the test that demonstrates it. Everything else must match the original within stated tolerances.
- Remove fixed array limits; validate inputs and return typed errors (`thiserror`) instead of panicking. Never panic across the FFI boundary on user input.
- Parallelize with rayon where it pays (independent events, grid searches, bootstrap). Results must be identical for any thread count: derive random streams from `aseis_core::rng::Rng::for_stream(seed, stream_id)` per independent unit, never from a shared generator. Test `RAYON_NUM_THREADS=1` against the default.
- Prefer pure-Rust dependencies (e.g. `faer` or `nalgebra` for linear algebra) so wheels need no system libraries.
- No coverage exclusions (`# pragma: no cover`, `#[coverage(off)]`). Use `assert!`/`debug_assert!` for internal invariants that cannot be reached.

## Bindings and zero copy

- Take arrays as `PyReadonlyArray1/2<T>` and use `.as_array()` views; do not convert to `Vec` on the way in.
- Return arrays by moving owned `Vec`/`ndarray::Array` into numpy with `into_pyarray` (no copy). Return a dict or tuple of arrays for tabular results.
- Release the GIL around computation with `py.detach(|| ...)`.
- Validate lengths, shapes and values and raise `ValueError` with a clear message.
- Python tests must prove zero copy: inputs via `aseis._aseis.common._data_address` (or an equivalent per-module helper) and outputs via `arr.flags.owndata is False and arr.base is not None`.

## Testing

Every program needs:

1. Rust unit tests and proptest properties in its crate.
2. Differential tests against the original program on the same inputs: the bundled example datasets in `vendor/<prog>` plus synthetic data from `aseis.testing`. They skip when the reference binaries are missing. State tolerances explicitly and justify them (e.g. single versus double precision).
3. Python tests in `tests/<prog>/`: the ObsPy API against synthetic truth, hypothesis-based fuzzing of the bindings (random shapes, NaN/inf, empty inputs; must raise `ValueError` or succeed, never crash), zero-copy checks, and thread-count determinism.
4. A cargo-fuzz crate in `fuzz/<prog>/` with targets for every parser and numeric entry point. Run each target for at least 5 minutes without a crash, and report the commands and the results.
5. Coverage: at least 90% line coverage for `crates/aseis-<prog>` (`cargo llvm-cov -p aseis-<prog>`) and for `src/aseis/<prog>` (`pytest --cov=aseis.<prog>`). Report the numbers.

## Commands

```bash
export PATH=~/mambaforge/envs/aseis/bin:$PATH          # gfortran, cmake, python 3.12
export ASEIS_BIN_DIR=/home/derrick/Gits/aseis/build/reference/aseis/bin   # reference binaries
cargo test -p aseis-<prog>
cargo clippy -p aseis-<prog> --all-targets -- -D warnings
cargo fmt --all --check
cargo llvm-cov -p aseis-<prog> --summary-only
pip install --no-build-isolation -e .                   # rebuild the extension (in your venv)
pytest tests/<prog> --cov=aseis.<prog>
ruff check src tests && ruff format --check src tests
cargo +nightly fuzz run --fuzz-dir fuzz/<prog> <target> -- -max_total_time=300
```

## Licensing

- HASH and Hypoinverse are US Government public domain works.
- GrowClust and NonLinLoc are GPL-3; the rewrites are derivative works under the repository's GPL-3.0-only license. Keep an attribution header naming the original authors in each crate's `lib.rs`.
- HypoDD carries no license, and its author asks that modified code not be redistributed. The HypoDD rewrite is therefore a clean-room implementation: do not read, download or translate HypoDD source code. Work from the published method (Waldhauser & Ellsworth, 2000, BSSA 90(6); Waldhauser, 2001, USGS Open-File Report 01-113 for file formats and parameters) and use the locally built `hypoDD`/`ph2dt` binaries only as black-box oracles.
