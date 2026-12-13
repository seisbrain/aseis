//! Golden digests: the full output of `ph2dt` (every table and the
//! statistics), its dt.ct text, and the full `Relocation` of `relocate`
//! (every event, cluster, station, residual and iteration column, bit for
//! bit), on fixed synthetic catalogs and on the HypoDD examples, with one
//! thread and with four. They pin the arithmetic: a change meant to keep
//! the results (an optimization, a refactoring, another chunk size or
//! summation order) is checked to keep them, while the differential tests
//! only bound the results. The LSQR case has more than two chunks of
//! `solver::NORM_CHUNK` rows, so it also checks that the chunked products
//! and norms do not depend on the thread count.
//!
//! A change meant to alter results must update the digests: run
//!
//! ```text
//! ASEIS_GOLDEN_PRINT=1 cargo test --release -p aseis-hypodd --test golden -- --nocapture
//! ```
//!
//! (with `ASEIS_HYPODD_EXAMPLES` set for the example cases) and replace
//! [`GOLDEN`] with the printed lines, stating in the change why the results
//! moved. The digests were generated at the commit that introduced this
//! file; the relocation digests differ from commit 719f555 only through
//! the chunked LSQR norm (PORTING.md, *Vector norms in LSQR*), and the
//! ph2dt digests are the same as there.

mod common;

use std::path::Path;

use aseis_hypodd::control::{parse_hypodd_inp, parse_ph2dt_inp};
use aseis_hypodd::io::{
    format_dt_ct, parse_dt_cc, parse_dt_ct, parse_events, parse_phase, parse_stations, read_file,
};
use aseis_hypodd::solver::NORM_CHUNK;
use aseis_hypodd::synthetic::{Synthetic, SyntheticConfig, generate};
use aseis_hypodd::{
    Col, DataTypes, HypoddConfig, IterationSet, Ph2dtConfig, Solver, ph2dt, relocate,
};
use common::examples;

/// (case, digest).
const GOLDEN: &[(&str, u64)] = &[
    ("example1 dt.ct", 0x6451e76aa4b14b8c),
    ("example2 dt.ct", 0x6c459aede3da6bbd),
    ("example1 svd", 0x515664f579e8e048),
    ("example1 lsqr", 0x8cf7d229e479b550),
    ("synthetic 40 ph2dt", 0x21d5c9a5f307f220),
    ("synthetic 40 dt.ct", 0xfb06ae4bc94185ee),
    ("synthetic 40 svd", 0xf7369c875c03935f),
    ("synthetic 150 ph2dt", 0x0dfc93af78b6abbc),
    ("synthetic 150 dt.ct", 0x1bff853568b31198),
    ("synthetic 150 lsqr", 0xfee3e897315a1bcd),
];

/// FNV-1a, a fixed hash with no dependency.
fn fnv(text: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in text.as_bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Digest of the Debug text of `v`, which prints every f64 so that it
/// reads back to the same bits.
fn digest<T: std::fmt::Debug>(v: &T) -> u64 {
    fnv(&format!("{v:?}"))
}

fn check(case: &str, d: u64) {
    if std::env::var_os("ASEIS_GOLDEN_PRINT").is_some() {
        println!("    (\"{case}\", 0x{d:016x}),");
        return;
    }
    let want = GOLDEN
        .iter()
        .find(|(c, _)| *c == case)
        .unwrap_or_else(|| panic!("no golden digest for {case}"))
        .1;
    assert_eq!(d, want, "{case}: digest 0x{d:016x}, golden 0x{want:016x}");
}

/// `f` on a rayon pool of `threads` threads.
fn in_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(f)
}

/// `n` events at constant density, 30 stations, 10 ms pick noise.
fn catalog(n: usize) -> Synthetic {
    generate(&SyntheticConfig {
        n_events: n,
        n_stations: 30,
        seed: 7,
        cluster_radius: 0.17 * (n as f64).cbrt(),
        pick_noise: 0.01,
        ..Default::default()
    })
    .unwrap()
}

fn ph2dt_config() -> Ph2dtConfig {
    Ph2dtConfig {
        max_dist: 200.0,
        max_sep: 10.0,
        max_ngh: 10,
        min_lnk: 8,
        min_obs: 8,
        max_obs: 50,
        min_weight: 0.0,
    }
}

/// Two sets of four iterations, catalog P and S data, the second with a
/// residual cutoff.
fn hypodd_config(solver: Solver) -> HypoddConfig {
    let set = |wr: f64| IterationSet {
        niter: 4,
        wt_ccp: -9.0,
        wt_ccs: -9.0,
        wr_cc: -9.0,
        wd_cc: -9.0,
        wt_ctp: 1.0,
        wt_cts: 0.5,
        wr_ct: wr,
        wd_ct: -9.0,
        damp: 70.0,
    };
    HypoddConfig {
        data: DataTypes::Catalog,
        max_dist: 200.0,
        min_ds: -999.0,
        max_ds: -999.0,
        max_gap: -999.0,
        obs_ct: 8,
        solver,
        iterations: vec![set(-9.0), set(6.0)],
        ..HypoddConfig::new(SyntheticConfig::default().model)
    }
}

#[test]
fn synthetic_catalogs() {
    for (n, solver, name) in [(40, Solver::Svd, "svd"), (150, Solver::Lsqr, "lsqr")] {
        let s = catalog(n);
        let (ev, st, pk) = (s.catalog.view(), s.stations.view(), s.picks.view());
        let cfg = ph2dt_config();
        let p = in_pool(1, || ph2dt(ev, st, pk, &cfg).unwrap());
        let four = in_pool(4, || ph2dt(ev, st, pk, &cfg).unwrap());
        assert_eq!(digest(&p), digest(&four), "synthetic {n} ph2dt");
        check(&format!("synthetic {n} ph2dt"), digest(&p));
        let ids: Vec<i64> = (0..n as i64).collect();
        let text = format_dt_ct(p.dt.view(), Col::from(&ids[..]), &s.stations.code).unwrap();
        check(&format!("synthetic {n} dt.ct"), fnv(&text));
        if solver == Solver::Lsqr {
            assert!(p.dt.len() > 2 * NORM_CHUNK, "{} rows", p.dt.len());
        }
        let config = hypodd_config(solver);
        let run = || relocate(ev, st, Some(p.dt.view()), None, &config).unwrap();
        // (Digests, not ==: NaN marks values that do not apply.)
        let one = digest(&in_pool(1, run));
        assert_eq!(one, digest(&in_pool(4, run)), "synthetic {n} {name}");
        check(&format!("synthetic {n} {name}"), one);
    }
}

/// dt.ct of ph2dt on the example's own phase data and control file.
fn example_dt_ct(dir: &Path) -> String {
    let ctl = parse_ph2dt_inp(&read_file(dir.join("ph2dt.inp")).unwrap()).unwrap();
    let st = parse_stations(&read_file(dir.join(&ctl.station_file)).unwrap()).unwrap();
    let ph = parse_phase(&read_file(dir.join(&ctl.phase_file)).unwrap(), &st.code).unwrap();
    let r = ph2dt(ph.events.view(), st.view(), ph.picks.view(), &ctl.config).unwrap();
    format_dt_ct(r.dt.view(), Col::from(&ph.events.id[..]), &st.code).unwrap()
}

#[test]
fn examples_ph2dt_and_example1_relocation() {
    let ex = require!(examples(), "HypoDD example data");
    for name in ["example1", "example2"] {
        let dir = ex.join(name);
        let one = in_pool(1, || example_dt_ct(&dir));
        assert_eq!(one, in_pool(4, || example_dt_ct(&dir)), "{name}");
        check(&format!("{name} dt.ct"), fnv(&one));
    }
    // Example 1 with its own hypoDD.inp, inputs and data (catalog and
    // cross-correlation), with each solver.
    let dir = ex.join("example1");
    let ctl = parse_hypodd_inp(&read_file(dir.join("hypoDD.inp")).unwrap()).unwrap();
    let f = &ctl.files;
    let st = parse_stations(&read_file(dir.join(f.stations.as_ref().unwrap())).unwrap()).unwrap();
    let ev = parse_events(&read_file(dir.join(f.events.as_ref().unwrap())).unwrap()).unwrap();
    let ids = Col::from(&ev.id[..]);
    let ct = parse_dt_ct(
        &read_file(dir.join(f.dt_ct.as_ref().unwrap())).unwrap(),
        ids,
        &st.code,
    )
    .unwrap()
    .0;
    let cc = parse_dt_cc(
        &read_file(dir.join(f.dt_cc.as_ref().unwrap())).unwrap(),
        ids,
        &st.code,
    )
    .unwrap()
    .0;
    for (solver, name) in [(Solver::Svd, "svd"), (Solver::Lsqr, "lsqr")] {
        let config = HypoddConfig {
            solver,
            ..ctl.config.clone()
        };
        let run = || {
            relocate(
                ev.view(),
                st.view(),
                Some(ct.view()),
                Some(cc.view()),
                &config,
            )
            .unwrap()
        };
        let one = digest(&in_pool(1, run));
        assert_eq!(one, digest(&in_pool(4, run)), "example1 {name}");
        check(&format!("example1 {name}"), one);
    }
}
