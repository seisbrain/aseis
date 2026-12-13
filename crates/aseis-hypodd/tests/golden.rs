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
//! The digests need the reference platform's math library: `f64::hypot`
//! (separations, epicentral distances) calls the platform's libm, whose
//! last bit may differ elsewhere (another libm, or another rounding of the
//! same function), which changes digests without any regression. They are
//! therefore checked only on `cfg(all(target_os = "linux", target_arch =
//! "x86_64"))` (glibc). On every platform, [`PINNED`] values (sampled
//! differential times and their keys, locations, final RMS) are checked to
//! the relative tolerance [`PIN_TOL`], so a real change of results still
//! fails everywhere; the 1- versus 4-thread equality is asserted everywhere
//! too.
//!
//! A change meant to alter results must update both tables: run
//!
//! ```text
//! ASEIS_GOLDEN_PRINT=1 cargo test --release -p aseis-hypodd --test golden -- --nocapture --test-threads 1
//! ```
//!
//! (with `ASEIS_HYPODD_EXAMPLES` set for the example cases) on the
//! reference platform and replace [`GOLDEN`] and [`PINNED`] with the
//! printed lines, stating in the change why the results moved. The digests were generated at the commit that introduced this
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
    CatalogDt, Col, DataTypes, Events, HypoddConfig, IterationSet, Ph2dtConfig, Relocation, Solver,
    ph2dt, relocate,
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

/// Relative tolerance of [`PINNED`] (scaled by max(|value|, 1)).
/// Measured: with `hypot` computed in extended precision and rounded to
/// f64 (a different, valid last bit; `LD_PRELOAD` of a `hypotl` shim on
/// the reference platform), every digest but those of the dt.ct texts
/// changes, while the pinned values move by at most 1.2e-12 (the ph2dt
/// values not at all). Other libms may also round `sin`, `cos`, `atan2`
/// and `exp` differently; the tolerance leaves a factor of about 80.
const PIN_TOL: f64 = 1e-10;

/// (case, values): see [`dt_values`] and [`relocation_values`].
const PINNED: &[(&str, &[f64])] = &[
    (
        "example1 ph2dt",
        &[
            2012.0,
            0.0,
            7.0,
            125.0,
            0.0,
            0.010000000000000231,
            1.0,
            1.0,
            14.0,
            485.0,
            0.0,
            0.1200000000000001,
            1.0,
            3.0,
            6.0,
            101.0,
            0.0,
            0.08000000000000007,
            0.1,
            4.0,
            15.0,
            502.0,
            0.0,
            0.02999999999999936,
            0.5,
            6.0,
            9.0,
            95.0,
            0.0,
            -0.04999999999999982,
            0.6,
            9.0,
            10.0,
            1319.0,
            0.0,
            0.0,
            0.35,
            11.0,
            12.0,
            125.0,
            0.0,
            0.020000000000000018,
            0.35,
            15.0,
            8.0,
            502.0,
            0.0,
            0.17999999999999972,
            0.3,
        ],
    ),
    (
        "example2 ph2dt",
        &[
            66456.0,
            0.0,
            154.0,
            78.0,
            0.0,
            0.040000000000000036,
            1.0,
            27.0,
            53.0,
            297.0,
            0.0,
            0.009999999999999787,
            0.55,
            58.0,
            281.0,
            200.0,
            0.0,
            -0.05999999999999961,
            0.35,
            89.0,
            90.0,
            192.0,
            0.0,
            -0.009999999999999787,
            0.35,
            134.0,
            293.0,
            259.0,
            0.0,
            -0.040000000000000036,
            0.2,
            180.0,
            57.0,
            122.0,
            0.0,
            0.04999999999999982,
            0.3,
            228.0,
            283.0,
            230.0,
            0.0,
            0.009999999999999787,
            0.6,
            306.0,
            55.0,
            69.0,
            0.0,
            -0.009999999999999787,
            0.15000000000000002,
        ],
    ),
    (
        "example1 svd",
        &[
            13.0,
            0.02743018164577806,
            0.0045630268425512046,
            0.0,
            -455.22164115823216,
            -301.06512385970063,
            -548.098389529848,
            0.025558173656463623,
            -49.87426978510014,
            63.575793982786955,
            -56.22338952984762,
            0.0,
            -292.0769714073401,
            -275.59254352240714,
            -78.6546315662413,
            0.010320305824279785,
            60.51386077126771,
            -88.32557049487481,
            -16.779631566242514,
            0.0,
            -183.68070357652755,
            -126.64819200693955,
            221.12953722986538,
            -0.032517969608306885,
            129.97032957911225,
            -234.39719980281905,
            -36.995462770134324,
            0.0,
            -222.49422581239742,
            -66.89660623351301,
            776.2836220316434,
            -0.03469020128250122,
            85.76073691466296,
            -144.2855490375642,
            -31.841377968357065,
            0.0,
            -32.09464118185679,
            -22.27413927471389,
            177.21961516135565,
            -0.05266427993774414,
            -174.1009425875365,
            289.0366787380031,
            9.09461516135579,
            0.0,
            197.29325404966858,
            202.3467503562415,
            -235.46157705587945,
            0.0114516019821167,
            67.4988395128403,
            -100.12394443955789,
            36.4134229441202,
            0.0,
            420.25490989487935,
            48.21468319136102,
            117.19507412047214,
            -0.011215567588806152,
            -208.8578459154527,
            402.6395852511352,
            29.070074120472356,
            0.0,
            245.62372903034202,
            48.363511729121456,
            -326.00327091643067,
            0.0205458402633667,
            81.5907564187863,
            -157.47396597060524,
            -24.12827091643166,
        ],
    ),
    (
        "example1 lsqr",
        &[
            13.0,
            0.027117667564175607,
            0.004621179781601259,
            0.0,
            -469.62244499226813,
            -319.9139831934872,
            -430.9075207560351,
            0.016753852367401123,
            -66.45705998732615,
            47.591857314531545,
            60.96747924396517,
            0.0,
            -317.5688028299817,
            -298.86807137131655,
            2.8172319316119854,
            0.0036197304725646973,
            40.03650893862224,
            -116.6201383229355,
            64.69223193161078,
            0.0,
            -210.65046456527625,
            -148.95225536406542,
            293.3774205435782,
            -0.03891092538833618,
            110.34757408636638,
            -264.3323380751911,
            35.25242054357847,
            0.0,
            -246.25186170936786,
            -89.12530044113964,
            857.2148606840493,
            -0.041562020778656006,
            66.20431630668007,
            -170.65531459611785,
            49.08986068404886,
            0.0,
            -49.63583172852282,
            -42.76456399736617,
            280.6546427832899,
            -0.06087684631347656,
            -192.12776396318515,
            269.56737350297533,
            112.52964278329003,
            0.0,
            172.55650583720694,
            180.637468749012,
            -153.30351088342198,
            0.004534721374511719,
            48.39944604828888,
            -127.58042298710426,
            118.57148911657767,
            0.0,
            403.3565404370165,
            27.652893423635305,
            223.9301701284333,
            -0.019588470458984375,
            -226.94726293769168,
            383.88384904609256,
            135.80517012843353,
            0.0,
            219.83863646397594,
            26.05920204530321,
            -245.91718759422145,
            0.013857126235961914,
            61.96778175396479,
            -186.09407963977097,
            55.957812405777574,
        ],
    ),
    (
        "synthetic 40 ph2dt",
        &[
            12550.0,
            0.0,
            19.0,
            22.0,
            1.0,
            0.014780927723200499,
            0.5,
            3.0,
            9.0,
            2.0,
            1.0,
            0.006801183787311871,
            0.5,
            7.0,
            16.0,
            29.0,
            0.0,
            0.024779012403602252,
            1.0,
            12.0,
            36.0,
            0.0,
            1.0,
            0.09191404353301635,
            0.5,
            16.0,
            37.0,
            15.0,
            1.0,
            0.05578733772391509,
            0.5,
            22.0,
            21.0,
            14.0,
            0.0,
            -0.022584353647575828,
            1.0,
            29.0,
            37.0,
            18.0,
            1.0,
            0.05836480388656362,
            0.5,
            39.0,
            31.0,
            24.0,
            0.0,
            -0.008598924148973452,
            1.0,
        ],
    ),
    (
        "synthetic 40 svd",
        &[
            8.0,
            0.014419693277691078,
            f64::NAN,
            0.0,
            -118.51809916763045,
            -10.88289299104872,
            -537.700064417571,
            -0.00127410888671875,
            223.4923927517163,
            -290.8664762887566,
            362.7280980672314,
            0.0,
            -48.82423761571886,
            -362.31514240512297,
            -46.91697278022211,
            0.0057637691497802734,
            -168.30838216873363,
            211.52166899850496,
            329.7624963107353,
            0.0,
            68.74366826465916,
            172.00445356309046,
            35.51875144857242,
            0.003831028938293457,
            319.98985320667765,
            -144.45593147523567,
            -87.89048914129616,
            0.0,
            -41.89712587177041,
            212.51303686966594,
            2.935064158126721,
            0.001237034797668457,
            120.89321281039946,
            225.00779821767304,
            -226.2769159816358,
            0.0,
            -39.13141700238043,
            -191.3898931277913,
            -320.1328188444972,
            -0.002516627311706543,
            516.8500958865453,
            99.71811237233325,
            -100.67732101906834,
            0.0,
            106.77319720429068,
            -11.184702903221933,
            112.8894896000272,
            0.003564119338989258,
            -18.62152970493912,
            533.6894224236353,
            26.86832959366292,
            0.0,
            -206.3757593845139,
            -89.59597498119365,
            -307.36647570370934,
            0.0016657114028930664,
            46.608003303686004,
            532.9509295868038,
            25.412581269014467,
            0.0,
            175.016875434153,
            6.11789185853695,
            119.61035127027309,
            0.0023566484451293945,
            -191.57789678088676,
            -7.185457185317417,
            -540.1706594285561,
        ],
    ),
    (
        "synthetic 150 ph2dt",
        &[
            47400.0,
            0.0,
            44.0,
            25.0,
            1.0,
            0.10006088058855944,
            0.5,
            14.0,
            69.0,
            10.0,
            0.0,
            -0.003340701527846157,
            1.0,
            29.0,
            55.0,
            1.0,
            1.0,
            0.1054475722880035,
            0.5,
            44.0,
            21.0,
            5.0,
            0.0,
            0.04969258120361619,
            1.0,
            63.0,
            104.0,
            14.0,
            0.0,
            -0.005306399580184085,
            1.0,
            85.0,
            94.0,
            3.0,
            1.0,
            0.03450675301268724,
            0.5,
            111.0,
            142.0,
            6.0,
            0.0,
            0.010907657773125301,
            1.0,
            149.0,
            24.0,
            22.0,
            0.0,
            -0.030581475466735952,
            1.0,
        ],
    ),
    (
        "synthetic 150 lsqr",
        &[
            8.0,
            0.014642402986644707,
            f64::NAN,
            0.0,
            -51.371205262995545,
            371.0100522980042,
            7.02269891268692,
            0.002895832061767578,
            352.2559067657986,
            -404.2343916952556,
            584.425830336114,
            0.0,
            137.71872451755485,
            91.53535023500581,
            -120.640031492103,
            -0.0009528398513793945,
            307.9902991623873,
            13.264185544745484,
            150.62819532151474,
            0.0,
            208.2670852033175,
            -139.5801182511036,
            -499.0476549105285,
            0.0010938644409179688,
            -240.3567990014978,
            -554.3315313804691,
            451.0685568639818,
            0.0,
            -113.3549551859403,
            -269.7772113293695,
            126.92350186729406,
            0.004558563232421875,
            141.21150198086426,
            328.9940033264738,
            151.47664326310206,
            0.0,
            -138.75899511859302,
            -72.23414419712526,
            -252.07740110066544,
            0.005649089813232422,
            -726.1068109202541,
            -143.439618955053,
            -464.3979043172539,
            0.0,
            -143.78362905915765,
            -90.23628672792938,
            106.21007277465111,
            0.0009064674377441406,
            250.91606419459828,
            747.9197199645604,
            -226.6297501410097,
            0.0,
            -231.926804159599,
            -40.19322439745565,
            71.17861884632504,
            0.0003339052200317383,
            -11.357913874278433,
            -427.8135712221797,
            277.48807983840254,
            0.0,
            122.38901092302967,
            26.753013241886947,
            -19.725281741203915,
            -0.0024930238723754883,
            -98.39067378010381,
            -272.6202825153003,
            -421.3639435960399,
        ],
    ),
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

fn printing() -> bool {
    std::env::var_os("ASEIS_GOLDEN_PRINT").is_some()
}

/// The digest of `case` against [`GOLDEN`], on the reference platform.
fn check(case: &str, d: u64) {
    if printing() {
        println!("    (\"{case}\", 0x{d:016x}),");
        return;
    }
    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return;
    }
    let want = GOLDEN
        .iter()
        .find(|(c, _)| *c == case)
        .unwrap_or_else(|| panic!("no golden digest for {case}"))
        .1;
    assert_eq!(d, want, "{case}: digest 0x{d:016x}, golden 0x{want:016x}");
}

/// `values` of `case` against [`PINNED`], to [`PIN_TOL`] (NaN matches
/// NaN).
fn pin(case: &str, values: &[f64]) {
    if printing() {
        println!("    (\"{case}\", &{values:?}),");
        return;
    }
    let want = PINNED
        .iter()
        .find(|(c, _)| *c == case)
        .unwrap_or_else(|| panic!("no pinned values for {case}"))
        .1;
    assert_eq!(values.len(), want.len(), "{case}");
    for (k, (&v, &w)) in values.iter().zip(want).enumerate() {
        let close = (v - w).abs() <= PIN_TOL * w.abs().max(1.0) || (v.is_nan() && w.is_nan());
        assert!(close, "{case}[{k}]: {v:?}, pinned {w:?}");
    }
}

/// Eight row indices spread over `0..n`.
fn sample(n: usize) -> impl Iterator<Item = usize> {
    (0..8)
        .map(move |k| k * n.saturating_sub(1) / 7)
        .filter(move |_| n > 0)
}

/// The row count, then per sampled row its keys (event rows, station,
/// phase), differential time and weight.
fn dt_values(dt: &CatalogDt) -> Vec<f64> {
    let mut v = vec![dt.len() as f64];
    for k in sample(dt.len()) {
        v.extend([
            dt.ev1[k] as f64,
            dt.ev2[k] as f64,
            dt.station[k] as f64,
            dt.phase[k] as f64,
            dt.tt1[k] - dt.tt2[k],
            dt.weight[k],
        ]);
    }
    v
}

/// The number of iterations and the last one's catalog and
/// cross-correlation RMS, then per sampled event its status, its move from
/// the input location (latitude and longitude in 1e-5 degrees, about 1 m;
/// depth in m), its origin-time change (s) and its offsets from the
/// cluster centroid (m). (Moves rather than coordinates, so that the
/// tolerance scales with what the program computes.)
fn relocation_values(r: &Relocation, input: &Events) -> Vec<f64> {
    let it = &r.iterations;
    let last = it.iteration.len() - 1;
    let mut v = vec![it.iteration.len() as f64, it.rms_ct[last], it.rms_cc[last]];
    let e = &r.events;
    for k in sample(e.lat.len()) {
        v.extend([
            e.status[k] as f64,
            (e.lat[k] - input.lat[k]) * 1e5,
            (e.lon[k] - input.lon[k]) * 1e5,
            (e.depth[k] - input.depth[k]) * 1e3,
            e.time[k] - input.time[k],
            e.x[k],
            e.y[k],
            e.z[k],
        ]);
    }
    v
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
        pin(&format!("synthetic {n} ph2dt"), &dt_values(&p.dt));
        let ids: Vec<i64> = (0..n as i64).collect();
        let text = format_dt_ct(p.dt.view(), Col::from(&ids[..]), &s.stations.code).unwrap();
        check(&format!("synthetic {n} dt.ct"), fnv(&text));
        if solver == Solver::Lsqr {
            assert!(p.dt.len() > 2 * NORM_CHUNK, "{} rows", p.dt.len());
        }
        let config = hypodd_config(solver);
        let run = || relocate(ev, st, Some(p.dt.view()), None, &config).unwrap();
        // (Digests, not ==: NaN marks values that do not apply.)
        let r = in_pool(1, run);
        let one = digest(&r);
        assert_eq!(one, digest(&in_pool(4, run)), "synthetic {n} {name}");
        check(&format!("synthetic {n} {name}"), one);
        pin(
            &format!("synthetic {n} {name}"),
            &relocation_values(&r, &s.catalog),
        );
    }
}

/// ph2dt on the example's own phase data and control file: the values of
/// [`dt_values`] and the dt.ct text.
fn example_dt_ct(dir: &Path) -> (Vec<f64>, String) {
    let ctl = parse_ph2dt_inp(&read_file(dir.join("ph2dt.inp")).unwrap()).unwrap();
    let st = parse_stations(&read_file(dir.join(&ctl.station_file)).unwrap()).unwrap();
    let ph = parse_phase(&read_file(dir.join(&ctl.phase_file)).unwrap(), &st.code).unwrap();
    let r = ph2dt(ph.events.view(), st.view(), ph.picks.view(), &ctl.config).unwrap();
    let text = format_dt_ct(r.dt.view(), Col::from(&ph.events.id[..]), &st.code).unwrap();
    (dt_values(&r.dt), text)
}

#[test]
fn examples_ph2dt_and_example1_relocation() {
    let ex = require!(examples(), "HypoDD example data");
    for name in ["example1", "example2"] {
        let dir = ex.join(name);
        let one = in_pool(1, || example_dt_ct(&dir));
        assert_eq!(one, in_pool(4, || example_dt_ct(&dir)), "{name}");
        check(&format!("{name} dt.ct"), fnv(&one.1));
        pin(&format!("{name} ph2dt"), &one.0);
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
        let r = in_pool(1, run);
        let one = digest(&r);
        assert_eq!(one, digest(&in_pool(4, run)), "example1 {name}");
        check(&format!("example1 {name}"), one);
        pin(&format!("example1 {name}"), &relocation_values(&r, &ev));
    }
}
