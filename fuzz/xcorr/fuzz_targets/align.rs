//! Clustering and alignment by similarity over random traces (NaN,
//! infinities, empty and one-sample traces, any start times) and
//! parameters: an error or a result of the right shape, finite shifts and
//! coefficients in (0, 1]; `pairs` agrees with the pairs of `cluster`;
//! `align` along the clustering labels the clusters alike, and along a
//! clustering with random edits (lags, statuses, dendrogram rows, lengths)
//! gives a result or an error, never a panic.

#![no_main]

mod common;

use aseis_xcorr::align::{Params, align, cluster, pairs};
use aseis_xcorr::linkage::Method;
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n = b.below(7);
    let traces: Vec<Vec<f64>> = (0..n)
        .map(|_| {
            let len = b.below(120);
            b.floats(len, -1e3, 1e3)
        })
        .collect();
    let rate = if b.bool() { 100.0 } else { b.f64(0.0, 500.0) };
    let mut rates = vec![rate; n];
    if n > 0 && b.below(8) == 0 {
        rates[n - 1] = 40.0;
    }
    let starts = b.floats(n, -1.0, 1.0);
    let params = Params {
        max_lag: b.f64(0.0, 0.5),
        linkage: Method::from_name(Method::NAMES[b.below(4)]).unwrap(),
        min_cc: b.f64(-1.0, 1.0),
    };
    let Ok(c) = cluster(&traces, &rates, &starts, &params) else {
        return;
    };
    assert_eq!(c.cluster.len(), n);
    assert_eq!(c.linkage.len(), n.saturating_sub(1));
    assert_eq!(c.pairs.cc.len(), n * n.saturating_sub(1) / 2);
    for (cc, s) in c.pairs.cc.iter().zip(&c.pairs.status) {
        assert!(*s != 0 || (*cc > 0.0 && *cc <= 1.0));
    }
    let p = pairs(&traces, &rates, &starts, params.max_lag).unwrap();
    assert_eq!(p.status, c.pairs.status);
    if let Ok(a) = align(&traces, &rates, &starts, &c.pairs, &c.linkage, &params) {
        assert_eq!(a.shift.len(), n);
        assert_eq!(a.cluster, c.cluster);
        assert!(a.shift.iter().all(|s| s.is_finite()));
    }
    // Random edits of the clustering.
    let mut edited = c.clone();
    for _ in 0..b.below(4) {
        match b.below(6) {
            0 if !edited.pairs.lag.is_empty() => {
                let k = b.below(edited.pairs.lag.len());
                edited.pairs.lag[k] = b.f64(-1e3, 1e3);
            }
            1 if !edited.pairs.status.is_empty() => {
                let k = b.below(edited.pairs.status.len());
                edited.pairs.status[k] = b.below(6) as i64 - 1;
            }
            2 if !edited.linkage.is_empty() => {
                let k = b.below(edited.linkage.len());
                edited.linkage[k].a = b.below(2 * n + 2);
                edited.linkage[k].b = b.below(2 * n + 2);
                edited.linkage[k].count = b.below(n + 2);
            }
            3 if !edited.linkage.is_empty() => {
                let k = b.below(edited.linkage.len());
                edited.linkage[k].distance = b.f64(-1.0, 3.0);
            }
            4 => {
                edited.pairs.cc.push(0.5);
            }
            _ => {
                edited.linkage.truncate(b.below(n + 1));
            }
        }
    }
    let _ = align(
        &traces,
        &rates,
        &starts,
        &edited.pairs,
        &edited.linkage,
        &params,
    );
});
