//! The catalog and cluster file parsers behind `aseis.growclust.io`'s
//! `read_catalog` and `read_clusters`: every non-blank line gives exactly
//! one row (or the parse fails), every column has one value per row, and
//! a line that ends before its last field is refused.

#![no_main]

use aseis_growclust::io::{parse_catalog, parse_clusters};
use libfuzzer_sys::fuzz_target;

/// Start column of the last field of a catalog line, of a cluster header
/// and of a cluster event line.
const CATALOG_LAST: usize = 169;
const HEADER_LAST: usize = 45;
const EVENT_LAST: usize = 163;

fuzz_target!(|data: &[u8]| {
    let Some((&kind, rest)) = data.split_first() else {
        return;
    };
    let text = String::from_utf8_lossy(rest);
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    if kind % 2 == 0 {
        if let Ok(c) = parse_catalog(&text, "fuzz") {
            let n = lines.len();
            assert_eq!(c.id.len(), n);
            for len in [
                c.time.len(),
                c.lat.len(),
                c.lon.len(),
                c.depth.len(),
                c.mag.len(),
                c.qid.len(),
                c.cluster.len(),
                c.cluster_size.len(),
                c.n_pairs.len(),
                c.n_dt_p.len(),
                c.n_dt_s.len(),
                c.rms_p.len(),
                c.rms_s.len(),
                c.mad_h.len(),
                c.mad_z.len(),
                c.mad_t.len(),
                c.lat_cat.len(),
                c.lon_cat.len(),
                c.depth_cat.len(),
            ] {
                assert_eq!(len, n);
            }
            assert!(lines.iter().all(|l| l.trim_end().len() > CATALOG_LAST));
        }
    } else if let Ok(c) = parse_clusters(&text, "fuzz") {
        assert_eq!(c.clusters.len() + c.members.len(), lines.len());
        for l in &lines {
            let len = l.trim_end().len();
            assert!(len > HEADER_LAST && (len <= 53 || len > EVENT_LAST));
        }
    }
});
