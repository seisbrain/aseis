//! The hierarchical clustering and relocation loop of `growclust.f90`.

use ndarray::ArrayView1;

use crate::config::Config;
use crate::data::PairData;
use crate::error::{GrowClustError, Result};
use crate::geo::{DEGKM, flat_km};
use crate::relocate::{LinkObs, Lookups, Scratch, SearchParams, difclust};
use crate::stats::indexx;
use crate::velocity::TravelTimeTables;

/// Largest origin-time correction the original accepts (s).
const MAX_TIME_CORRECTION: f64 = 50.0;
/// Number of best event pairs used to relocate two clusters.
const MAX_LINK_PAIRS: usize = 10;

/// One cluster merger (a row of the original's GrowLog).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Merge {
    /// Provisional cluster of the first event (0-based event index that
    /// names the cluster); the merged cluster keeps this number.
    pub cluster1: usize,
    /// Provisional cluster of the second event (evacuated by the merger).
    pub cluster2: usize,
    /// Size of `cluster1` before the merger.
    pub size1: usize,
    /// Size of `cluster2` before the merger.
    pub size2: usize,
    /// Number of event pairs used to relocate the clusters (at most 10).
    pub n_pairs: usize,
    /// Number of differential times of those pairs.
    pub n_dt: usize,
    /// Latitude difference of the relocated centroids, 2 minus 1 (degrees).
    pub dlat: f64,
    /// Longitude difference of the relocated centroids (degrees).
    pub dlon: f64,
    /// Depth difference of the relocated centroids (km).
    pub ddep: f64,
    /// Catalog distance between the two cluster centroids (km).
    pub distance: f64,
    /// RMS differential-time residual of the joint relocation (s).
    pub rms: f64,
    /// Median absolute residual of the joint relocation (s).
    pub rmed: f64,
}

/// Catalog positions (depths already shifted by the datum).
pub(crate) struct Catalog<'a> {
    pub lat: ArrayView1<'a, f64>,
    pub lon: ArrayView1<'a, f64>,
    pub dep: ArrayView1<'a, f64>,
    /// Minimum catalog depth (km, datum shifted).
    pub min_dep: f64,
}

/// Final state of one run of the clustering loop.
#[derive(Clone, Debug)]
pub(crate) struct ClusterResult {
    pub lat: Vec<f64>,
    pub lon: Vec<f64>,
    pub dep: Vec<f64>,
    pub tim: Vec<f64>,
    /// 1-based cluster number of each event (largest cluster first).
    pub cluster: Vec<usize>,
    /// Size of each event's cluster.
    pub nbranch: Vec<usize>,
    /// Cluster sizes and centroids, indexed by cluster number - 1.
    pub csize: Vec<usize>,
    pub clat: Vec<f64>,
    pub clon: Vec<f64>,
    pub cdep: Vec<f64>,
    pub ctim: Vec<f64>,
    pub merges: Vec<Merge>,
}

/// How often each observation is used: once (`None`, the data as
/// selected), or `counts[k]` times (a bootstrap resample).
#[inline]
fn uses(counts: Option<&[u32]>, k: usize) -> usize {
    counts.map_or(1, |c| c[k] as usize)
}

/// Similarity coefficient of each pair (`rfactor`): the number of good
/// observations times their mean correlation, -1 for pairs to skip.
/// `min_obs` is the minimum number of observations of a usable pair.
pub(crate) fn similarity(
    pairs: &PairData,
    counts: Option<&[u32]>,
    cfg: &Config,
    min_obs: usize,
) -> Vec<f64> {
    let obs = &pairs.obs;
    (0..pairs.n_pairs())
        .map(|ip| {
            let (a, b) = (pairs.start[ip], pairs.end[ip]);
            let n: usize = (a..b).map(|k| uses(counts, k)).sum();
            if n < min_obs.max(1) {
                return -1.0;
            }
            let mut ngood = 0usize;
            let mut sum = 0.0;
            for k in a..b {
                if obs.dist[k] <= cfg.delmax && obs.rxcor[k] >= cfg.rmin {
                    let m = uses(counts, k);
                    ngood += m;
                    sum += m as f64 * obs.rxcor[k];
                }
            }
            if ngood > 0 {
                ngood as f64 * (sum / ngood as f64)
            } else {
                0.0
            }
        })
        .collect()
}

/// Merge two ascending index lists.
fn merge_sorted(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i] < b[j] {
            out.push(a[i]);
            i += 1;
        } else {
            out.push(b[j]);
            j += 1;
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

/// Run the clustering loop over the pairs in decreasing order of
/// `rfactor`, starting from the catalog with every event in its own
/// cluster, with each observation used `counts[k]` times (once if `None`).
/// Merger records are kept when `record` is set.
pub(crate) fn grow_clusters(
    cat: &Catalog,
    pairs: &PairData,
    counts: Option<&[u32]>,
    rfactor: &[f64],
    tables: &TravelTimeTables,
    cfg: &Config,
    record: bool,
) -> Result<ClusterResult> {
    let nq = cat.lat.len();
    let npair = pairs.n_pairs();
    let obs = &pairs.obs;
    let mut qlat = cat.lat.to_vec();
    let mut qlon = cat.lon.to_vec();
    let mut qdep = cat.dep.to_vec();
    let mut qtim = vec![0.0; nq];
    let mut tree: Vec<usize> = (0..nq).collect();
    let mut members: Vec<Vec<usize>> = (0..nq).map(|i| vec![i]).collect();
    let mut tlat = qlat.clone();
    let mut tlon = qlon.clone();
    let mut tdep = qdep.clone();
    let mut torg = vec![0.0; nq];

    let order = indexx(rfactor);
    let mut rank = vec![0usize; npair];
    for (r, &ip) in order.iter().enumerate() {
        rank[ip] = r;
    }
    // Usable pairs touching each event, as (rank, pair), best first (u32:
    // pairs are at most `crate::data::MAX_DIFF_TIMES`).
    let mut pairs_of: Vec<Vec<(u32, u32)>> = vec![Vec::new(); nq];
    for ip in 0..npair {
        if rfactor[ip] >= 0.0 {
            let entry = (rank[ip] as u32, ip as u32);
            pairs_of[pairs.ev1[ip]].push(entry);
            if pairs.ev2[ip] != pairs.ev1[ip] {
                pairs_of[pairs.ev2[ip]].push(entry);
            }
        }
    }
    for p in &mut pairs_of {
        p.sort_unstable_by_key(|&(r, _)| std::cmp::Reverse(r));
    }

    let params = SearchParams {
        boxwid: cfg.boxwid,
        nit: cfg.nit,
        norm: cfg.norm,
        parallel: record,
    };
    let lookups = Lookups::new(tables);
    let mut scratch = Scratch::default();
    let mut links: Vec<LinkObs> = Vec::new();
    let mut candidates: Vec<(usize, usize, bool)> = Vec::new();
    let mut merges = Vec::new();
    let min_dep = cat.min_dep.min(0.0);

    for kraw in (0..npair).rev() {
        let ip = order[kraw];
        if rfactor[ip] < 0.0 {
            continue;
        }
        let (i, j) = (pairs.ev1[ip], pairs.ev2[ip]);
        let (ti, tj) = (tree[i], tree[j]);
        let check_time = |offset_s: f64| {
            if offset_s.abs() > MAX_TIME_CORRECTION {
                Err(GrowClustError::OriginTimeCorrection {
                    offset_s,
                    event1: i,
                    event2: j,
                })
            } else {
                Ok(())
            }
        };
        if i == j || ti == tj {
            continue;
        }
        let qlat0 = (qlat[i] + qlat[j]) / 2.0;
        let cosqlat = qlat0.to_radians().cos();
        let dy = (tlat[ti] - tlat[tj]) * DEGKM;
        let dx = (tlon[ti] - tlon[tj]) * DEGKM * cosqlat;
        let dz = tdep[ti] - tdep[tj];
        let distance = (dx * dx + dy * dy + dz * dz).sqrt();
        if distance > cfg.distmax {
            continue;
        }

        // The (at most ten) best-ranked pairs linking the two clusters, not
        // ranked above the current pair, best first (ranks are distinct).
        // Each linking pair has exactly one event in the smaller cluster.
        candidates.clear();
        let (small, other) = if members[ti].len() <= members[tj].len() {
            (ti, tj)
        } else {
            (tj, ti)
        };
        for &e in &members[small] {
            let list = &pairs_of[e];
            let first = list.partition_point(|&(r, _)| r as usize > kraw);
            for &(r, ip8) in &list[first..] {
                let (r, ip8) = (r as usize, ip8 as usize);
                // The rest of the list ranks below the ten found so far.
                if candidates.len() == MAX_LINK_PAIRS && r < candidates[MAX_LINK_PAIRS - 1].0 {
                    break;
                }
                let (t1, t2) = (tree[pairs.ev1[ip8]], tree[pairs.ev2[ip8]]);
                if (t1 == small && t2 == other) || (t1 == other && t2 == small) {
                    let at = candidates.partition_point(|c| c.0 > r);
                    candidates.insert(at, (r, ip8, t1 == ti));
                    candidates.truncate(MAX_LINK_PAIRS);
                }
            }
        }
        debug_assert!(!candidates.is_empty());

        links.clear();
        for &(_, ip8, forward) in &candidates {
            let (a, b) = if forward {
                (pairs.ev1[ip8], pairs.ev2[ip8])
            } else {
                (pairs.ev2[ip8], pairs.ev1[ip8])
            };
            let off = |e: usize| {
                let t = tree[e];
                [
                    qlat[e] - tlat[t],
                    qlon[e] - tlon[t],
                    qdep[e] - tdep[t],
                    qtim[e] - torg[t],
                ]
            };
            let (off1, off2) = (off(a), off(b));
            check_time(off2[3])?;
            let sign = if forward { 1.0 } else { -1.0 };
            for k in pairs.start[ip8]..pairs.end[ip8] {
                let link = LinkObs {
                    tdif: sign * obs.tdif[k],
                    phase: obs.phase[k],
                    slat: pairs.slat[pairs.station(k)],
                    slon: pairs.slon[pairs.station(k)],
                    off1,
                    off2,
                };
                links.extend(std::iter::repeat_n(link, uses(counts, k)));
            }
        }

        let center = (
            (tlat[ti] + tlat[tj]) / 2.0,
            (tlon[ti] + tlon[tj]) / 2.0,
            (tdep[ti] + tdep[tj]) / 2.0,
        );
        let fit = difclust(center, &links, &lookups, params, &mut scratch)?;
        if fit.dep1 < min_dep || fit.dep2 < min_dep {
            continue;
        }
        check_time(fit.torgdif)?;
        if fit.rms > cfg.rmsmax || fit.rmed > cfg.rmedmax {
            continue;
        }
        if fit.cdist > cfg.distmax2 {
            continue;
        }

        // Centroid shift tests, allowing for a common offset.
        let nbi = members[ti].len();
        let nbj = members[tj].len();
        let (wi, wj, wsum) = (nbi as f64, nbj as f64, (nbi + nbj) as f64);
        let clat1 = (tlat[ti] * wi + tlat[tj] * wj) / wsum;
        let clon1 = (tlon[ti] * wi + tlon[tj] * wj) / wsum;
        let cdep1 = (tdep[ti] * wi + tdep[tj] * wj) / wsum;
        let clat2 = (fit.lat1 * wi + fit.lat2 * wj) / wsum;
        let clon2 = (fit.lon1 * wi + fit.lon2 * wj) / wsum;
        let cdep2 = (fit.dep1 * wi + fit.dep2 * wj) / wsum;
        let cos0 = center.0.to_radians().cos();
        let shift_ok = |nb: usize, lat: f64, lon: f64, dep: f64, t: usize| {
            if nb < cfg.nclustshiftmin {
                return true;
            }
            let dz = dep - tdep[t] - (cdep2 - cdep1);
            let dh = flat_km(
                lat - tlat[t] - (clat2 - clat1),
                lon - tlon[t] - (clon2 - clon1),
                cos0,
            );
            dz.abs() <= cfg.vshiftmax && dh <= cfg.hshiftmax
        };
        if !shift_ok(nbi, fit.lat1, fit.lon1, fit.dep1, ti)
            || !shift_ok(nbj, fit.lat2, fit.lon2, fit.dep2, tj)
        {
            continue;
        }

        // Approved: move both clusters and join them as cluster ti.
        let off1 = [
            fit.lat1 - tlat[ti],
            fit.lon1 - tlon[ti],
            fit.dep1 - tdep[ti],
            torg[ti] - fit.torgdif / 2.0,
        ];
        let off2 = [
            fit.lat2 - tlat[tj],
            fit.lon2 - tlon[tj],
            fit.dep2 - tdep[tj],
            torg[tj] + fit.torgdif / 2.0,
        ];
        check_time(off1[3])?;
        check_time(off2[3])?;
        for (t, off) in [(ti, off1), (tj, off2)] {
            for &e in &members[t] {
                qlat[e] += off[0];
                qlon[e] += off[1];
                qdep[e] += off[2];
                qtim[e] += off[3];
                check_time(qtim[e])?;
            }
        }
        let merged = merge_sorted(&members[ti], &members[tj]);
        for &e in &members[tj] {
            tree[e] = ti;
        }
        members[tj] = Vec::new();
        if record {
            merges.push(Merge {
                cluster1: ti,
                cluster2: tj,
                size1: nbi,
                size2: nbj,
                n_pairs: candidates.len(),
                n_dt: links.len(),
                dlat: fit.lat2 - fit.lat1,
                dlon: fit.lon2 - fit.lon1,
                ddep: fit.dep2 - fit.dep1,
                distance,
                rms: fit.rms,
                rmed: fit.rmed,
            });
        }

        // Shift the cluster to its catalog centroid; zero its mean time.
        let n = merged.len() as f64;
        let (mut slat, mut slon, mut sdep) = (0.0, 0.0, 0.0);
        let (mut clat, mut clon, mut cdep, mut tavg) = (0.0, 0.0, 0.0, 0.0);
        for &e in &merged {
            slat += qlat[e];
            slon += qlon[e];
            sdep += qdep[e];
            clat += cat.lat[e];
            clon += cat.lon[e];
            cdep += cat.dep[e];
            tavg += qtim[e];
        }
        tlat[ti] = clat / n;
        tlon[ti] = clon / n;
        tdep[ti] = cdep / n;
        torg[ti] = 0.0;
        let (olat, olon, odep, otim) = (
            tlat[ti] - slat / n,
            tlon[ti] - slon / n,
            tdep[ti] - sdep / n,
            tavg / n,
        );
        for &e in &merged {
            qlat[e] += olat;
            qlon[e] += olon;
            qdep[e] += odep;
            qtim[e] -= otim;
        }
        members[ti] = merged;
    }

    // Renumber clusters by decreasing size (ties in INDEXX order).
    let neg_size: Vec<f64> = members.iter().map(|m| -(m.len() as f64)).collect();
    let order = indexx(&neg_size);
    let mut new_id = vec![0usize; nq];
    let (mut csize, mut clat, mut clon, mut cdep, mut ctim) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &t in &order {
        if members[t].is_empty() {
            continue;
        }
        csize.push(members[t].len());
        clat.push(tlat[t]);
        clon.push(tlon[t]);
        cdep.push(tdep[t]);
        ctim.push(torg[t]);
        new_id[t] = csize.len();
    }
    let cluster: Vec<usize> = tree.iter().map(|&t| new_id[t]).collect();
    let nbranch: Vec<usize> = cluster.iter().map(|&c| csize[c - 1]).collect();
    Ok(ClusterResult {
        lat: qlat,
        lon: qlon,
        dep: qdep,
        tim: qtim,
        cluster,
        nbranch,
        csize,
        clat,
        clon,
        cdep,
        ctim,
        merges,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_sorted_lists() {
        assert_eq!(
            merge_sorted(&[1, 4, 9], &[2, 3, 10, 11]),
            vec![1, 2, 3, 4, 9, 10, 11]
        );
        assert_eq!(merge_sorted(&[], &[2]), vec![2]);
    }

    #[test]
    fn similarity_rules() {
        let pairs = PairData {
            ev1: vec![0, 0, 1],
            ev2: vec![1, 2, 2],
            start: vec![0, 3, 3],
            end: vec![3, 3, 5],
            obs: crate::data::ObsData {
                tdif: vec![0.0; 5],
                phase: vec![crate::velocity::Phase::P; 5],
                dist: vec![10.0, 10.0, 100.0, 10.0, 10.0],
                rxcor: vec![0.9, 0.7, 0.9, 0.5, 0.4],
                station: vec![0; 5],
            },
            slat: vec![0.0],
            slon: vec![0.0],
        };
        let cfg = Config::default();
        let r = similarity(&pairs, None, &cfg, 1);
        assert!((r[0] - 1.6).abs() < 1e-12);
        assert_eq!(r[1], -1.0);
        assert_eq!(r[2], 0.0);
        // the bootstrap rule: three observations, and the first pair is not
        // skipped (deviation 10)
        let r3 = similarity(&pairs, None, &cfg, 3);
        assert!(r3[0] > 0.0 && r3[2] == -1.0);
        // resampled: observations counted with multiplicity
        let counts = [2, 0, 1, 3, 0];
        let rb = similarity(&pairs, Some(&counts), &cfg, 3);
        assert!((rb[0] - 1.8).abs() < 1e-12 && rb[2] == 0.0, "{rb:?}");
        let rb = similarity(&pairs, Some(&[1, 0, 1, 2, 0]), &cfg, 3);
        assert_eq!(rb[0], -1.0);
    }
}
