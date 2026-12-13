"""The rewrite against the original GrowClust (``aseis.reference.growclust``).

Both run on the same catalog, stations, differential times and model. The
reference writes its inputs as text (latitudes to 1e-6 degrees, depths to
0.1 m, origin times to 0.1 ms, dt to 0.01 ms, weights to 1e-4), so the
test data are rounded to these digits first. It computes in single
precision and prints locations to 1e-5 degrees, depths to 1 m and times
to 1 ms, and RMS to 0.01 s (0.00 for none, NaN in the rewrite).

Cluster numbers, sizes, pair and differential-time counts must be
identical, and RMS within half a printed digit. Locations: the grid search
picks the best of 27 trials per step, so a difference in the last digits
of a misfit (single versus double precision; the tables differ by about
1e-5 s) can change one choice and move a cluster by up to the step size of
that iteration. Perturbing dt by 1e-6 s moves the rewrite's own solution
of the ``relaxed-shifts-p-only`` case by up to 10 m. ``TIGHT`` cases must
agree to one printed digit (1.5e-5 degrees, 2 m depth, 2 ms; observed below
0.5e-5 degrees, 0.5 m and 0.5 ms); the others to 15 m and 2 ms (observed
up to 10.5 m).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from conftest import requires_reference
from growclust_helpers import COMMENT
from obspy import UTCDateTime

from aseis.growclust import catalog_differential_times, relocate
from aseis.reference.growclust import relocate as reference
from aseis.testing import make_synthetic_dataset

pytestmark = requires_reference("growclust")

TIGHT = (1.5e-5, 2.0)
LOOSE = (15.0 / 111195.0, 15.0)
CASES = {
    "defaults": ({}, 0.0, LOOSE),
    "relaxed-shifts-p-only": (
        dict(
            p_only=True,
            min_cc=0.5,
            max_rms=0.3,
            params={"hshiftmax": 10.0, "vshiftmax": 10.0, "irelonorm": 2},
        ),
        0.003,
        LOOSE,
    ),
    "robust-cuts": (
        dict(
            min_pair_cc=0.2,
            min_good=6,
            max_station_distance_km=40.0,
            params={
                "hshiftmax": 4.0,
                "vshiftmax": 3.0,
                "irelonorm": 3,
                "distmax": 5.0,
                "distmax2": 4.0,
                "rmedmax": 0.02,
            },
        ),
        0.005,
        TIGHT,
    ),
}


@pytest.fixture(scope="module")
def dataset():
    """
    A synthetic dataset whose coordinates and times are rounded as the
    reference writes them, so that both programs see the same numbers.
    """
    ds = make_synthetic_dataset(
        n_events=16,
        n_stations=20,
        event_radius_km=2.5,
        depth_range_km=(6.0, 10.0),
        seed=21,
    )
    for event in ds.catalog:
        o = event.preferred_origin()
        o.latitude, o.longitude = round(o.latitude, 6), round(o.longitude, 6)
        o.depth = round(o.depth, 1)
        o.time = UTCDateTime(round(o.time.timestamp, 4))
    for sta in ds.inventory[0]:
        for item in (sta, *sta.channels):
            item.latitude, item.longitude = (
                round(sta.latitude, 6),
                round(sta.longitude, 6),
            )
    return ds


def noisy_dts(dataset, noise, seed=0):
    dts = catalog_differential_times(dataset.catalog)
    rng = np.random.default_rng(seed)
    dts["dt"] = (dts["dt"] + rng.normal(0, noise, len(dts))).round(5)
    dts["weight"] = rng.uniform(0.5, 1.0, len(dts)).round(4)
    return dts


#: The reference wrapper takes GrowClust's names in a ``params`` dict; the
#: rewrite takes flat keywords.
FLAT_NAMES = {"irelonorm": "norm", "iseed": "seed"}


def flat(kw):
    """The rewrite's keywords for the reference wrapper's arguments."""
    params = kw.get("params", {})
    out = {k: v for k, v in kw.items() if k != "params"}
    out.update({FLAT_NAMES.get(k, k): v for k, v in params.items()})
    return out


def run_both(dataset, dts, kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = reference(dataset.catalog, dataset.inventory, dts, dataset.model, **kw)
        new = relocate(
            dataset.catalog, dataset.inventory, dts, dataset.model, **flat(kw)
        )
    return ref, new


def summary(event):
    """(cluster, size, pairs, nP, nS, rmsP, rmsS) of a relocated event, else None."""
    if len(event.origins) < 2:
        return None
    m = COMMENT.fullmatch(event.preferred_origin().comments[0].text)
    assert m
    return tuple(int(x) for x in m.groups()[:5]) + tuple(
        float(x) for x in m.groups()[5:]
    )


def assert_same(ref, new, tol=TIGHT):
    n_relocated = 0
    for a, b in zip(ref, new, strict=True):
        sa, sb = summary(a), summary(b)
        assert (sa is None) == (sb is None)
        if sa is None:
            continue
        n_relocated += 1
        assert sa[:5] == sb[:5]
        rms = np.nan_to_num(np.array(sb[5:]), nan=0.0)
        assert np.abs(np.array(sa[5:]) - rms).max() <= 0.0051
        oa, ob = a.preferred_origin(), b.preferred_origin()
        assert np.isfinite([ob.latitude, ob.longitude, ob.depth]).all()
        degrees, metres = tol
        assert abs(oa.latitude - ob.latitude) <= degrees
        assert abs(oa.longitude - ob.longitude) <= 1.4 * degrees  # cos(40)
        assert abs(oa.depth - ob.depth) <= metres
        assert abs(oa.time - ob.time) <= 0.002
    return n_relocated


@pytest.mark.parametrize("case", CASES)
def test_matches_reference(dataset, case):
    kw, noise, tol = CASES[case]
    ref, new = run_both(dataset, noisy_dts(dataset, noise), kw)
    n = assert_same(ref, new, tol)
    assert n >= 8, n


def test_cuts_leave_events_out(dataset):
    """A tight RMS cut splits the catalog in both programs the same way."""
    kw = dict(max_rms=0.02, params={"hshiftmax": 10.0, "vshiftmax": 10.0})
    ref, new = run_both(dataset, noisy_dts(dataset, 0.01, seed=4), kw)
    n = assert_same(ref, new)
    assert 2 <= n < len(dataset.catalog), n


def test_bootstrap_matches_reference_statistically(dataset):
    # The original reseeds on every draw with a nonzero iseed (PORTING.md,
    # deviation 7), which leaves every resample unclustered.
    kw = dict(n_bootstrap=30, params={"hshiftmax": 10.0, "vshiftmax": 10.0, "iseed": 0})
    ref, new = run_both(dataset, noisy_dts(dataset, 0.01, seed=2), kw)
    # The resamples differ (different random numbers), so the solutions are
    # the same but the uncertainties agree only statistically: the medians
    # of each MAD over the events must agree within a factor 1.5 (30
    # resamples give about 25 % sampling error per MAD).
    assert assert_same(ref, new, LOOSE) >= 8
    for name in ("horizontal", "depth", "time"):
        values = []
        for cat in (ref, new):
            out = []
            for e in cat:
                o = e.preferred_origin()
                if len(e.origins) < 2 or o.origin_uncertainty is None:
                    continue
                out.append(
                    {
                        "horizontal": o.origin_uncertainty.horizontal_uncertainty,
                        "depth": o.depth_errors.uncertainty,
                        "time": o.time_errors.uncertainty,
                    }[name]
                )
            assert len(out) >= 8, name
            values.append(np.median(out))
        assert values[0] > 0 and values[1] > 0, name
        assert 1 / 1.5 < values[1] / values[0] < 1.5, (name, values)
