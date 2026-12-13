"""Shared data of the HypoDD tests (cached; the test modules wrap them in
fixtures)."""

from __future__ import annotations

import os
from functools import cache

import numpy as np
import pytest

from aseis.hypodd._catalog import catalog_picks, collect, event_frame, pick_frame
from aseis.testing import make_synthetic_dataset

#: Marks tests that take minutes; they run with ``ASEIS_SLOW_TESTS=1``.
slow = pytest.mark.skipif(
    os.environ.get("ASEIS_SLOW_TESTS", "") in ("", "0"),
    reason="slow test (set ASEIS_SLOW_TESTS=1)",
)

#: ph2dt and hypoDD parameters for the small synthetic catalogs.
SMALL = dict(min_links=2, min_observations=4, min_obs_ct=4, max_distance=200.0)


def relative(catalog, truth):
    """Horizontal (m) and vertical (m) errors of the preferred origins
    relative to the truth, with the mean error removed (double-difference
    locations are relative)."""
    lat0 = np.radians(truth["latitude"].mean())
    rows = []
    for event, (_, t) in zip(catalog, truth.iterrows(), strict=True):
        o = event.preferred_origin()
        rows.append(
            (
                (o.longitude - t.longitude) * 111195.0 * np.cos(lat0),
                (o.latitude - t.latitude) * 111195.0,
                o.depth - t.depth_km * 1000.0,
            )
        )
    d = np.array(rows)
    assert np.isfinite(d).all()
    d -= d.mean(axis=0)
    return np.hypot(d[:, 0], d[:, 1]), d[:, 2]


@cache
def exact_dataset():
    """Twelve events with exact picks."""
    return make_synthetic_dataset(n_events=12, seed=3)


@cache
def noisy_dataset():
    """Twelve events with 10 ms pick noise."""
    return make_synthetic_dataset(n_events=12, pick_noise=0.01, seed=3)


@cache
def synthetic_arrays():
    """Event, station and pick columns of :func:`exact_dataset`."""
    dataset = exact_dataset()
    inputs = collect(event_frame(dataset.catalog), dataset.inventory, dataset.model)
    picks, pick_ids, unknown = catalog_picks(
        pick_frame(dataset.catalog, None), inputs, 0.05
    )
    assert not unknown
    return inputs, picks, pick_ids
