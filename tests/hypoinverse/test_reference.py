"""The rewrite against the original Hypoinverse (``aseis.reference.hypoinverse``).

Both run on the same catalogs through their ObsPy-level APIs. The
reference wrapper writes picks rounded to 0.01 s and reads results from
the archive file (0.01 s, 0.01 minute, 0.01 km, integer degrees), and the
original truncates calculated times to 0.01 s, so the tolerances below are
a few archive units. Near a crossover distance the direct ray and the head
wave arrive within the original's 0.02 km ray tolerance of each other and
either program may pick either branch ("branch flips": takeoff angles on
opposite sides of 90 degrees with equal residuals); they are counted and
bounded instead of compared.
"""

from __future__ import annotations

import math
import warnings

import pandas as pd
import pytest
from conftest import requires_reference
from obspy.geodetics import gps2dist_azimuth

from aseis.hypoinverse import locate
from aseis.reference.hypoinverse import locate as reference
from aseis.testing import make_synthetic_dataset

TOLERANCE = dict(
    horizontal=0.05,  # km
    depth=0.1,  # km
    time=0.015,  # s
    rms=0.011,  # s: archive precision 0.01 s plus truncated times
    gap=2.0,  # degrees: integer azimuths in the original
    error=0.03,  # km, plus 5 % of the size: errors scale with the RMS
    residual=0.025,  # s
    weight=0.01,
    distance=0.1,  # km
    azimuth=1.5,  # degrees: integer in the archive
    takeoff=2.0,  # degrees: integer in the archive
)


@pytest.fixture(scope="module", params=[0.0, 0.05], ids=["exact", "noisy"])
def dataset(request):
    return make_synthetic_dataset(
        n_events=12,
        n_stations=20,
        station_radius_km=60.0,
        pick_noise=request.param,
        seed=7,
    )


def compare(ours, theirs, tol):
    """Maximum differences per quantity; asserts the matched counts."""
    worst = dict.fromkeys(tol, 0.0)
    flips = compared = 0

    def check(key, value):
        assert math.isfinite(value), key
        worst[key] = max(worst[key], value)

    for a, b in zip(ours, theirs, strict=True):
        o, r = a.preferred_origin(), b.preferred_origin()
        assert o is not None and r is not None
        assert o.method_id.id.endswith("hypoinverse")
        dist = gps2dist_azimuth(o.latitude, o.longitude, r.latitude, r.longitude)[0]
        check("horizontal", dist / 1e3)
        check("depth", abs(o.depth - r.depth) / 1e3)
        check("time", abs(o.time - r.time))
        check("rms", abs(o.quality.standard_error - r.quality.standard_error))
        check("gap", abs(o.quality.azimuthal_gap - r.quality.azimuthal_gap))
        erh = (
            o.origin_uncertainty.horizontal_uncertainty,
            r.origin_uncertainty.horizontal_uncertainty,
        )
        erz = (o.depth_errors.uncertainty, r.depth_errors.uncertainty)
        for x, y in (erh, erz):
            check("error", max(abs(x - y) / 1e3 - 0.05 * y / 1e3, 0.0))
        mine = {str(x.pick_id): x for x in o.arrivals}
        assert len(mine) == len(r.arrivals)
        for y in r.arrivals:
            x = mine[str(y.pick_id)]
            compared += 1
            assert x.phase == y.phase
            assert y.time_residual is not None
            check("residual", abs(x.time_residual - y.time_residual))
            check("weight", abs(x.time_weight - y.time_weight))
            check("distance", abs(x.distance - y.distance) * 111.19)
            check("azimuth", abs((x.azimuth - y.azimuth + 180) % 360 - 180))
            dt = abs(x.takeoff_angle - y.takeoff_angle)
            straddle = (x.takeoff_angle - 90) * (y.takeoff_angle - 90) < 0
            if (
                dt > tol["takeoff"]
                and straddle
                and abs(x.time_residual - y.time_residual) < 0.02
            ):
                flips += 1
            else:
                check("takeoff", dt)
    return worst, flips, compared


def elevated(dataset, elevation: float) -> pd.DataFrame:
    """The dataset's channels at ``elevation`` (m)."""
    rows = [
        dict(
            network=net.code,
            station=sta.code,
            location="",
            channel=cha.code,
            latitude=sta.latitude,
            longitude=sta.longitude,
            elevation=elevation,
        )
        for net in dataset.inventory
        for sta in net
        for cha in sta
    ]
    return pd.DataFrame(rows)


#: Catalog settings of the compared runs, with the station elevation (m).
CASES = {
    "catalog_trial": ({}, 0.0),
    "no_catalog_trial": ({"use_catalog_trial": False}, 0.0),
    # Catalog depths below sea level become trial model depths with the
    # datum (stations at 400 m); the reference writes the trials to the
    # terminators so that the original holds them fixed.
    "fixed_catalog_depth": ({"fix_depth": True}, 400.0),
}

_RUNS: dict = {}


@pytest.fixture(scope="module")
def oracle():
    """The original's results, run once per dataset and case."""

    def run(dataset, case):
        key = (id(dataset), case)
        if key not in _RUNS:
            options, elevation = CASES[case]
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                _RUNS[key] = reference(
                    dataset.catalog,
                    elevated(dataset, elevation),
                    dataset.model,
                    **options,
                )
        return _RUNS[key]

    return run


@requires_reference("hyp2000")
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("legacy", [False, True], ids=["default", "legacy"])
def test_matches_reference(dataset, oracle, case, legacy):
    options, elevation = CASES[case]
    theirs = oracle(dataset, case)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ours = locate(
            dataset.catalog,
            elevated(dataset, elevation),
            dataset.model,
            legacy_hypoinverse141=legacy,
            **options,
        )
    # Legacy mode has the original's integer azimuths (gap as in PORTING.md).
    tol = dict(TOLERANCE, gap=1.0) if legacy else dict(TOLERANCE)
    if options.get("fix_depth"):
        # Catalog depths are 2 km off the truth: residuals are large and
        # weights lie on the residual taper, where 0.01 s of residual moves
        # a weight by up to 0.05 (as tests/differential.rs fixed cases).
        tol["weight"] = 0.12
    worst, flips, compared = compare(ours, theirs, tol)
    assert compared == 12 * 40
    bad = {k: v for k, v in worst.items() if v > tol[k]}
    assert not bad, (bad, worst)
    assert flips <= 0.02 * compared, flips
    if options.get("fix_depth"):
        for event, a, b in zip(dataset.catalog, ours, theirs, strict=True):
            depth = event.preferred_origin().depth
            for out in (a, b):
                origin = out.preferred_origin()
                assert origin.depth == pytest.approx(depth, abs=10.0)
                assert "Hypoinverse remark: -" in [c.text for c in origin.comments]
