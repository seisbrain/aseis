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


# Pick order. Hypoinverse reads each event's phases in file order, and
# three of its rules depend on that order: the reference minute of the
# six-minute window (the first pick), the trial station when the earliest
# weighted P times tie (the last of them), and the channel whose elevation
# a site's trial datum takes when distances tie (the first). The port
# passes each event's picks in catalog order, so it follows the same order
# the way the original does on the same file (codex review, 2026-12-14).


@pytest.fixture(scope="module")
def one_event():
    return make_synthetic_dataset(n_events=1, seed=5, pick_noise=0.03)


def solution(cat):
    """(latitude, longitude, depth in km, model depth comment) or None."""
    o = cat[0].preferred_origin()
    if not o.method_id or not str(o.method_id).endswith("hypoinverse"):
        return None
    return o.latitude, o.longitude, o.depth / 1e3, o.comments[0].text


def assert_close(ours, theirs, model_depth=True):
    assert (ours is None) == (theirs is None), (ours, theirs)
    if ours is None:
        return
    dist = gps2dist_azimuth(ours[0], ours[1], theirs[0], theirs[1])[0] / 1e3
    assert dist <= TOLERANCE["horizontal"], (ours, theirs)
    if model_depth:  # "Hypoinverse model depth <z> km, ..."
        assert ours[3].split(",")[0] == theirs[3].split(",")[0], (ours, theirs)


def located_both(cat, dataset, stations=None, **kw):
    stations = dataset.inventory if stations is None else stations
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours = locate(cat, stations, dataset.model, **kw.get("port", {}), **kw["both"])
        theirs = reference(
            cat, stations, dataset.model, **kw.get("ref", {}), **kw["both"]
        )
    return solution(ours), solution(theirs)


@requires_reference("hyp2000")
def test_reference_minute_is_the_first_picks(one_event):
    # S000's picks 900 s late: listed last, the window anchored on the
    # first pick leaves them out and the event is located; listed first,
    # they anchor the window and every other pick is left out.
    results = []
    for late_first in (False, True):
        cat = one_event.catalog.copy()
        picks = cat[0].picks
        late = [p for p in picks if p.waveform_id.station_code == "S000"]
        for p in late:
            p.time += 900
        rest = [p for p in picks if p not in late]
        cat[0].picks = late + rest if late_first else rest + late
        ours, theirs = located_both(cat, one_event, both=dict(use_catalog_trial=False))
        assert_close(ours, theirs, model_depth=False)
        results.append(ours)
    assert results[0] is not None and results[1] is None


@requires_reference("hyp2000")
def test_trial_station_is_the_last_of_equal_earliest_p(one_event):
    # S013 and S014 have the same, earliest, P time: the trial starts below
    # the one listed last. Without iterations the location is the trial's.
    results = []
    for s014_first in (True, False):
        cat = one_event.catalog.copy()
        picks = cat[0].picks
        p = {x.waveform_id.station_code: x for x in picks if x.phase_hint == "P"}
        p["S014"].time = p["S013"].time
        pair = [p["S014"], p["S013"]] if s014_first else [p["S013"], p["S014"]]
        cat[0].picks = pair + [x for x in picks if x not in pair]
        ours, theirs = located_both(
            cat,
            one_event,
            both=dict(use_catalog_trial=False),
            port=dict(max_iterations=0),
            ref=dict(commands=["CON 0 0.04 0.001"]),
        )
        assert_close(ours, theirs, model_depth=False)
        assert abs(ours[2] - theirs[2]) <= TOLERANCE["depth"]
        results.append(ours)
    moved = gps2dist_azimuth(*results[0][:2], *results[1][:2])[0] / 1e3
    assert moved > 0.3, moved


@requires_reference("hyp2000")
def test_datum_channel_is_the_first_listed_of_a_site(one_event):
    # Each site's HHZ at 300 m and HHE at 1300 m, at the same distance: the
    # trial datum (which turns the catalog depth into the fixed model depth)
    # takes the channel listed first, P on HHZ or S on HHE. (The final
    # datum differs from the original's, which counts every channel:
    # PORTING.md, "Depth datum is not rounded and counts sites once".)
    rows = [
        dict(
            network=net.code,
            station=sta.code,
            location="",
            channel=cha.code,
            latitude=sta.latitude,
            longitude=sta.longitude,
            elevation=300.0 if cha.code == "HHZ" else 1300.0,
        )
        for net in one_event.inventory
        for sta in net
        for cha in sta
    ]
    stations = pd.DataFrame(rows)
    depths = []
    for s_first in (False, True):
        cat = one_event.catalog.copy()
        picks = cat[0].picks
        if s_first:
            cat[0].picks = [p for p in picks if p.phase_hint == "S"] + [
                p for p in picks if p.phase_hint == "P"
            ]
        ours, theirs = located_both(cat, one_event, stations, both=dict(fix_depth=True))
        assert_close(ours, theirs)
        depths.append(ours[3].split(",")[0])
    assert depths == [
        "Hypoinverse model depth 14.62 km",
        "Hypoinverse model depth 15.62 km",
    ]


@requires_reference("hyp2000")
def test_reference_arrivals_keep_the_catalog_order(one_event):
    # hyp2000 writes its phase lines in its own order; the wrapper's
    # arrivals follow the catalog's picks, as the port's do.
    cat = one_event.catalog.copy()
    cat[0].picks.reverse()
    out = reference(cat, one_event.inventory, one_event.model)
    arrivals = [str(a.pick_id) for a in out[0].preferred_origin().arrivals]
    listed = [str(p.resource_id) for p in cat[0].picks]
    assert len(arrivals) == len(listed)
    assert arrivals == listed
