"""The ``aseis._aseis.hypodd`` bindings: zero copy, validation, fuzzing
and thread-count determinism."""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
from collections import Counter

import numpy as np
import pytest
from aseis._aseis import hypodd as _hypodd
from hypodd_helpers import synthetic_arrays
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import aseis.hypodd as hypodd
from aseis.core.velocity import VelocityModel
from aseis.hypodd._catalog import model_columns

PH2DT = dict(min_links=2, min_observations=4, max_distance=200.0)
MODEL = VelocityModel([0.0, 4.0, 15.0], [5.0, 6.0, 6.6], [2.9, 3.5, 3.8])


@pytest.fixture
def arrays():
    return synthetic_arrays()


def ph2dt_run(arrays, **kw):
    inputs, picks, _ = arrays
    return hypodd.ph2dt(inputs.events, inputs.stations, picks, **{**PH2DT, **kw})


def catalog_dt(arrays):
    dt = ph2dt_run(arrays)["dt"]
    return {k: v for k, v in dt.items() if k not in ("pick_1", "pick_2")}


def assert_moved(table: dict):
    """Result arrays are moved from Rust (not copied): numpy does not own
    their data. (Text columns are built as numpy str arrays.)"""
    for key, a in table.items():
        if isinstance(a, np.ndarray) and a.dtype.kind != "U":
            assert a.flags.owndata is False and a.base is not None, key


def test_ph2dt_borrows_inputs_and_moves_outputs(arrays):
    inputs, picks, _ = arrays
    out = ph2dt_run(arrays, _debug_input_addresses=True)
    seen = out["_input_addresses"]
    tables = {"events": inputs.events, "stations": inputs.stations, "picks": picks}
    n = 0
    for table, cols in tables.items():
        for key, a in cols.items():
            assert seen[f"{table}['{key}']"] == _hypodd._data_address(a), (table, key)
            n += 1
    assert len(seen) == n == 17
    for key in ("dt", "outliers"):
        assert_moved(out[key])
    assert_moved({"status": out["status"], "invalid_row": out["invalid_row"]})
    assert len(out["dt"]["weight"]) > 1000


def test_relocate_borrows_inputs_and_moves_outputs(arrays):
    inputs, _, _ = arrays
    ct = catalog_dt(arrays)
    cc = {
        "event_1": ct["event_1"],
        "event_2": ct["event_2"],
        "station": ct["station"],
        "phase": ct["phase"],
        "dt": ct["travel_time_1"] - ct["travel_time_2"],
        "weight": np.full(len(ct["weight"]), 0.8),
        "origin_time_correction": np.zeros(len(ct["weight"])),
    }
    out = hypodd.relocate_arrays(
        inputs.events,
        inputs.stations,
        MODEL,
        catalog_dt=ct,
        cross_dt=cc,
        min_obs_ct=4,
        solver="svd",
        _debug_input_addresses=True,
    )
    seen = out["_input_addresses"]
    n = 0
    for table, cols in (
        ("events", inputs.events),
        ("stations", inputs.stations),
        ("catalog_dt", ct),
        ("cross_dt", cc),
    ):
        for key, a in cols.items():
            assert seen[f"{table}['{key}']"] == _hypodd._data_address(a), (table, key)
            n += 1
    assert len(seen) == n == 26
    for key in ("events", "clusters", "stations", "residuals", "iterations"):
        assert_moved(out[key])
    assert (out["events"]["status"] == 0).all()
    # Strided views are borrowed too.
    strided = {k: np.repeat(v, 2)[::2] for k, v in inputs.events.items()}
    out = hypodd.relocate_arrays(
        strided,
        inputs.stations,
        MODEL,
        catalog_dt=ct,
        min_obs_ct=4,
        _debug_input_addresses=True,
    )
    assert out["_input_addresses"]["events['time']"] == _hypodd._data_address(
        strided["time"]
    )


def test_input_validation(arrays):
    inputs, picks, _ = arrays
    ev, st_ = inputs.events, inputs.stations

    def raises(match, **kw):
        args = dict(events=ev, stations=st_, picks=picks)
        args.update(kw)
        with pytest.raises(ValueError, match=match):
            _hypodd.ph2dt(args["events"], args["stations"], args["picks"])

    raises(
        "needs the column 'time'", events={k: v for k, v in ev.items() if k != "time"}
    )
    raises("int64", events={**ev, "id": ev["id"].astype(np.int32)})
    raises("float64", stations={**st_, "latitude": st_["latitude"].astype(np.float32)})
    rec = np.zeros(len(ev["time"]), dtype=[("a", "i1"), ("t", "f8")])
    raises("ascontiguousarray", events={**ev, "time": rec["t"]})
    raises("time", events={**ev, "time": ev["time"][:-1]})
    raises("out of range", picks={**picks, "event": picks["event"] + 1000})
    with pytest.raises(ValueError, match="must not be negative"):
        _hypodd.ph2dt(ev, st_, picks, max_neighbors=-1)
    with pytest.raises(ValueError, match="finite"):
        _hypodd.ph2dt(ev, st_, picks, max_separation=np.nan)
    top, vp, vs = (np.array(v, dtype=float) for v in ([0.0], [5.0], [3.0]))
    ct = catalog_dt(arrays)
    reloc = _hypodd.relocate
    with pytest.raises(ValueError, match="catalog_dt, cross_dt or both"):
        reloc(ev, st_, top, vp, vs)
    for kw, match in (
        (dict(phases="Q"), "phases"),
        (dict(start="x"), "start"),
        (dict(solver="x"), "solver"),
        (dict(min_obs_ct=-1), "negative"),
        (dict(iterations=np.ones((1, 9))), r"\(n, 10\)"),
        (dict(iterations=np.ones((0, 10))), r"\(n, 10\)"),
        (dict(iterations=np.full((1, 10), 0.5)), "whole number"),
        (dict(iterations=np.full((2, 10), 6e4)), "at most"),
        (dict(iterations=np.zeros((1, 10))), "at least one iteration"),
        (dict(max_distance=np.inf), "finite"),
    ):
        with pytest.raises(ValueError, match=match):
            reloc(ev, st_, top, vp, vs, catalog_dt=ct, **kw)
    with pytest.raises(ValueError, match="velocities"):
        reloc(ev, st_, top, vp, -vs, catalog_dt=ct)
    with pytest.raises(ValueError, match="increasing"):
        reloc(ev, st_, np.array([0.0, 0.0]), np.ones(2), np.ones(2), catalog_dt=ct)
    with pytest.raises(ValueError, match="needs the column"):
        reloc(ev, st_, top, vp, vs, cross_dt={"dt": np.zeros(1)})
    with pytest.raises(ValueError, match="same length"):
        _hypodd.travel_times(
            top, vp, vs, np.zeros(2, dtype=np.int64), *[np.zeros(1)] * 6
        )
    with pytest.raises(ValueError, match="1-D float64 or int64"):
        _hypodd._data_address(np.zeros(2, dtype=np.float32))


def test_invalid_values_fail_single_events(arrays):
    inputs, picks, _ = arrays
    ev = {k: v.copy() for k, v in inputs.events.items()}
    ev["latitude"][3] = np.nan
    out = hypodd.ph2dt(ev, inputs.stations, picks, **PH2DT)
    assert out["status"][3] == 2 and (np.delete(out["status"], 3) == 0).all()
    bad = {k: v.copy() for k, v in picks.items()}
    bad["time"][5] = np.inf
    out = hypodd.ph2dt(inputs.events, inputs.stations, bad, **PH2DT)
    row = int(bad["event"][5])
    assert out["status"][row] == 3 and out["invalid_row"][row] == 5
    ct = catalog_dt(arrays)
    ct["travel_time_1"] = ct["travel_time_1"].copy()
    ct["travel_time_1"][0] = np.nan
    r = hypodd.relocate_arrays(
        inputs.events, inputs.stations, MODEL, catalog_dt=ct, min_obs_ct=4
    )
    status = r["events"]["status"]
    first = (int(ct["event_1"][0]), int(ct["event_2"][0]))
    assert status[first[0]] == 3 and status[first[1]] == 3
    assert r["events"]["invalid_row"][first[0]] == 0
    assert np.isnan(r["events"]["latitude"][first[0]])
    assert (np.delete(status, first) == 0).all()


def finite_or_nan(x):
    return st.one_of(x, st.just(np.nan), st.just(np.inf))


@st.composite
def ph2dt_inputs(draw):
    """Valid small inputs with occasional bad values or parameters."""
    n_ev = draw(st.integers(0, 8))
    n_st = draw(st.integers(0, 6))
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    events = {
        "id": np.arange(1, n_ev + 1, dtype=np.int64),
        "time": rng.uniform(0, 1e9, n_ev),
        "latitude": 40 + rng.normal(0, 0.03, n_ev),
        "longitude": -120 + rng.normal(0, 0.03, n_ev),
        "depth": rng.uniform(0, 15, n_ev),
    }
    stations = {
        "latitude": 40 + rng.normal(0, 0.3, n_st),
        "longitude": -120 + rng.normal(0, 0.3, n_st),
        "elevation": rng.uniform(0, 2000, n_st),
    }
    # Most event, station and phase combinations, with travel times of
    # about 6 and 3.5 km/s plus noise, in random order.
    ev, sta, ph = (
        a.ravel() for a in np.meshgrid(np.arange(n_ev), np.arange(n_st), [0, 1])
    )
    keep = rng.uniform(size=len(ev)) < draw(st.floats(0.0, 1.0))
    order = rng.permutation(int(keep.sum()))
    ev, sta, ph = ev[keep][order], sta[keep][order], ph[keep][order]
    dist = np.hypot(
        (events["latitude"][ev] - stations["latitude"][sta]) * 111.0,
        (events["longitude"][ev] - stations["longitude"][sta]) * 85.0,
    )
    picks = {
        "event": ev.astype(np.int64),
        "station": sta.astype(np.int64),
        "time": np.hypot(dist, events["depth"][ev]) / np.where(ph == 0, 6.0, 3.5)
        + rng.normal(0, 0.05, len(ev)),
        "weight": rng.uniform(-0.2, 1, len(ev)),
        "phase": ph.astype(np.int64),
    }
    n_pk = len(ev)
    perturb = draw(st.sampled_from(["none"] * 4 + ["value", "index", "phase", "param"]))
    if perturb == "value" and n_ev:
        events[draw(st.sampled_from(["latitude", "depth", "time"]))][0] = draw(
            finite_or_nan(st.floats(-1e300, 1e300))
        )
    elif perturb == "index" and n_pk:
        picks["event"][0] = draw(st.integers(-5, 20))
    elif perturb == "phase" and n_pk:
        picks["phase"][0] = draw(st.integers(-2, 3))
    params = dict(
        min_links=draw(st.integers(0, 4)),
        min_observations=draw(st.integers(0, 6)),
        max_observations=draw(st.integers(0, 10)),
    )
    if perturb == "param":
        params["max_separation"] = draw(finite_or_nan(st.floats(-10, 1e6)))
    return events, stations, picks, params


def ph2dt_and_relocate(case) -> str:
    """Run ph2dt on a case and relocate with its output; the outcome. Only
    ValueError may be raised."""
    events, stations, picks, params = case
    try:
        out = hypodd.ph2dt(events, stations, picks, **params)
    except ValueError:
        return "ph2dt error"
    assert len(out["status"]) == len(events["id"])
    dt = {k: v for k, v in out["dt"].items() if k not in ("pick_1", "pick_2")}
    try:
        r = hypodd.relocate_arrays(
            events,
            stations,
            MODEL,
            catalog_dt=dt,
            min_obs_ct=1,
            iterations=[[2, -9, -9, -9, -9, 1, 0.5, -9, -9, 5]],
        )
    except ValueError:
        return "relocate error"
    assert len(r["events"]["status"]) == len(events["id"])
    return "relocated" if (r["events"]["status"] == 0).any() else "relocate ok"


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(ph2dt_inputs())
def test_fuzz_ph2dt_and_relocate(case):
    ph2dt_and_relocate(case)


def test_fuzzing_reaches_the_success_paths():
    """The strategy (derandomized: the same 150 cases every run) mostly
    produces valid inputs, and some relocate events. Measured: 116 of 150
    pass ph2dt and 16 relocate events."""
    outcomes = Counter()

    @settings(
        max_examples=150,
        deadline=None,
        derandomize=True,
        database=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    @given(ph2dt_inputs())
    def run(case):
        outcomes[ph2dt_and_relocate(case)] += 1

    run()
    assert sum(outcomes.values()) == 150, outcomes
    assert outcomes["ph2dt error"] <= 40, outcomes
    assert outcomes["relocated"] >= 12, outcomes


#: Ways :func:`relocate_inputs` breaks a valid table.
PERTURBATIONS = (
    "none",
    "empty",
    "nan time",
    "inf weight",
    "event index",
    "station index",
    "phase",
    "length",
    "nan event",
    "unknown otc",
    "parameter",
)


@st.composite
def relocate_inputs(draw):
    """Arbitrary event, station and differential time tables for the
    relocate binding: valid ones with exact data for a few events, broken
    in one way (:data:`PERTURBATIONS`)."""
    perturb = draw(st.sampled_from(PERTURBATIONS))
    empty = draw(st.sampled_from(["events", "stations", "rows"]))
    n_ev = 0 if perturb == "empty" and empty == "events" else draw(st.integers(2, 7))
    n_st = 0 if perturb == "empty" and empty == "stations" else draw(st.integers(1, 6))
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    events = {
        "id": np.arange(1, n_ev + 1, dtype=np.int64),
        "time": rng.uniform(0, 1e9, n_ev),
        "latitude": 40 + rng.normal(0, 0.02, n_ev),
        "longitude": -120 + rng.normal(0, 0.02, n_ev),
        "depth": rng.uniform(2, 12, n_ev),
    }
    stations = {
        "latitude": 40 + rng.normal(0, 0.3, n_st),
        "longitude": -120 + rng.normal(0, 0.3, n_st),
        "elevation": rng.uniform(0, 2000, n_st),
    }
    n = 0 if perturb == "empty" and empty != "stations" else draw(st.integers(1, 80))
    e1 = rng.integers(0, max(n_ev, 1), n)
    e2 = (e1 + rng.integers(1, max(n_ev, 2), n)) % max(n_ev, 1)
    table = {
        "event_1": e1.astype(np.int64),
        "event_2": e2.astype(np.int64),
        "station": rng.integers(0, max(n_st, 1), n).astype(np.int64),
        "phase": rng.integers(0, 2, n).astype(np.int64),
        "weight": rng.uniform(0.1, 1, n),
    }
    tt = rng.uniform(1, 10, n)
    kind = draw(st.sampled_from(["ct", "cc", "both"]))
    ct = {**table, "travel_time_1": tt, "travel_time_2": tt - rng.normal(0, 0.1, n)}
    cc = {**table, "dt": rng.normal(0, 0.1, n), "origin_time_correction": np.zeros(n)}
    target = ct if kind != "cc" else cc
    params = {}
    if perturb == "nan time":
        key = "travel_time_1" if target is ct else "dt"
        target[key][0] = draw(st.sampled_from([np.nan, np.inf, -np.inf]))
    elif perturb == "inf weight":
        target["weight"][0] = draw(st.sampled_from([np.nan, np.inf]))
    elif perturb == "event index":
        target["event_1"][0] = draw(st.sampled_from([-1, n_ev, 2**40]))
    elif perturb == "station index":
        target["station"][0] = draw(st.sampled_from([-3, n_st]))
    elif perturb == "phase":
        target["phase"][0] = draw(st.integers(2, 5))
    elif perturb == "length":
        target["weight"] = np.append(target["weight"], 1.0)
    elif perturb == "nan event":
        events["latitude"][0] = draw(st.sampled_from([np.nan, 200.0]))
    elif perturb == "unknown otc":
        cc["origin_time_correction"][0] = np.nan
    elif perturb == "parameter":
        params = draw(
            st.sampled_from(
                [
                    dict(max_distance=np.nan),
                    dict(min_obs_ct=-1),
                    dict(phases="X"),
                    dict(iterations=np.full((1, 10), 1.5)),
                ]
            )
        )
    data = {
        "catalog_dt": ct if kind != "cc" else None,
        "cross_dt": cc if kind != "ct" else None,
    }
    return events, stations, data, params, perturb


def relocate_outcome(case) -> str:
    """Relocate a case; the outcome. Only ValueError may be raised."""
    events, stations, data, params, perturb = case
    top, vp, vs = model_columns(MODEL)
    kw = dict(
        min_obs_ct=1,
        min_obs_cc=1,
        iterations=np.array([[2, 1, 0.5, -9, -9, 1, 0.5, -9, -9, 5]], dtype=float),
    )
    try:
        r = _hypodd.relocate(events, stations, top, vp, vs, **data, **(kw | params))
    except ValueError:
        return f"{perturb}: error"
    assert len(r["events"]["status"]) == len(events["id"])
    assert np.isin(r["events"]["status"], list(hypodd.EVENT_STATUS)).all()
    ok = r["events"]["status"] == 0
    assert np.isfinite(r["events"]["latitude"][ok]).all()
    return f"{perturb}: relocated" if ok.any() else f"{perturb}: ok"


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(relocate_inputs())
def test_fuzz_relocate(case):
    relocate_outcome(case)


def test_relocate_fuzzing_reaches_validation_and_success():
    """Derandomized (the same 300 cases every run): every perturbation is
    reached, the invalid indices, phase codes, lengths and parameters are
    errors, the bad values fail only their events, and clean tables
    relocate. Measured: at least 6 errors per invalid kind, 54 of 58
    clean tables relocate."""
    outcomes = Counter()

    @settings(
        max_examples=300,
        deadline=None,
        derandomize=True,
        database=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    @given(relocate_inputs())
    def run(case):
        outcomes[relocate_outcome(case)] += 1

    run()
    assert sum(outcomes.values()) == 300, outcomes
    for p in ("event index", "station index", "phase", "length", "parameter"):
        assert outcomes[f"{p}: error"] >= 5, (p, outcomes)
        assert outcomes[f"{p}: relocated"] + outcomes[f"{p}: ok"] == 0, (p, outcomes)
    for p in ("nan time", "inf weight", "nan event", "unknown otc"):
        assert outcomes[f"{p}: error"] == 0, (p, outcomes)
        assert outcomes[f"{p}: relocated"] + outcomes[f"{p}: ok"] >= 5, (p, outcomes)
    assert outcomes["none: relocated"] >= 40 and outcomes["none: error"] == 0, outcomes
    # Empty events or rows run; no stations leave the station rows invalid.
    assert outcomes["empty: ok"] >= 5 and outcomes["empty: error"] >= 5, outcomes


def test_broadcast_tables_are_bounded():
    """Tables made with ``np.broadcast_to`` describe 2**32 rows in a few
    bytes; their length is checked before anything is allocated."""
    n = 2**32
    f = np.broadcast_to(np.zeros(1), n)
    i = np.broadcast_to(np.zeros(1, dtype=np.int64), n)
    big_events = {"id": i, "time": f, "latitude": f, "longitude": f, "depth": f}
    events = {k: np.zeros(1, dtype=v.dtype) for k, v in big_events.items()}
    stations = {k: np.zeros(1) for k in ("latitude", "longitude", "elevation")}
    big_stations = {k: f for k in stations}
    no_picks = {
        k: np.zeros(0, dtype=t)
        for k, t in (
            ("event", np.int64),
            ("station", np.int64),
            ("time", float),
            ("weight", float),
            ("phase", np.int64),
        )
    }
    big_picks = {k: (i if v.dtype == np.int64 else f) for k, v in no_picks.items()}
    limit = "size limit exceeded"
    for args in (
        (big_events, stations, no_picks),
        (events, big_stations, no_picks),
        (events, stations, big_picks),
    ):
        with pytest.raises(ValueError, match=limit):
            _hypodd.ph2dt(*args)
    top, vp, vs = model_columns(MODEL)
    ct = {
        k: i if k in ("event_1", "event_2", "station", "phase") else f
        for k in ("event_1", "event_2", "station", "phase", "travel_time_1")
    } | {"travel_time_2": f, "weight": f}
    cc = {k: v for k, v in ct.items() if not k.startswith("travel")} | {"dt": f}
    for evs, data in (
        (big_events, {"cross_dt": {k: v[:0] for k, v in cc.items()}}),
        (events, {"catalog_dt": ct}),
        (events, {"cross_dt": cc}),
    ):
        with pytest.raises(ValueError, match=limit):
            _hypodd.relocate(evs, stations, top, vp, vs, **data)
    with pytest.raises(ValueError, match="event_ids has"):
        _hypodd.relocate(events, stations, top, vp, vs, cross_dt=cc, event_ids=i)
    with pytest.raises(ValueError, match="rays exceed"):
        hypodd.travel_times(MODEL, "P", f, 0.0, 1.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="rays exceed"):
        _hypodd.travel_times(top, vp, vs, i, f, f, f, f, f, f)


@settings(max_examples=100, deadline=None)
@given(
    st.lists(finite_or_nan(st.floats(-1e6, 1e6)), min_size=6, max_size=6),
    st.integers(-1, 2),
    st.lists(st.one_of(st.floats(-5, 50), st.just(np.nan)), min_size=1, max_size=4),
)
def test_fuzz_travel_times(coords, phase, tops):
    top = np.array(tops)
    try:
        r = _hypodd.travel_times(
            top,
            np.full(len(top), 6.0),
            np.full(len(top), 3.5),
            np.array([phase], dtype=np.int64),
            *[np.array([c]) for c in coords],
        )
    except ValueError:
        return
    assert np.isfinite(r["time"]).all() and (r["time"] >= 0).all()
    assert 0 <= r["takeoff"][0] <= 180


SCRIPT = """
import pickle, sys
sys.path.insert(0, {here!r})
import numpy as np
from aseis.hypodd._catalog import catalog_picks, collect, event_frame, pick_frame
from aseis.testing import make_synthetic_dataset
import aseis.hypodd as hypodd
d = make_synthetic_dataset(n_events=16, pick_noise=0.01, seed=5)
inputs = collect(event_frame(d.catalog), d.inventory, d.model)
picks, _, _ = catalog_picks(pick_frame(d.catalog, None), inputs, 0.05)
p = hypodd.ph2dt(inputs.events, inputs.stations, picks, min_links=2,
                 min_observations=4, max_distance=200.0)
ct = {{k: v for k, v in p["dt"].items() if k not in ("pick_1", "pick_2")}}
out = []
for solver in ("svd", "lsqr"):
    r = hypodd.relocate_arrays(inputs.events, inputs.stations, d.model, catalog_dt=ct,
                               min_obs_ct=4, solver=solver, lsqr_errors=True)
    out.append(r["events"])
out.append(p["dt"])
sys.stdout.buffer.write(pickle.dumps(out))
"""


def test_thread_count_does_not_change_results():
    here = os.path.dirname(os.path.abspath(__file__))
    results = []
    for threads in ("1", "4"):
        env = dict(os.environ, RAYON_NUM_THREADS=threads)
        proc = subprocess.run(
            [sys.executable, "-c", SCRIPT.format(here=here)],
            env=env,
            capture_output=True,
            check=True,
        )
        results.append(pickle.loads(proc.stdout))
    for one, four in zip(*results, strict=True):
        assert one.keys() == four.keys()
        for key in one:
            np.testing.assert_array_equal(one[key], four[key], err_msg=key)
    assert (results[0][0]["status"] == 0).sum() == 16
    assert len(results[0][2]["weight"]) > 1000
