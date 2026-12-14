"""Hypothesis fuzzing of the table converters, Arrow interop, and speed bounds."""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pandas as pd
import pytest
from _timing import best_time
from hypothesis import HealthCheck, Phase, given, settings
from hypothesis import strategies as st
from obspy import UTCDateTime
from obspy.core import event as ev

from aseis.core import schema
from aseis.core import tables as T
from aseis.core import warnings as aw

_text = st.one_of(st.none(), st.just(""), st.text(max_size=8))
_float = st.one_of(st.none(), st.floats(allow_nan=True, allow_infinity=False))
# Mostly times inside the datetime64[ns] range (1677-09-21 to 2262-04-11),
# so the conversions run; sometimes outside it (the event is left out).
_time = st.one_of(
    st.none(),
    st.floats(min_value=-5e9, max_value=5e9, allow_nan=False),
    st.datetimes(
        min_value=dt.datetime(1700, 1, 1), max_value=dt.datetime(2250, 1, 1)
    ).map(pd.Timestamp),
    st.datetimes(min_value=dt.datetime(2300, 1, 1)).map(pd.Timestamp),
)


@st.composite
def pick_frames(draw):
    """Valid pick frames (event ids and times always given) with optional,
    sometimes odd, other columns."""
    n = draw(st.integers(1, 12))
    events = st.sampled_from(["e1", "e2", "e3"])
    cols = {
        "event_id": draw(st.lists(events, min_size=n, max_size=n)),
        "time": draw(st.lists(_time, min_size=n, max_size=n)),
        "station": draw(st.lists(_text, min_size=n, max_size=n)),
        "phase_hint": draw(st.lists(_text, min_size=n, max_size=n)),
        "polarity": draw(
            st.lists(
                st.sampled_from(["positive", "negative", "", None]),
                min_size=n,
                max_size=n,
            )
        ),
        "backazimuth": draw(st.lists(_float, min_size=n, max_size=n)),
        "comments": draw(
            st.lists(st.lists(st.text(max_size=5), max_size=2), min_size=n, max_size=n)
        ),
    }
    keep = draw(st.sets(st.sampled_from(sorted(set(cols) - {"event_id", "time"}))))
    keep |= {"event_id", "time"}
    return pd.DataFrame({k: v for k, v in cols.items() if k in keep})


def _round_trip(frame, output) -> bool:
    """Check one frame; True when it reached the converters with a time."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", aw.AseisWarning)
            t = T.to_tables({"picks": frame})
    except (TypeError, ValueError):
        return False
    _check_round_trip(t, output)
    return bool(t.picks["time"].notna().any())


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(pick_frames(), st.sampled_from(["pydantic", "obspy"]))
def test_fuzz_converters(frame, output):
    _round_trip(frame, output)


_REACHED: list[bool] = []


@settings(
    max_examples=100,
    derandomize=True,
    database=None,
    phases=[Phase.generate],
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(pick_frames(), st.sampled_from(["pydantic", "obspy"]))
def _reach(frame, output):
    _REACHED.append(_round_trip(frame, output))


def test_fuzz_reaches_times():
    """
    Deterministic (derandomized) share of the examples that convert picks
    with at least one time: measured 0.55 of 100; must stay above 0.3.
    """
    _REACHED.clear()
    _reach()
    share = sum(_REACHED) / len(_REACHED)
    assert share > 0.3, share


def _check_round_trip(t, output):
    assert list(t.picks.columns) == list(schema.PICK_SCHEMA)
    back = T.to_tables(T.from_tables(t, output))
    cols = [c for c, k in schema.PICK_SCHEMA.items() if k != "time"]
    pd.testing.assert_frame_equal(
        t.picks[cols].sort_values("resource_id").reset_index(drop=True),
        back.picks[cols].sort_values("resource_id").reset_index(drop=True),
    )
    a = t.picks.sort_values("resource_id")["time"].to_numpy()
    b = back.picks.sort_values("resource_id")["time"].to_numpy()
    assert (np.isnat(a) == np.isnat(b)).all()
    ok = ~np.isnat(a)
    assert np.all(np.abs((a[ok] - b[ok]).astype(np.int64)) <= 500)


def _bench_tables(n_events: int, n_picks: int) -> T.EventTables:
    rng = np.random.default_rng(0)
    eids = np.repeat([f"smi:local/e/{i}" for i in range(n_events)], n_picks)
    picks = pd.DataFrame(
        {
            "event_id": eids,
            "time": np.datetime64("2024-01-01", "ns")
            + rng.integers(0, 10**15, len(eids)).astype("timedelta64[ns]"),
            "network": "XX",
            "station": np.tile([f"S{k:03d}" for k in range(n_picks)], n_events),
            "channel": "HHZ",
            "phase_hint": np.tile(["P", "S"], len(eids) // 2),
            "time_uncertainty": 0.01,
        }
    ).rename(columns={"time_uncertainty": "uncertainty"})
    origins = pd.DataFrame(
        {
            "event_id": [f"smi:local/e/{i}" for i in range(n_events)],
            "time": np.datetime64("2024-01-01", "ns"),
            "latitude": rng.uniform(-10, 10, n_events),
            "longitude": rng.uniform(-10, 10, n_events),
            "depth": 5000.0,
        }
    )
    return T.to_tables({"picks": picks, "origins": origins})


def _unit() -> float:
    """
    The time unit of the speed tests below: building 6400 bare ObsPy
    Picks in a loop (per-object Python work, the cost a regression to
    per-value work would add), measured in the same process so the
    machine's speed and load cancel.
    """

    def bare():
        wid = ev.WaveformStreamID("XX", "S")
        return [ev.Pick(time=UTCDateTime(0), waveform_id=wid) for _ in range(6400)]

    return best_time(bare, rounds=3)


@pytest.mark.parametrize("output", ["pydantic", "obspy"])
def test_speed(output):
    """
    Building and reading 200 events x 32 picks, in units of building 6400
    bare ObsPy Picks (:func:`_unit`): measured build 0.23 (pydantic) and
    0.62 (ObsPy), read 0.07 to 0.08; 0.33, 0.74 and 0.12 under coverage.
    The bounds are about 3 times those, so they catch a regression to
    per-value work, not noise.
    Validation and deep copies are too cheap on these sparse objects for a
    time bound to catch; test_no_validation_or_deepcopy pins them.
    """
    t = _bench_tables(200, 32)
    obj = T.from_tables(t, output)
    assert len(T.to_tables(obj).picks) == 6400
    unit = _unit()
    build = best_time(lambda: T.from_tables(t, output), rounds=3) / unit
    read = best_time(lambda: T.to_tables(obj), rounds=3) / unit
    assert read < 0.4, read
    assert build < (1.0 if output == "pydantic" else 2.5), build


def test_no_validation_or_deepcopy(monkeypatch):
    """
    Building objects from tables, and converting a catalog to the other
    kind, never validates, inits or deep-copies (pydantic's model_copy binds
    its own deepcopy, so that is patched too), on fully populated tables.
    """
    import copy

    import pydantic
    import pydantic.main
    from _rich import rich_catalog
    from obsplus.events import schema as sc
    from obspy.core import event as ev

    def forbidden(*args, **kwargs):
        raise AssertionError("per-object validation or copy")

    rich = rich_catalog(3)
    t = T.to_tables(rich)
    obspy_cat = T.from_tables(t, "obspy")
    obspy_t = T.to_tables(obspy_cat)
    origins = T.new_rows(
        "origins", "p", event_id=t.events["event_id"].iloc[:1], time=[0.0]
    )
    monkeypatch.setattr(copy, "deepcopy", forbidden)
    monkeypatch.setattr(pydantic.main, "deepcopy", forbidden)
    monkeypatch.setattr(pydantic.BaseModel, "__deepcopy__", forbidden, raising=False)
    monkeypatch.setattr(sc._ObsPyModel, "__init__", forbidden)
    monkeypatch.setattr(sc._ObsPyModel, "model_validate", classmethod(forbidden))
    for name in dir(ev):
        cls = getattr(ev, name)
        # (ObsPy's Catalog makes its own empty CreationInfo, once a call.)
        if (
            isinstance(cls, type)
            and hasattr(cls, "_properties")
            and cls is not ev.CreationInfo
        ):
            monkeypatch.setattr(cls, "__init__", forbidden)
    assert len(T.from_tables(t, "pydantic").events) == 3
    assert len(T.from_tables(t, "obspy").events) == 3
    results = {"origins": origins}
    out = T.output_results(rich, t, results, output="obspy")
    assert len(out.events[0].origins) == len(rich.events[0].origins) + 1
    out = T.output_results(obspy_cat, obspy_t, results, output="pydantic")
    assert len(out.events[0].origins) == len(obspy_cat.events[0].origins) + 1


def test_pick_table_speed():
    """
    pick_table on 200 ObsPy events x 32 picks in units of building 6400
    bare ObsPy Picks (:func:`_unit`): measured 0.12 (0.19 under coverage);
    the bound is about 3 times that, so it catches a regression to
    per-value work, not noise.
    """
    from aseis.core.events import pick_table

    cat = T.from_tables(_bench_tables(200, 32), "obspy")
    assert len(pick_table(cat)) == 6400
    cost = best_time(lambda: pick_table(cat), rounds=3) / _unit()
    assert cost < 0.6, cost
