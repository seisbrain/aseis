"""
Catalogs on the shared event tables (:mod:`aseis.core.tables`): the
deliberate changes of the migration onto the shared core (PORTING.md,
"Migration onto the shared core"), each against the result on a clean
catalog.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from obspy import UTCDateTime
from obspy.core.event import Origin, ResourceIdentifier

from aseis.core import warnings as aw
from aseis.growclust import (
    catalog_differential_times,
    events_table,
    relocate,
    relocate_tables,
)
from aseis.testing import make_synthetic_dataset

SHIFTS = {"hshiftmax": 10.0, "vshiftmax": 10.0}


@pytest.fixture(scope="module")
def dataset():
    return make_synthetic_dataset(
        n_events=12, event_radius_km=2.0, depth_range_km=(8.0, 10.0), seed=5
    )


@pytest.fixture(scope="module")
def dts(dataset):
    d = catalog_differential_times(dataset.catalog)
    rng = np.random.default_rng(4)
    d["dt"] += rng.normal(0, 0.004, len(d))
    d["cc"] = rng.uniform(0.5, 1.0, len(d)).round(4)
    return d


@pytest.fixture(scope="module")
def clean(dataset, dts):
    return run(dataset.catalog, dataset, dts)


def run(cat, dataset, dts, **kw):
    """The new preferred origins (None for an event that keeps its own) as
    (time ns, latitude, longitude, depth) and the binding results."""
    out, res = relocate(
        cat, dataset.inventory, dts, dataset.model, return_results=True, **SHIFTS, **kw
    )
    rows = []
    for e in out:
        o = e.preferred_origin()
        new = o is not None and o.method_id is not None
        rows.append((o.time.ns, o.latitude, o.longitude, o.depth) if new else None)
    return rows, res


def test_reference_origin_is_the_events_own(dataset, dts, clean):
    """An event whose preferred id names another event's origin starts
    from its own last origin (ObsPy's ``preferred_origin`` follows the id
    to the other event's origin, which the port used before)."""
    cat = dataset.catalog.copy()
    cat[1].preferred_origin_id = cat[2].origins[0].resource_id
    ev = events_table(cat)
    own = cat[1].origins[-1]
    assert (ev["latitude"][1], ev["depth"][1]) == (own.latitude, own.depth)
    rows, _ = run(cat, dataset, dts)
    assert rows == clean[0]
    # An extra older origin with another location is not used either.
    cat = dataset.catalog.copy()
    extra = Origin(time=cat[0].origins[0].time, latitude=1.0, longitude=1.0)
    cat[0].origins.insert(0, extra)
    assert run(cat, dataset, dts)[0] == clean[0]


def test_events_without_ids_and_repeated_events(dataset):
    """Events without a resource id get one from their content and repeated
    events ``x#2``, as the differential times name them (before: a
    ``ValueError`` "event_id values must be unique")."""
    cat = dataset.catalog.copy()
    cat[0].resource_id = None
    cat[1].resource_id = None
    cat.append(cat[2].copy())
    dts = catalog_differential_times(cat)
    ids = events_table(cat)["event_id"]
    assert ids.is_unique and ids[12] == f"{cat[2].resource_id}#2"
    assert {*dts["event_id_1"], *dts["event_id_2"]} <= set(ids)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = relocate(cat, dataset.inventory, dts, dataset.model, **SHIFTS)
    assert all(len(e.origins) == 2 for e in out)
    # Id-less output events carry the tables' ids, a repeated event keeps its
    # own; the input is not changed.
    assert [str(e.resource_id) for e in out[:12]] == list(ids[:12])
    assert out[12].resource_id == cat[2].resource_id
    assert cat[0].resource_id is None


def test_unreadable_reference_origin_leaves_the_event(dataset, dts):
    """A reference origin time outside datetime64[ns] leaves its event out
    with the shared ``EventSkippedWarning`` and unchanged (before: pandas'
    ``OutOfBoundsDatetime``); an unused origin or pick out of range is
    dropped with ``TimeOutOfRangeWarning`` and changes nothing."""
    cat = dataset.catalog.copy()
    cat[1].origins[-1].time = UTCDateTime(1500, 1, 1)
    with pytest.warns(aw.EventSkippedWarning, match="1 event"):
        out = relocate(cat, dataset.inventory, dts, dataset.model, **SHIFTS)
    assert len(out[1].origins) == 1 and out[1].origins[0].time.year == 1500
    assert all(len(e.origins) == 2 for k, e in enumerate(out) if k != 1)
    cat = dataset.catalog.copy()
    cat[0].picks[0].time = UTCDateTime(1500, 1, 1)
    cat[1].origins.insert(0, Origin(time=UTCDateTime(1500, 1, 1)))
    with pytest.warns(aw.TimeOutOfRangeWarning, match="2 pick"):
        rows, _ = run(cat, dataset, dts)
    assert rows == run(dataset.catalog, dataset, dts)[0]


def test_repeated_pick_ids_warn_and_change_nothing(dataset, dts, clean):
    cat = dataset.catalog.copy()
    cat[2].picks.append(cat[2].picks[0].copy())
    with pytest.warns(aw.DuplicateWarning, match="repeat a resource id"):
        rows, _ = run(cat, dataset, dts)
    assert rows == clean[0]


def test_correlations(dataset, dts, clean):
    """rxcor is ``cc`` where finite and 1.0 where NaN or infinite (before:
    ``weight``, and a ``ValueError`` for a NaN); ``weight`` is never read."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert run(dataset.catalog, dataset, dts.assign(weight=0.01))[0] == clean[0]
        ones = run(dataset.catalog, dataset, dts.assign(cc=1.0))
        for bad in (np.nan, np.inf, -np.inf):
            assert run(dataset.catalog, dataset, dts.assign(cc=bad))[0] == ones[0]
    assert ones[0] != clean[0]
    # Without a cc column every rxcor is 1.0, with one warning.
    with pytest.warns(aw.MissingCorrelationWarning, match="no cc column"):
        assert run(dataset.catalog, dataset, dts.drop(columns="cc"))[0] == ones[0]
    # A finite cc is used as given, also negative: min_cc_keep (rmincut,
    # default 0) then cuts it.
    low = dts.assign(cc=np.where(np.arange(len(dts)) % 3 == 0, -0.5, dts["cc"]))
    _, res = run(dataset.catalog, dataset, low)
    _, full = clean
    assert 0 < res["events"]["n_dt_p"].sum() < full["events"]["n_dt_p"].sum()


def test_events_table_keeps_nanoseconds(dataset):
    """Times are exact to the ns also when an event has none (before: a
    float column, rounded to about 0.1 us)."""
    cat = dataset.catalog.copy()
    cat[3].origins = []
    cat[3].preferred_origin_id = None
    ev = events_table(cat)
    assert pd.isna(ev["time"][3]) and ev["time"].dtype == "datetime64[ns]"
    for k in (0, 1, 2, 4):
        assert ev["time"][k].value == cat[k].preferred_origin().time.ns


def test_new_origins(dataset, dts):
    """The origins come from :func:`aseis.core.tables.new_rows`: ids and
    method of the shared scheme, NaN uncertainties left unset."""
    out = relocate(dataset.catalog, dataset.inventory, dts, dataset.model, **SHIFTS)
    o = out[0].preferred_origin()
    assert str(o.resource_id).startswith("smi:local/aseis/growclust/origin/")
    assert o.method_id == ResourceIdentifier("smi:local/aseis/method/growclust")
    assert o.depth_type == "from location"
    assert o.origin_uncertainty is None and o.time_errors.uncertainty is None
    assert o.comments[0].text.startswith("GrowClust cluster 1 with 12 events")
    boot = relocate(
        dataset.catalog, dataset.inventory, dts, dataset.model, n_bootstrap=4, **SHIFTS
    )
    o = boot[0].preferred_origin()
    assert o.origin_uncertainty.preferred_description == "horizontal uncertainty"
    assert o.origin_uncertainty.horizontal_uncertainty > 0
    assert o.depth_errors.uncertainty > 0 and o.time_errors.uncertainty > 0


def test_tables_need_a_dataframe(dataset, dts):
    with pytest.raises(TypeError, match="events must be a pandas DataFrame"):
        relocate_tables(dataset.catalog, dataset.inventory, dts, dataset.model)


# --- The reference wrapper's own inputs --------------------------------------


def test_reference_inputs_are_built_independently(dataset):
    """The oracle reads origins and stations itself (not through the
    shared tables the rewrite uses), with the same rules."""
    from obspy.core.inventory import Station

    from aseis.core.stations import station_table
    from aseis.reference.growclust.core import _reference_origin, _station_rows

    cat = dataset.catalog.copy()
    cat[1].preferred_origin_id = cat[2].origins[0].resource_id
    assert _reference_origin(cat[1]) is cat[1].origins[-1]
    assert _reference_origin(cat[0]) is cat[0].preferred_origin()
    cat[0].origins = []
    assert _reference_origin(cat[0]) is None
    inv = dataset.inventory.copy()
    inv[0].stations.append(Station("BARE", 40.5, -120.5, 12.0))
    rows = _station_rows(inv)
    pd.testing.assert_frame_equal(rows, station_table(inv))
    assert rows.iloc[-1].tolist() == ["XX", "BARE", 40.5, -120.5, 12.0]
    table = station_table(inv)
    pd.testing.assert_frame_equal(_station_rows(pd.concat([table, table])), table)
    with pytest.raises(TypeError, match="Inventory or a pandas DataFrame"):
        _station_rows([])


def test_table_inputs_are_counted_before_reading(dataset, dts, monkeypatch):
    """The size limit applies to event tables given as a mapping as well,
    on the count of their events table, before anything is read."""
    from aseis._aseis import growclust as _gc

    from aseis.core.tables import to_tables
    from aseis.growclust._catalog import _n_events

    tables = to_tables(dataset.catalog)
    mapping = {"events": tables.events, "origins": tables.origins}
    assert _n_events(mapping) == _n_events(tables) == len(dataset.catalog)
    assert _n_events({}) == 0
    monkeypatch.setattr(_gc, "MAX_EVENTS", 5)
    for given in (tables, mapping):
        with pytest.raises(ValueError, match="events: 12 rows"):
            relocate(given, dataset.inventory, dts, dataset.model)


def test_shared_result_columns(dataset, dts):
    """The result table uses the column names shared with HypoDD:
    ``depth_uncertainty`` (before: ``vertical_uncertainty``), and
    ``n_dt_p``/``n_dt_s`` count all of an event's differential times in
    its cluster's residuals."""
    from aseis.growclust import RESULT_COLUMNS

    assert "depth_uncertainty" in RESULT_COLUMNS
    assert "vertical_uncertainty" not in RESULT_COLUMNS
    ev = events_table(dataset.catalog)
    table, res = relocate_tables(
        ev,
        dataset.inventory,
        dts.assign(cc=0.9),
        dataset.model,
        n_bootstrap=4,
        return_results=True,
        **SHIFTS,
    )
    assert table["cluster_size"].eq(12).all()
    np.testing.assert_array_equal(
        table["depth_uncertainty"], res["events"]["mad_z"] * 1000.0
    )
    # One cluster, every correlation above min_cc and every station within
    # max_station_distance_km: every differential time of an event counts.
    for phase, column in (("P", "n_dt_p"), ("S", "n_dt_s")):
        d = dts[dts["phase"] == phase]
        expected = [
            int(((d["event_id_1"] == e) | (d["event_id_2"] == e)).sum())
            for e in ev["event_id"]
        ]
        assert table[column].tolist() == expected
