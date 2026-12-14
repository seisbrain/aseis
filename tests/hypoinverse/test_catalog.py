"""
The catalog API on the shared event tables: input and output kinds,
``inplace``, checks before the catalog is read, and the deliberate changes
of the migration onto the shared core (PORTING.md, "Migration onto the
shared core").
"""

from __future__ import annotations

import copy
import math
import pickle
import warnings
from collections.abc import Mapping

import numpy as np
import pytest
from obspy import Catalog
from obspy.core.event import Event, QuantityError, ResourceIdentifier

from aseis.core import tables as T
from aseis.core import warnings as aw
from aseis.core.select import preferred_origins
from aseis.hypoinverse import (
    DEFAULTS,
    DuplicatePickWarning,
    HypoinverseWarning,
    LocationFailedWarning,
    MissingStationWarning,
    PickSkippedWarning,
    layered_model,
    locate,
    weight_codes,
)
from aseis.reference import hypoinverse as reference
from aseis.testing import make_synthetic_dataset


@pytest.fixture(scope="module")
def dataset():
    ds = make_synthetic_dataset(n_events=3, seed=5, pick_noise=0.03)
    for e, ev in enumerate(ds.catalog):
        for k, pick in enumerate(ev.picks):
            pick.resource_id = ResourceIdentifier(f"smi:local/pick/{e}/{k}")
    return ds


def located(result) -> np.ndarray:
    """(latitude, longitude, depth m, time ns) of each event's new origin."""
    t = T.to_tables(result)
    o = preferred_origins(t)
    o = o[o["method_id"].str.endswith("hypoinverse").to_numpy()]
    time = o["time"].to_numpy().view(np.int64).astype(np.float64)
    return np.column_stack(
        [o[c].to_numpy(np.float64) for c in ("latitude", "longitude", "depth")] + [time]
    )


def run(catalog, dataset, **kwargs):
    return locate(catalog, dataset.inventory, dataset.model, **kwargs)


def test_output_kinds_agree(dataset):
    cat = dataset.catalog
    out = run(cat, dataset)
    assert isinstance(out, Catalog) and out is not cat
    want = located(out)
    assert want.shape == (3, 4)
    tables = T.to_tables(cat)
    result = run(tables, dataset)
    assert isinstance(result, T.EventTables)
    np.testing.assert_array_equal(located(result), want)
    # obsplus pydantic catalogs hold times to the microsecond, so their
    # picks move by up to 0.5 us and the locations by far less than that.
    result = run(T.from_tables(tables, "pydantic"), dataset)
    assert T.object_kind(result) == "pydantic"
    diff = np.abs(located(result) - want).max(axis=0)
    assert (diff < [1e-7, 1e-7, 0.01, 2e3]).all(), diff  # deg, deg, m, ns
    as_tables = run(cat, dataset, output="tables")
    assert isinstance(as_tables, T.EventTables)
    np.testing.assert_array_equal(located(as_tables), want)
    assert len(as_tables.arrivals) == sum(
        len(ev.preferred_origin().arrivals) for ev in out
    )
    one = run(cat[0], dataset)
    assert isinstance(one, Event)
    np.testing.assert_array_equal(located(one), want[:1])


def test_tables_with_picks_in_any_order(dataset):
    tables = T.to_tables(dataset.catalog)
    shuffled = tables.copy()
    order = np.random.default_rng(1).permutation(len(tables.picks))
    shuffled.picks = tables.picks.iloc[order].reset_index(drop=True)
    np.testing.assert_array_equal(
        located(run(shuffled, dataset)), located(run(tables, dataset))
    )


def test_inplace(dataset):
    cat = dataset.catalog.copy()
    before = pickle.dumps(cat)
    out = run(cat, dataset)
    assert pickle.dumps(cat) == before
    # Unchanged objects are shared, new origins are not in the input.
    assert out[0].picks[0] is cat[0].picks[0]
    assert len(cat[0].origins) == 1 and len(out[0].origins) == 2
    same = run(cat, dataset, inplace=True)
    assert same is cat and len(cat[0].origins) == 2
    np.testing.assert_array_equal(located(same), located(out))
    tables = T.to_tables(dataset.catalog)
    assert run(tables, dataset, inplace=True) is tables
    assert len(tables.origins) == 6


class Unreadable(Catalog):
    """A catalog that fails when its events are read, by any path."""

    @property
    def events(self):
        raise AssertionError("the catalog was read")

    @events.setter
    def events(self, value):
        pass

    def __iter__(self):
        raise AssertionError("the catalog was read")


def test_checks_come_before_the_catalog_is_read(dataset):
    def call(**kwargs):
        return locate(Unreadable(), dataset.inventory, dataset.model, **kwargs)

    with pytest.raises(AssertionError, match="was read"):
        call()  # the sentinel works
    with pytest.raises(ValueError, match="inplace=True"):
        call(output="tables", inplace=True)
    with pytest.raises(ValueError, match="output must be one of"):
        call(output="csv")
    with pytest.raises(ValueError, match="trial"):
        call(trial_depth=-1.0)
    with pytest.raises(ValueError, match="weight_thresholds"):
        call(weight_thresholds=[[0.1]])
    with pytest.raises(ValueError, match="own S velocities"):
        call(vp_vs=1.7)
    with pytest.raises(TypeError, match="velocity_model must be"):
        locate(Unreadable(), dataset.inventory, "model")
    with pytest.raises(ValueError, match="inplace=True"):
        reference.locate(
            Unreadable(),
            dataset.inventory,
            dataset.model,
            output="tables",
            inplace=True,
        )


def test_defaults_are_read_only():
    assert isinstance(DEFAULTS, Mapping) and not isinstance(DEFAULTS, dict)
    with pytest.raises(TypeError):
        DEFAULTS["trial_depth"] = 3.0  # type: ignore[index]
    copied = dict(DEFAULTS)
    copied["trial_depth"] = 3.0
    assert DEFAULTS["trial_depth"] == 5.0
    assert DEFAULTS["weight_thresholds"] == (0.05, 0.1, 0.2, 0.4)
    assert DEFAULTS["vp_vs"] == 1.73 and DEFAULTS["s_offset"] == 0.0


def test_warning_kinds():
    for ours, shared in (
        (LocationFailedWarning, aw.LocationFailedWarning),
        (MissingStationWarning, aw.MissingStationWarning),
        (DuplicatePickWarning, aw.DuplicatePickWarning),
    ):
        assert issubclass(ours, HypoinverseWarning) and issubclass(ours, shared)
    assert issubclass(HypoinverseWarning, aw.AseisWarning)
    # Skipped picks have no shared kind; they are not another kind's.
    assert not issubclass(PickSkippedWarning, aw.EventSkippedWarning)


def test_shared_filters_catch_hypoinverse_warnings(dataset):
    cat = dataset.catalog[:1].copy()
    cat[0].picks[0].waveform_id.station_code = "NOPE"
    with warnings.catch_warnings():
        warnings.simplefilter("error", aw.MissingStationWarning)
        with pytest.raises(MissingStationWarning, match=r"XX\.NOPE\.\.HHZ"):
            run(cat, dataset)


def test_preferred_origin_of_another_event_is_not_used(dataset):
    # Before the migration ObsPy resolved the id to event 1's origin, an
    # hour away, so the picks were skipped and the event was not located.
    cat = dataset.catalog.copy()
    cat[0].preferred_origin_id = cat[1].origins[0].resource_id
    with warnings.catch_warnings():
        warnings.simplefilter("error", HypoinverseWarning)
        out = run(cat, dataset)
    np.testing.assert_array_equal(located(out), located(run(dataset.catalog, dataset)))


def test_picks_without_ids_are_linked(dataset):
    cat = dataset.catalog[:1].copy()
    for pick in cat[0].picks[:2]:
        pick.resource_id = None
    out = run(cat, dataset)[0]
    origin = out.preferred_origin()
    picks = {str(p.resource_id): p for p in out.picks}
    assert None not in [p.resource_id for p in out.picks]
    assert all(str(a.pick_id) in picks for a in origin.arrivals)
    used = {
        picks[str(a.pick_id)].waveform_id.station_code
        for a in origin.arrivals
        if a.time_weight is None or a.time_weight > 0
    }
    assert origin.quality.used_station_count == len(used) == 16


def test_events_without_ids_get_one(dataset):
    cat = dataset.catalog[:2].copy()
    cat[0].resource_id = None
    cat[1].picks = []
    cat[1].resource_id = None
    ids = T.to_tables(cat).events["event_id"].tolist()
    assert all(i.startswith("smi:local/aseis/event/") for i in ids)
    with pytest.warns(LocationFailedWarning, match=f"{ids[1]} ") as rec:
        out = run(cat, dataset)
    assert len(rec) == 1
    # The located event carries its table id; the other is returned as is.
    assert str(out[0].resource_id) == ids[0]
    assert out[1] is cat[1]
    assert out[0].preferred_origin().method_id is not None


def test_repeated_pick_id_leaves_the_event_out(dataset):
    cat = dataset.catalog.copy()
    cat[1].picks.append(copy.deepcopy(cat[1].picks[0]))
    with pytest.warns(aw.EventSkippedWarning, match="resource ids repeated") as rec:
        out = run(cat, dataset)
    assert [r.category for r in rec] == [aw.EventSkippedWarning]
    assert out[1] is cat[1] and len(out[1].origins) == 1
    assert len(out[0].origins) == len(out[2].origins) == 2


def test_repeated_events_are_located_alike(dataset):
    ev = dataset.catalog[0]
    cat = Catalog([ev, copy.deepcopy(ev)])
    out = run(cat, dataset)
    assert [str(e.resource_id) for e in out] == [str(ev.resource_id)] * 2
    first, second = (e.preferred_origin() for e in out)
    assert first is not second and first.resource_id != second.resource_id
    assert (first.latitude, first.depth, first.time) == (
        second.latitude,
        second.depth,
        second.time,
    )
    # Warnings name the copy by its table id.
    cat[1].picks = []
    with pytest.warns(LocationFailedWarning, match=f"{ev.resource_id}#2 "):
        run(cat, dataset)


def test_nan_and_infinite_uncertainties(dataset):
    np.testing.assert_array_equal(
        weight_codes(
            [np.nan, np.inf, -1.0, 0.05, 0.06, 0.4, 0.41], DEFAULTS["weight_thresholds"]
        ),
        [0, 4, 0, 0, 1, 3, 4],
    )
    # The first threshold an uncertainty is at or below wins, sorted or not.
    np.testing.assert_array_equal(weight_codes([0.1, 0.3], (0.2, 0.15)), [0, 4])
    cat = dataset.catalog[:1].copy()
    base = run(cat, dataset)[0].preferred_origin()
    picks = cat[0].picks
    picks[0].time_errors = QuantityError(uncertainty=math.nan)  # full weight
    picks[2].time_errors = QuantityError(uncertainty=math.inf)  # code 4, unused
    picks[4].time_errors = QuantityError(lower_uncertainty=math.inf)  # mean: inf
    picks[6].time_errors = QuantityError(lower_uncertainty=0.0, upper_uncertainty=0.04)
    origin = run(cat, dataset)[0].preferred_origin()
    weight = {str(a.pick_id): a.time_weight for a in origin.arrivals}
    before = {str(a.pick_id): a.time_weight for a in base.arrivals}
    ids = [str(p.resource_id) for p in picks]
    assert weight[ids[2]] == weight[ids[4]] == 0.0 < before[ids[2]]
    assert weight[ids[0]] > 0 and weight[ids[6]] > 0


def test_reference_takes_the_ports_defaults():
    import inspect

    params = inspect.signature(reference.locate).parameters
    for name in (
        "trial_depth",
        "fix_depth",
        "use_catalog_trial",
        "min_stations",
        "reading_error",
        "weight_thresholds",
    ):
        assert name in DEFAULTS and params[name].default is None
    assert params["output"].default is None and params["inplace"].default is False


def test_crust_model_catalog(dataset):
    # A CrustModel without S velocities locates P picks with vp_vs.
    p = layered_model(dataset.model, "P")
    out = locate(dataset.catalog[:1], dataset.inventory, p, vp_vs=1.75)
    assert out[0].preferred_origin().method_id is not None


def test_nan_station_latitude_is_missing_and_inf_is_an_error(dataset):
    from test_api import station_table

    cat = dataset.catalog[:1]
    stations = station_table(dataset, lambda k: 0.0)
    first = cat[0].picks[0].waveform_id
    row = (stations["station"] == first.station_code) & (
        stations["channel"] == first.channel_code
    )
    assert row.sum() == 1
    # NaN means missing: the channel's picks are left out with a warning.
    missing = stations.copy()
    missing.loc[row, "latitude"] = np.nan
    with pytest.warns(MissingStationWarning, match=first.get_seed_string()):
        out = locate(cat, missing, dataset.model)
    arrivals = out[0].preferred_origin().arrivals
    assert str(cat[0].picks[0].resource_id) not in {str(a.pick_id) for a in arrivals}
    # Infinite coordinates and a NaN longitude or elevation of a station
    # with a latitude stay errors.
    for column, value in (
        ("latitude", np.inf),
        ("longitude", -np.inf),
        ("longitude", np.nan),
        ("elevation", np.nan),
    ):
        bad = stations.copy()
        bad.loc[row, column] = value
        with pytest.raises(ValueError, match="station 0 has"):
            locate(cat, bad, dataset.model)
