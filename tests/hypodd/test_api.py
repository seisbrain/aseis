"""The ObsPy-level API of :mod:`aseis.hypodd` against synthetic truth."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from hypodd_helpers import SMALL, exact_dataset, relative
from obspy import UTCDateTime
from obspy.core.event import Event, Origin

import aseis.hypodd as hypodd
from aseis.core.relative import DT_COLUMNS
from aseis.core.relative import catalog_differential_times as core_dt
from aseis.core.stations import station_table
from aseis.core.velocity import VelocityModel


@pytest.fixture
def dataset():
    return exact_dataset()


#: Iterations without residual cutoffs (whose MAD-based thresholds are
#: tiny for exact data).
PLAIN = [[10, -9, -9, -9, -9, 1.0, 0.5, -9, -9, 0]]
#: The same with light LSQR damping.
DAMPED = [[10, -9, -9, -9, -9, 1.0, 0.5, -9, -9, 1]]


def test_relocation_recovers_relative_locations(dataset):
    out = hypodd.relocate(
        dataset.catalog, dataset.inventory, dataset.model, iterations=PLAIN, **SMALL
    )
    h0, z0 = relative(dataset.catalog, dataset.truth)
    h, z = relative(out, dataset.truth)
    # The catalog starts kilometres off; exact picks bring the relative
    # locations to within tens of metres. SVD holds the cluster centroid
    # at the catalog's, 440 m from the true one, which bends the rays and
    # biases the relative locations (LSQR, unconstrained, recovers them to
    # 1 cm below). Measured 48.56 m and 51.46 m; caps 1.3 x.
    assert h0.max() > 1500 and np.abs(z0).max() > 1500
    assert h.max() < 63.2 and np.abs(z).max() < 67, (h, z)
    # The default iterations cut data by their residuals: still a tenfold
    # improvement (measured 34.98 m and 140.13 m; caps 1.3 x).
    default = hypodd.relocate(
        dataset.catalog, dataset.inventory, dataset.model, **SMALL
    )
    h, z = relative(default, dataset.truth)
    assert h.max() < 45.5 and np.abs(z).max() < 182.2, (h, z)
    for event, original in zip(out, dataset.catalog, strict=True):
        origin = event.preferred_origin()
        assert str(origin.method_id) == "smi:local/aseis/method/hypodd"
        assert origin.depth_type == "from location"
        assert "HypoDD cluster 1;" in origin.comments[0].text
        # SVD (the default for small catalogs) gives errors.
        assert origin.origin_uncertainty.max_horizontal_uncertainty > 0
        assert origin.depth_errors.uncertainty > 0
        assert origin.time_errors.uncertainty > 0
        assert len(event.origins) == len(original.origins) + 1
    # The input catalog is unchanged.
    assert all(len(e.origins) == 1 for e in dataset.catalog)


def test_lsqr_has_no_errors_unless_asked(dataset):
    out = hypodd.relocate(
        dataset.catalog, dataset.inventory, dataset.model, solver="lsqr", **SMALL
    )
    origin = out[0].preferred_origin()
    assert origin.origin_uncertainty is None and origin.depth_errors.uncertainty is None
    out = hypodd.relocate(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        solver="lsqr",
        lsqr_errors=True,
        iterations=DAMPED,
        **SMALL,
    )
    assert out[0].preferred_origin().depth_errors.uncertainty > 0
    # LSQR moves the centroid too, and recovers the relative locations
    # (measured 0.0120 m and 0.0083 m; caps 1.3 x).
    h, z = relative(out, dataset.truth)
    assert h.max() < 0.0156 and np.abs(z).max() < 0.0108, (h, z)


def test_differential_times_match_the_core_table(dataset):
    dt = hypodd.catalog_differential_times(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        min_links=2,
        min_observations=4,
        max_distance=200.0,
    )
    assert list(dt.columns[: len(DT_COLUMNS)]) == DT_COLUMNS
    assert len(dt) > 1000
    assert set(dt["phase"]) == {"P", "S"}
    np.testing.assert_allclose(dt["dt"], dt["travel_time_1"] - dt["travel_time_2"])
    # Every row is a pair the core helper also forms, with the same time.
    core = core_dt(dataset.catalog, max_separation_km=100.0)
    key = ["event_id_1", "event_id_2", "network", "station", "phase"]
    swapped = core.rename(
        columns={"event_id_1": "event_id_2", "event_id_2": "event_id_1"}
    )
    swapped["dt"] = -swapped["dt"]
    both = pd.concat([core, swapped])
    merged = dt.merge(both, on=key, suffixes=("", "_core"))
    assert len(merged) == len(dt)
    # The core helper rounds times to microseconds; obsplus keeps the ns.
    np.testing.assert_allclose(merged["dt"], merged["dt_core"], rtol=0, atol=2e-6)
    # Pick ids point at the picks of the right events and stations.
    picks = {
        str(p.resource_id): (str(e.resource_id), p.waveform_id.station_code)
        for e in dataset.catalog
        for p in e.picks
    }
    for row in dt.head(50).itertuples(index=False):
        assert picks[row.pick_id_1] == (row.event_id_1, row.station)
        assert picks[row.pick_id_2] == (row.event_id_2, row.station)


def test_given_catalog_and_cross_correlation_times(dataset):
    dt = hypodd.catalog_differential_times(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        min_links=2,
        min_observations=4,
        max_distance=200.0,
    )
    # Exact differential times as cross-correlation data.
    cc = dt[DT_COLUMNS].copy()
    cc["weight"] = 0.9
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = hypodd.relocate(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            cross_dt=cc,
            use_catalog=False,
            min_obs_cc=4,
            iterations=[[10, 1.0, 0.5, -9, -9, -9, -9, -9, -9, 0]],
        )
        b = hypodd.relocate(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            catalog_dt=dt[DT_COLUMNS],
            cross_dt=cc,
            min_obs_ct=4,
            min_obs_cc=4,
            iterations=[[10, 1.0, 0.5, -9, -9, 1.0, 0.5, -9, -9, 0]],
        )
    for out in (a, b):
        # SVD, as in test_relocation_recovers_relative_locations.
        h, z = relative(out, dataset.truth)
        assert h.max() < 63.2 and np.abs(z).max() < 67
    assert "0 P and 0 S catalog" in a[0].preferred_origin().comments[0].text
    assert "0 P and 0 S cross" not in b[0].preferred_origin().comments[0].text
    with pytest.raises(ValueError, match="cross_dt"):
        hypodd.relocate(
            dataset.catalog, dataset.inventory, dataset.model, use_catalog=False
        )


@pytest.mark.parametrize(
    ("old", "new"),
    [("differential_times", "catalog_dt"), ("cross_correlation", "cross_dt")],
)
def test_renamed_keywords_are_errors(dataset, old, new):
    from aseis.reference import hypodd as reference

    args = (dataset.catalog, dataset.inventory, dataset.model)
    for function in (hypodd.relocate, hypodd.relocate_df, reference.relocate):
        with pytest.raises(TypeError, match=f"'{old}', which is now '{new}'"):
            function(*args, **{old: pd.DataFrame()})
    with pytest.raises(TypeError, match="unexpected keyword argument 'nope'"):
        hypodd.relocate(*args, nope=1)
    with pytest.raises(TypeError, match="picks of the catalog"):
        hypodd.relocate(*args, picks=pd.DataFrame())


def test_model_datum(dataset):
    """Moving the model, the events and the stations up by 1 km together
    moves the results by 1 km."""
    up = VelocityModel(dataset.model.depth - 1.0, dataset.model.vp, dataset.model.vs)
    catalog = dataset.catalog.copy()
    for event in catalog:
        event.preferred_origin().depth -= 1000.0
    inventory = station_table(dataset.inventory)
    inventory["elevation"] += 1000.0
    a = hypodd.relocate(dataset.catalog, dataset.inventory, dataset.model, **SMALL)
    b = hypodd.relocate(catalog, inventory, up, **SMALL)
    for x, y in zip(a, b, strict=True):
        ox, oy = x.preferred_origin(), y.preferred_origin()
        assert abs(ox.depth - oy.depth - 1000.0) < 1e-3
        assert abs(ox.latitude - oy.latitude) < 1e-9
        assert abs(ox.time - oy.time) < 1e-6


def test_skipped_events_dropped_data_and_failures(dataset):
    catalog = dataset.catalog.copy()
    catalog.append(Event())  # no origin
    no_depth = Event(
        origins=[Origin(time=UTCDateTime(2024, 1, 1), latitude=40.0, longitude=-120.0)]
    )
    catalog.append(no_depth)
    # An event far away from the others: unlinked.
    far = catalog[0].copy()
    far.resource_id = "smi:local/far"
    far.preferred_origin().latitude += 3.0
    far.preferred_origin_id = far.origins[0].resource_id
    catalog.append(far)
    # A pick at an unknown station.
    catalog[1].picks[0].waveform_id.station_code = "NOPE"
    with pytest.warns(hypodd.HypoddWarning) as record:
        out = hypodd.relocate(catalog, dataset.inventory, dataset.model, **SMALL)
    messages = {w.category: str(w.message) for w in record}
    assert len(record) == len(messages) == 3
    skipped = messages[hypodd.EventSkippedWarning]
    assert skipped.startswith("2 event(s)")
    assert f"{catalog[12].resource_id} (no origin)" in skipped
    assert f"{no_depth.resource_id} (no depth in its origin)" in skipped
    assert messages[hypodd.DataDroppedWarning].startswith("1 pick(s)")
    assert "XX.NOPE" in messages[hypodd.DataDroppedWarning]
    assert "smi:local/far" in messages[hypodd.NotRelocatedWarning]
    # Skipped events stay in the catalog, unchanged; the unlinked one gets
    # a comment.
    assert len(out) == len(catalog)
    assert out[12].origins == [] and out[12].comments == []
    assert len(out[13].origins) == 1 and out[13].comments == []
    assert len(out[-1].origins) == 1
    assert "not relocated" in out[-1].comments[-1].text
    assert all(len(e.origins) == 2 for e in out[:12])
    # The table has a row per input event, in order; the events not
    # relocated keep their input origins.
    with pytest.warns(hypodd.HypoddWarning):
        frame = hypodd.relocate_df(catalog, dataset.inventory, dataset.model, **SMALL)
    assert list(frame["event_id"]) == [str(e.resource_id) for e in catalog]
    assert frame["relocated"].iloc[:12].all() and not frame["relocated"].iloc[12:].any()
    assert list(frame["status"].iloc[12:14]) == [-1, -1]
    assert list(frame["reason"].iloc[12:14]) == ["no origin", "no depth in its origin"]
    assert frame["latitude"][13] == 40.0 and np.isnan(frame["depth"][13])
    assert frame["time"][13] == pd.Timestamp("2024-01-01")
    row, origin = frame.iloc[14], far.preferred_origin()
    assert row["status"] > 0
    assert row["reason"].startswith(hypodd.EVENT_STATUS[row["status"]])
    assert (row["latitude"], row["longitude"], row["depth"]) == (
        origin.latitude,
        origin.longitude,
        origin.depth,
    )
    # (obsplus reads times through float seconds: within a microsecond.)
    assert abs(row["time"] - pd.Timestamp(origin.time.datetime)).total_seconds() < 1e-6
    assert np.isnan(row["horizontal_uncertainty"]) and row["cluster"] == -1
    assert (frame["cluster"].iloc[12:14] == -1).all()


def test_warnings_point_at_the_caller(dataset):
    catalog = dataset.catalog.copy()
    catalog.append(Event())
    with pytest.warns(hypodd.EventSkippedWarning) as record:
        hypodd.relocate(catalog, dataset.inventory, dataset.model, **SMALL)
    assert {w.filename for w in record} == {__file__}


def test_phase_and_uncertainty_fallbacks(dataset):
    """Picks without a phase hint take their arrival's phase, and picks
    without an uncertainty the mean of the lower and upper ones."""
    from obspy.core.event import Arrival, QuantityError

    kw = dict(min_links=2, min_observations=4, max_distance=200.0)
    m = dataset.model
    base = hypodd.catalog_differential_times(
        dataset.catalog, dataset.inventory, m, **kw
    )
    catalog = dataset.catalog.copy()
    event = catalog[0]
    for pick in event.picks:
        event.preferred_origin().arrivals.append(
            Arrival(pick_id=pick.resource_id, phase=pick.phase_hint)
        )
        pick.phase_hint = None
    pd.testing.assert_frame_equal(
        hypodd.catalog_differential_times(catalog, dataset.inventory, m, **kw), base
    )
    # Without the arrivals, the event has no usable picks.
    event.preferred_origin().arrivals = []
    lost = hypodd.catalog_differential_times(catalog, dataset.inventory, m, **kw)
    event_id = str(event.resource_id)
    assert event_id not in set(lost["event_id_1"]) | set(lost["event_id_2"])
    # Asymmetric uncertainties: 0.5 s gives the weight (0.05 / 0.5)^2.
    catalog = dataset.catalog.copy()
    for pick in catalog[0].picks:
        pick.time_errors = QuantityError(lower_uncertainty=0.4, upper_uncertainty=0.6)
    dt = hypodd.catalog_differential_times(catalog, dataset.inventory, m, **kw)
    involved = (dt["event_id_1"] == event_id) | (dt["event_id_2"] == event_id)
    assert involved.any()
    np.testing.assert_allclose(dt["weight"][involved], 0.5 * (1.0 + 0.01))
    np.testing.assert_allclose(dt["weight"][~involved], 1.0)


def test_station_level_inventories(dataset):
    """Inventories without channels (an FDSN default) and with them give
    the same stations."""
    inventory = dataset.inventory.copy()
    for network in inventory:
        for station in network:
            station.channels = []
    kw = dict(iterations=PLAIN, **SMALL)
    a = hypodd.relocate_df(dataset.catalog, dataset.inventory, dataset.model, **kw)
    b = hypodd.relocate_df(dataset.catalog, inventory, dataset.model, **kw)
    assert a["relocated"].all()
    pd.testing.assert_frame_equal(a, b)


def test_errors_reach_the_catalog(dataset):
    import obsplus

    out = hypodd.relocate(dataset.catalog, dataset.inventory, dataset.model, **SMALL)
    frame = hypodd.relocate_df(
        dataset.catalog, dataset.inventory, dataset.model, **SMALL
    )
    table = obsplus.events_to_df(out)
    assert frame["horizontal_uncertainty"].gt(0).all()
    for col in ("horizontal_uncertainty", "vertical_uncertainty"):
        np.testing.assert_allclose(table[col], frame[col])
    origin = out[0].preferred_origin()
    assert origin.origin_uncertainty.confidence_level == 95.0
    assert origin.depth_errors.confidence_level == 95.0
    assert origin.time_errors.confidence_level == 95.0


def test_svd_limits(dataset, monkeypatch):
    # solver=None takes SVD (with errors) up to auto_svd_events, else LSQR.
    monkeypatch.setitem(hypodd.DEFAULTS, "auto_svd_events", 11)
    frame = hypodd.relocate_df(
        dataset.catalog, dataset.inventory, dataset.model, **SMALL
    )
    assert frame["horizontal_uncertainty"].isna().all()
    monkeypatch.setitem(hypodd.DEFAULTS, "auto_svd_events", 12)
    frame = hypodd.relocate_df(
        dataset.catalog, dataset.inventory, dataset.model, **SMALL
    )
    assert frame["horizontal_uncertainty"].notna().all()
    # An explicit SVD above max_svd_events is an error.
    monkeypatch.setitem(hypodd.DEFAULTS, "max_svd_events", 11)
    with pytest.raises(ValueError, match="takes at most 11 events"):
        hypodd.relocate(
            dataset.catalog, dataset.inventory, dataset.model, solver="svd", **SMALL
        )


def test_dt_is_the_data(dataset):
    """Edits to ``dt`` count (and contradict the travel time columns), and
    tables with repeated index labels are read by position."""
    import obsplus

    events = obsplus.events_to_df(dataset.catalog)
    dt = hypodd.catalog_differential_times(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        min_links=2,
        min_observations=4,
        max_distance=200.0,
    )
    args = (events, dataset.inventory, dataset.model)
    kw = dict(iterations=PLAIN, **SMALL)
    base = hypodd.relocate_df(*args, catalog_dt=dt, **kw)
    edited = dt.assign(dt=dt["dt"] + 0.05 * (dt["phase"] == "P"))
    with pytest.raises(ValueError, match="dt differs from travel_time_1"):
        hypodd.relocate_df(*args, catalog_dt=edited, **kw)
    times = ["travel_time_1", "travel_time_2"]
    moved = hypodd.relocate_df(*args, catalog_dt=edited.drop(columns=times), **kw)
    assert np.abs(moved["depth"] - base["depth"]).max() > 10.0
    half = len(dt) // 2
    halves = [
        dt.iloc[:half].reset_index(drop=True),
        dt.iloc[half:].reset_index(drop=True),
    ]
    joined = pd.concat(halves)
    assert joined.index.duplicated().any()
    pd.testing.assert_frame_equal(
        hypodd.relocate_df(*args, catalog_dt=joined, **kw), base
    )
    pd.testing.assert_frame_equal(
        hypodd.relocate_df(*args, catalog_dt=joined.drop(columns=times), **kw), base
    )


def test_unknown_differential_time_rows_are_dropped(dataset):
    dt = hypodd.catalog_differential_times(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        min_links=2,
        min_observations=4,
        max_distance=200.0,
    )[DT_COLUMNS]
    bad = pd.concat(
        [
            dt,
            dt.head(3).assign(event_id_1="smi:local/unknown"),
            dt.head(2).assign(station="NOPE"),
        ]
    )
    with pytest.warns(hypodd.DataDroppedWarning) as record:
        hypodd.relocate(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            catalog_dt=bad,
            **SMALL,
        )
    (w,) = record
    assert str(w.message).startswith("5 differential time(s)")
    assert "smi:local/unknown" in str(w.message) and "XX.NOPE" in str(w.message)


def test_empty_and_unusable_catalogs(dataset):
    from obspy import Catalog

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = hypodd.relocate(Catalog(), dataset.inventory, dataset.model)
    assert len(out) == 0
    with pytest.warns(hypodd.NotRelocatedWarning):
        one = hypodd.relocate(dataset.catalog[:1], dataset.inventory, dataset.model)
    assert len(one[0].origins) == 1


def test_parameters_reach_the_relocation(dataset):
    # P only: no S data are used.
    out = hypodd.relocate(
        dataset.catalog, dataset.inventory, dataset.model, phases="P", **SMALL
    )
    assert "0 S catalog" in out[0].preferred_origin().comments[0].text
    # Custom iterations, centroid start and invalid values.
    its = np.array([[2, -9, -9, -9, -9, 1, 0.5, -9, -9, 0]])
    out = hypodd.relocate(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        iterations=its,
        start="centroid",
        **SMALL,
    )
    assert all(len(e.origins) == 2 for e in out)
    with pytest.raises(ValueError, match="solver"):
        hypodd.relocate(dataset.catalog, dataset.inventory, dataset.model, solver="qr")
    with pytest.raises(ValueError, match="iterations"):
        hypodd.relocate(
            dataset.catalog, dataset.inventory, dataset.model, iterations=[1, 2, 3]
        )


def test_travel_times():
    model = VelocityModel([0.0, 5.0], [5.0, 8.0], [3.0, 4.6])
    r = hypodd.travel_times(model, "P", 0.0, 0.0, 2.0, [0.0, 3.0], [0.0, 4.0], 0.0)
    np.testing.assert_allclose(r["time"], [2.0 / 5.0, np.hypot(5.0, 2.0) / 5.0])
    # Straight up: takeoff 180 degrees; the second ray leaves upward to the
    # north-east (azimuth atan2(3, 4)).
    assert r["takeoff"][0] == pytest.approx(180.0)
    assert r["azimuth"][1] == pytest.approx(np.degrees(np.arctan2(3.0, 4.0)))
    assert r["takeoff"][1] > 90.0
    s = hypodd.travel_times(model, ["S", "s"], 0.0, 0.0, 2.0, 0.0, 0.0, 0.0)
    np.testing.assert_allclose(s["time"], 2.0 / 3.0)
    # A distant receiver gets the head wave along the 5 km interface.
    far = hypodd.travel_times(model, 0, 0.0, 0.0, 2.0, 100.0, 0.0, 0.0)
    assert far["refracted"][0] and far["takeoff"][0] < 90.0
    with pytest.raises(ValueError, match="'P' or 'S'"):
        hypodd.travel_times(model, "X", 0.0, 0.0, 2.0, 1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="phase codes"):
        hypodd.travel_times(model, 2, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="finite"):
        hypodd.travel_times(model, 0, np.nan, 0.0, 2.0, 1.0, 0.0, 0.0)
    grid = hypodd.travel_times(model, "P", 0.0, 0.0, 2.0, np.ones((2, 3)), 0.0, 0.0)
    assert grid["time"].shape == (6,)


def test_defaults_and_status_tables():
    assert hypodd.DEFAULTS["ph2dt"]["max_separation"] == 10.0
    assert hypodd.DEFAULTS["solver"] == "lsqr"
    assert hypodd.DEFAULTS["iterations_ct"].shape == (3, 10)
    assert hypodd.DEFAULTS["iterations_both"].shape == (4, 10)
    assert hypodd.EVENT_STATUS[0] == "relocated" and len(hypodd.EVENT_STATUS) == 11
    assert hypodd.EVENT_STATUS[-1].startswith("skipped")
    assert hypodd.PH2DT_STATUS[0] == "linked" and len(hypodd.PH2DT_STATUS) == 4


def test_tables_in_and_out(dataset):
    """obsplus tables replace the Catalog and the Inventory, and
    relocate_df gives the same origins as relocate."""
    import obsplus

    events = obsplus.events_to_df(dataset.catalog)
    picks = obsplus.picks_to_df(dataset.catalog)
    stations = obsplus.stations_to_df(dataset.inventory)
    kw = dict(iterations=PLAIN, **SMALL)
    frame = hypodd.relocate_df(events, stations, dataset.model, picks=picks, **kw)
    assert tuple(frame.columns) == hypodd.ORIGIN_COLUMNS
    assert list(frame["event_id"]) == list(events["event_id"])
    assert frame["relocated"].all() and (frame["status"] == 0).all()
    assert (frame["reason"] == "").all()
    out = hypodd.relocate(dataset.catalog, dataset.inventory, dataset.model, **kw)
    again = obsplus.events_to_df(out)
    for col in ("latitude", "longitude", "depth"):
        np.testing.assert_allclose(again[col], frame[col], rtol=0, atol=1e-6)
    dt = (again["time"] - frame["time"]).dt.total_seconds().abs()
    assert dt.max() < 1e-5
    np.testing.assert_allclose(
        again["vertical_uncertainty"], frame["vertical_uncertainty"]
    )
    # The same differential times from tables as from the catalog.
    ph = dict(min_links=2, min_observations=4, max_distance=200.0)
    a = hypodd.catalog_differential_times(
        events, stations, dataset.model, picks=picks, **ph
    )
    b = hypodd.catalog_differential_times(
        dataset.catalog, dataset.inventory, dataset.model, **ph
    )
    pd.testing.assert_frame_equal(a, b)
    # The minimal columns suffice, and the table's own travel times are
    # used: the same result as the picks give.
    minimal = events[["event_id", "time", "latitude", "longitude", "depth"]]
    given = hypodd.relocate_df(minimal, stations, dataset.model, catalog_dt=a, **kw)
    assert given["relocated"].all()
    np.testing.assert_allclose(given["depth"], frame["depth"], atol=1e-6)
    # Event tables need picks for catalog data; cross-correlation alone
    # does not.
    with pytest.raises(ValueError, match="need picks"):
        hypodd.relocate_df(events, stations, dataset.model, **SMALL)
    cc = b[DT_COLUMNS].assign(weight=1.0)
    frame = hypodd.relocate_df(
        events,
        stations,
        dataset.model,
        cross_dt=cc,
        use_catalog=False,
        min_obs_cc=4,
        iterations=[[4, 1.0, 0.5, -9, -9, -9, -9, -9, -9, 0]],
    )
    assert frame["relocated"].all() and (frame["n_ct_p"] == 0).all()


def test_table_and_type_errors(dataset):
    import obsplus

    events = obsplus.events_to_df(dataset.catalog)
    stations = obsplus.stations_to_df(dataset.inventory)
    picks = obsplus.picks_to_df(dataset.catalog)
    m = dataset.model
    with pytest.raises(ValueError, match="events DataFrame is missing"):
        hypodd.relocate_df(events.drop(columns="depth"), stations, m, picks=picks)
    with pytest.raises(ValueError, match="station DataFrame is missing"):
        hypodd.relocate_df(events, stations.drop(columns="elevation"), m, picks=picks)
    with pytest.raises(ValueError, match="picks DataFrame is missing"):
        hypodd.relocate_df(events, stations, m, picks=picks.drop(columns="phase_hint"))
    with pytest.raises(ValueError, match="unique"):
        hypodd.relocate_df(pd.concat([events, events]), stations, m, picks=picks)
    with pytest.raises(TypeError, match="Catalog or an events"):
        hypodd.relocate_df([1], stations, m)
    with pytest.raises(TypeError, match="Inventory or a stations"):
        hypodd.relocate_df(events, [1], m, picks=picks)
    with pytest.raises(TypeError, match="picks must be"):
        hypodd.relocate_df(events, stations, m, picks=[1])
    with pytest.raises(TypeError, match="relocate_df takes"):
        hypodd.relocate(events, stations, m)
    with pytest.raises(TypeError, match="VelocityModel"):
        hypodd.relocate_df(events, stations, "model", picks=picks)
    with pytest.raises(ValueError, match="reference_uncertainty"):
        hypodd.relocate_df(events, stations, m, picks=picks, reference_uncertainty=0)


def _list_lengths(catalog):
    """Lengths of every list of a catalog, its events and their origins."""
    out = []
    for obj in [catalog, *catalog, *(o for e in catalog for o in e.origins)]:
        out += [len(v) for v in vars(obj).values() if isinstance(v, list)]
    return out


def test_inplace_and_shallow_copies(dataset):
    catalog = dataset.catalog.copy()
    before = [len(e.origins) for e in catalog]
    lengths = _list_lengths(catalog)
    out = hypodd.relocate(catalog, dataset.inventory, dataset.model, **SMALL)
    # A new catalog of new events with new lists ...
    assert out is not catalog and all(
        a is not b and a.origins is not b.origins and a.picks is not b.picks
        for a, b in zip(out, catalog, strict=True)
    )
    assert _list_lengths(catalog) == lengths
    assert all(len(e.origins) == n + 1 for e, n in zip(out, before, strict=True))
    # ... sharing the objects in them (the old origins are copied).
    assert out[0].picks[0] is catalog[0].picks[0]
    assert out[0].origins[0] is not catalog[0].origins[0]
    assert out[0].origins[0].arrivals is not catalog[0].origins[0].arrivals
    # Adding to any list of the result leaves the input unchanged.
    for obj in [out, *out, *(o for e in out for o in e.origins)]:
        for value in vars(obj).values():
            if isinstance(value, list):
                value.append(None)
    assert _list_lengths(catalog) == lengths
    # In place: the same catalog gets the origins.
    same = hypodd.relocate(
        catalog, dataset.inventory, dataset.model, inplace=True, **SMALL
    )
    assert same is catalog
    assert all(len(e.origins) == n + 1 for e, n in zip(catalog, before, strict=True))
    # Parameter errors come before any change.
    with pytest.raises(ValueError, match="solver"):
        hypodd.relocate(
            catalog, dataset.inventory, dataset.model, inplace=True, solver="qr"
        )
    assert all(len(e.origins) == n + 1 for e, n in zip(catalog, before, strict=True))
