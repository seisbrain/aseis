"""
The catalog API on the shared event tables (``aseis.core``): input and
output kinds, ``inplace``, pick uncertainties, shared warnings, events and
picks without ids. Each deliberate change of the migration onto the shared
core (``crates/aseis-nonlinloc/PORTING.md``) has a test here.
"""

from __future__ import annotations

import math
import warnings

import pandas as pd
import pytest
from obsplus.events import schema
from obspy import Catalog
from obspy.core.event import Event, Pick, QuantityError

from aseis import nonlinloc as nll
from aseis.core import tables as T
from aseis.core import warnings as aw

#: Fast location parameters; every test compares runs with equal ones.
KW = dict(search_spacing=2.0, grid_spacing=1.0)


@pytest.fixture(scope="module")
def two(synthetic):
    """Two events of the synthetic dataset (deep copies)."""
    return Catalog([e.copy() for e in synthetic.catalog[:2]])


def quiet_locate(cat, ds, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", nll.NonLinLocWarning)
        return nll.locate(cat, ds.inventory, ds.model, **KW, **kw)


def hypocentre(origin) -> tuple:
    return (origin.time, origin.latitude, origin.longitude, origin.depth)


def with_errors(cat: Catalog, errors: QuantityError) -> Catalog:
    out = cat.copy()
    for pick in out[0].picks:
        pick.time_errors = errors.copy()
    return out


def test_uncertainty_rule(synthetic, two):
    """
    A pick's error is its uncertainty, else the mean of its lower and upper
    uncertainties, else the one side given; NaN, None and 0 mean missing
    (``pick_uncertainty``). Before the migration a lone lower uncertainty
    was halved and a lone upper one ignored.
    """
    ds = synthetic

    def located(errors: QuantityError):
        return hypocentre(
            quiet_locate(with_errors(two, errors), ds)[0].preferred_origin()
        )

    tenth = located(QuantityError(uncertainty=0.1))
    assert located(QuantityError(lower_uncertainty=0.1)) == tenth
    assert located(QuantityError(upper_uncertainty=0.1)) == tenth
    assert (
        located(QuantityError(lower_uncertainty=0.05, upper_uncertainty=0.15)) == tenth
    )
    assert located(QuantityError(uncertainty=0.1, lower_uncertainty=0.9)) == tenth
    default = located(QuantityError())
    assert default != tenth
    for missing in (math.nan, 0.0):
        assert located(QuantityError(uncertainty=missing)) == default
    assert located(QuantityError(uncertainty=0.1)) == hypocentre(
        quiet_locate(with_errors(two, QuantityError()), ds, pick_uncertainty=0.1)[
            0
        ].preferred_origin()
    )


@pytest.mark.parametrize(
    "errors",
    [
        QuantityError(uncertainty=math.inf),
        QuantityError(uncertainty=-0.1),
        QuantityError(lower_uncertainty=math.inf),
        QuantityError(upper_uncertainty=-math.inf),
    ],
)
def test_infinite_or_negative_uncertainty_skips_the_pick(synthetic, two, errors):
    """
    An infinite or negative uncertainty is an error of the pick: it is left
    out with a :class:`PickSkippedWarning`, never given the default (before
    the migration it silently took ``pick_uncertainty``).
    """
    ds = synthetic
    cat = two.copy()
    bad = cat[0].picks[0]
    bad.time_errors = errors
    with pytest.warns(
        nll.PickSkippedWarning, match="infinite or negative time uncertainty"
    ) as record:
        out = nll.locate(cat, ds.inventory, ds.model, **KW)
    assert str(bad.resource_id) in str(record[0].message)
    used = {str(a.pick_id) for a in out[0].preferred_origin().arrivals}
    assert str(bad.resource_id) not in used
    assert len(used) == len(cat[0].picks) - 1
    # the same as locating without the pick
    cut = two.copy()
    del cut[0].picks[0]
    assert hypocentre(out[0].preferred_origin()) == hypocentre(
        quiet_locate(cut, ds)[0].preferred_origin()
    )


def test_output_kinds(synthetic, two):
    """
    ``output`` is the input's kind by default; ObsPy, pydantic and tables
    give the same origins.
    """
    ds = synthetic
    obspy_out = quiet_locate(two, ds)
    tables = T.to_tables(two)
    pyd = T.from_tables(tables, "pydantic")
    from_pyd = quiet_locate(pyd, ds)
    from_tables = quiet_locate(tables, ds)
    assert isinstance(obspy_out, Catalog)
    assert isinstance(from_pyd, schema.Catalog)
    assert isinstance(from_tables, T.EventTables)
    as_tables = quiet_locate(two, ds, output="tables")
    new = as_tables.origins[as_tables.origins["method_id"].str.endswith("nonlinloc")]
    assert len(new) == 2
    for k, event in enumerate(obspy_out):
        o = event.preferred_origin()
        row = new.iloc[k]
        assert (o.latitude, o.longitude, o.depth) == (
            row.latitude,
            row.longitude,
            row.depth,
        )
        assert o.time._ns == pd.Timestamp(row.time).value
        p = from_pyd.events[k]
        po = next(x for x in p.origins if x.resource_id.id == p.preferred_origin_id.id)
        assert (po.latitude, po.longitude, po.depth) == (
            o.latitude,
            o.longitude,
            o.depth,
        )
    for name in ("origins", "arrivals"):
        a = getattr(from_tables, name).drop(
            columns=["resource_id", "origin_id", "creation_time"], errors="ignore"
        )
        b = getattr(as_tables, name).drop(
            columns=["resource_id", "origin_id", "creation_time"], errors="ignore"
        )
        pd.testing.assert_frame_equal(a, b)
    obspy_from_tables = quiet_locate(tables, ds, output="obspy")
    assert [hypocentre(e.preferred_origin()) for e in obspy_from_tables] == [
        hypocentre(e.preferred_origin()) for e in obspy_out
    ]


def test_inplace(synthetic, two):
    """``inplace`` adds the origins to the input; it needs output of the
    input's kind, checked before any work."""
    ds = synthetic
    cat = two.copy()
    n = [len(e.origins) for e in cat]
    same = quiet_locate(cat, ds, inplace=True)
    assert same is cat
    assert [len(e.origins) for e in cat] == [k + 1 for k in n]
    with pytest.raises(ValueError):
        nll.locate(cat, ds.inventory, ds.model, output="tables", inplace=True)


class Unreadable(Catalog):
    """An ObsPy catalog whose events cannot be read."""

    @property
    def events(self):
        raise AssertionError("catalog read")


def test_parameters_fail_before_the_catalog_is_read(synthetic):
    """Parameter and output errors come before the catalog is read (the
    sentinel itself fails when read)."""
    ds = synthetic
    cat = Catalog.__new__(Unreadable)
    with pytest.raises(AssertionError, match="catalog read"):
        nll.locate(cat, ds.inventory, ds.model, **KW)
    for kwargs in (
        {"pick_uncertainty": math.inf},
        {"pick_uncertainty": -1.0},
        {"sigma_time": -1.0},
        {"output": "xml"},
        {"solver": "nope"},
        {"projection": "TRANS NONSENSE"},
    ):
        with pytest.raises(ValueError):
            nll.locate(cat, ds.inventory, ds.model, **kwargs)
    with pytest.raises(ValueError, match="velocity_model or grids"):
        nll.locate(cat, ds.inventory)


def test_events_and_picks_without_ids(synthetic, two):
    """
    An event without a resource id gets the content id of the event tables
    (its random stream follows its content, not its position; before the
    migration every such event shared the stream of ``"None"``), and
    arrivals of picks without ids link to the ids the tables gave them.
    """
    ds = synthetic
    cat = two.copy()
    cat[0].resource_id = None
    for pick in cat[1].picks:
        pick.resource_id = None
    out = quiet_locate(cat, ds)
    assert str(out[0].resource_id).startswith("smi:local/aseis/event/")
    for event in out:
        ids = {str(p.resource_id) for p in event.picks}
        arrivals = event.preferred_origin().arrivals
        assert arrivals and all(str(a.pick_id) in ids for a in arrivals)
    # the input keeps its missing ids
    assert cat[0].resource_id is None or str(cat[0].resource_id) in ("", "None")
    # position-independent: alone or after another event, the same result
    alone = quiet_locate(Catalog([cat[0]]), ds)
    assert hypocentre(alone[0].preferred_origin()) == hypocentre(
        out[0].preferred_origin()
    )
    swapped = quiet_locate(Catalog([cat[1], cat[0]]), ds)
    assert hypocentre(swapped[1].preferred_origin()) == hypocentre(
        out[0].preferred_origin()
    )


def test_shared_warning_kinds(synthetic, two):
    """
    Duplicates dropped by the location and picks without station
    coordinates raise NonLinLoc warnings that the shared kinds catch.
    """
    ds = synthetic
    cat = two.copy()
    dup = cat[0].picks[0].copy()
    dup.resource_id = "smi:x/dup"
    dup.time += 0.01
    cat[0].picks.append(dup)
    lost = cat[1].picks[0].copy()
    lost.resource_id = "smi:x/lost"
    lost.waveform_id.network_code = "ZZ"
    cat[1].picks.append(lost)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        nll.locate(cat, ds.inventory, ds.model, **KW)
    kinds = {type(w.message): str(w.message) for w in record}
    assert "smi:x/dup" in kinds[nll.DuplicatePickWarning]
    assert issubclass(nll.DuplicatePickWarning, aw.DuplicatePickWarning)
    assert "ZZ." in kinds[nll.MissingStationWarning]
    assert issubclass(nll.MissingStationWarning, aw.MissingStationWarning)
    assert nll.PickSkippedWarning not in kinds


def test_defaults_are_read_only():
    with pytest.raises(TypeError):
        nll.DEFAULTS["pick_uncertainty"] = 1.0  # type: ignore[index]
    assert dict(nll.DEFAULTS)["pick_uncertainty"] == 0.05


@pytest.mark.xfail(
    strict=True,
    reason="core fix round: output events get their own list containers",
)
def test_results_do_not_share_containers_with_the_input(synthetic, two):
    """Changing the lists of a result's events leaves the input unchanged,
    for located events and for events left as they were."""
    ds = synthetic
    cat = two.copy()
    cat.append(Event(resource_id="smi:x/empty"))
    out = quiet_locate(cat, ds)
    for new, old in zip(out, cat, strict=True):
        n = (len(old.picks), len(old.origins), len(old.comments))
        new.picks.append(Pick())
        new.origins.append(new.origins[0].copy() if new.origins else None)
        new.comments.clear()
        assert (len(old.picks), len(old.origins), len(old.comments)) == n


@pytest.mark.xfail(
    strict=True,
    reason="core fix round: to_tables keeps the first of repeated pick ids",
)
def test_repeated_pick_ids_keep_the_event(synthetic, two):
    """An event with a repeated pick id is located from the first pick of
    the id, with the shared duplicate warning (before the core fix round
    the event tables left the whole event out)."""
    ds = synthetic
    cat = two.copy()
    cat[0].picks.append(cat[0].picks[0].copy())
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        out, res = nll.locate(cat, ds.inventory, ds.model, return_arrays=True, **KW)
    assert res["event_index"].tolist() == [0, 1]
    assert any(type(w.message).__name__ == "DuplicateWarning" for w in record)
    clean = two.copy()
    assert hypocentre(out[0].preferred_origin()) == hypocentre(
        quiet_locate(clean, ds)[0].preferred_origin()
    )
