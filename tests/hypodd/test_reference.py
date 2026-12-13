"""The rewrite against the original HypoDD and ph2dt (black-box binaries
run by :mod:`aseis.reference.hypodd`) on synthetic catalogs.

Tolerances: hypoDD.reloc prints latitudes and longitudes to 1e-6 degrees
(0.1 m) and depths to 1 m. Each test states what it measured; its caps
are about 30% above that (depth caps at least 1 m above, the print
precision), and the SVD errors agree within 1.2% (measured 0.74%).

Origin times: the reference wrapper writes event.dat times to hundredths
of a second, which HypoDD reads into single precision (HHMMSSss above
2^24, from 17 h on, only to even hundredths), and hypoDD.reloc prints them
to hundredths (even hundredths from 17 h on). The catalogs given to both
programs therefore have origin times rounded to 20 ms, which both read
exactly; what remains is the print resolution (half of 10 or 20 ms) and
:data:`TIME_SLACK` for the different arithmetic of the origin-time
updates.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from aseis._aseis import hypodd as _hypodd
from conftest import requires_reference
from hypodd_helpers import SMALL, noisy_dataset, slow
from obspy import UTCDateTime
from obspy.geodetics import gps2dist_azimuth

import aseis.hypodd as hypodd
from aseis.core.relative import DT_COLUMNS
from aseis.core.stations import station_table
from aseis.core.velocity import VelocityModel
from aseis.hypodd import io
from aseis.hypodd._catalog import collect, event_frame
from aseis.reference import hypodd as reference
from aseis.testing import make_synthetic_dataset

pytestmark = requires_reference("ph2dt", "hypoDD")


#: Origin-time difference (s) beyond half the print resolution: the
#: largest measured on these catalogs is 2.9 ms (the origin-time updates
#: of the two programs differ by that much where their locations differ by
#: a metre or two).
TIME_SLACK = 3.5e-3


def rounded(dataset):
    """``dataset`` with origin times rounded to 20 ms."""
    catalog = dataset.catalog.copy()
    for event in catalog:
        origin = event.preferred_origin()
        origin.time = UTCDateTime(round(origin.time.timestamp / 0.02) * 0.02)
    return replace(dataset, catalog=catalog)


@pytest.fixture
def noisy():
    return rounded(noisy_dataset())


def compare(a, b, h_max, z_max, errors=True, t_slack=TIME_SLACK):
    """Largest horizontal and vertical difference (m) of the preferred
    origins of two relocated catalogs; every event must be relocated."""
    n = 0
    for x, y in zip(a, b, strict=True):
        ox, oy = x.preferred_origin(), y.preferred_origin()
        assert str(ox.method_id) == str(oy.method_id) == "smi:local/aseis/method/hypodd"
        h = gps2dist_azimuth(ox.latitude, ox.longitude, oy.latitude, oy.longitude)[0]
        dz = ox.depth - oy.depth
        assert np.isfinite([h, dz]).all()
        assert h < h_max and abs(dz) < z_max, (str(x.resource_id), h, dz)
        resolution = 0.02 if oy.time.hour >= 17 else 0.01
        assert abs(ox.time - oy.time) <= resolution / 2 + t_slack, (
            str(x.resource_id),
            ox.time - oy.time,
        )
        if errors:
            ux, uy = ox.origin_uncertainty, oy.origin_uncertainty
            ratio = ux.max_horizontal_uncertainty / uy.max_horizontal_uncertainty
            assert abs(ratio - 1) < 0.012, ratio
            assert (
                abs(ox.depth_errors.uncertainty / oy.depth_errors.uncertainty - 1)
                < 0.012
            )
        n += 1
    assert n == len(a) == 12


@pytest.mark.parametrize("solver", ["svd", "lsqr"])
def test_catalog_relocation_matches(noisy, solver, tmp_path):
    kw = dict(SMALL, solver=solver)
    ours = hypodd.relocate(noisy.catalog, noisy.inventory, noisy.model, **kw)
    theirs = reference.relocate(
        noisy.catalog, noisy.inventory, noisy.model, workdir=tmp_path, **kw
    )
    # Measured: SVD 2.35 m horizontally, 3.2 m in depth; LSQR 1.6 m and
    # 1.04 m.
    caps = {"svd": (3.0, 4.5), "lsqr": (2.1, 2.0)}[solver]
    compare(ours, theirs, *caps, errors=solver == "svd")
    # ph2dt chose the same differential times.
    inputs_events = io.read_events(tmp_path / "event.dat")
    stations = io.read_stations(tmp_path / "station.dat")
    oracle_dt = io.read_dt_ct(tmp_path / "dt.ct", inputs_events, stations)
    ours_dt = hypodd.catalog_differential_times(
        noisy.catalog,
        noisy.inventory,
        noisy.model,
        min_links=2,
        min_observations=4,
        max_distance=200.0,
    )
    assert len(ours_dt) == len(oracle_dt) > 1000
    position = {str(e.resource_id): i + 1 for i, e in enumerate(noisy.catalog)}
    mine = pd.DataFrame(
        {
            "id_1": ours_dt["event_id_1"].map(position),
            "id_2": ours_dt["event_id_2"].map(position),
            "station": ours_dt["station"],
            "phase": ours_dt["phase"],
            "dt": ours_dt["dt"],
        }
    )
    oracle_dt["dt"] = oracle_dt["travel_time_1"] - oracle_dt["travel_time_2"]
    key = ["id_1", "id_2", "station", "phase"]
    merged = mine.merge(oracle_dt, on=key, suffixes=("", "_oracle"))
    assert len(merged) == len(mine)
    # dt.ct prints travel times to 1 ms.
    np.testing.assert_allclose(merged["dt"], merged["dt_oracle"], atol=1.1e-3)


def test_cross_correlation_and_datum_match(noisy, tmp_path):
    """Cross-correlation data, catalog data given as a table, and a model
    whose top is 1.5 km above sea level (stations below it are put on
    it)."""
    model = VelocityModel(noisy.model.depth - 1.5, noisy.model.vp, noisy.model.vs)
    dt = hypodd.catalog_differential_times(
        noisy.catalog,
        noisy.inventory,
        model,
        min_links=2,
        min_observations=4,
        max_distance=200.0,
    )[DT_COLUMNS]
    cc = dt.assign(weight=0.8)
    kw = dict(SMALL, solver="svd", catalog_dt=dt, cross_dt=cc, min_obs_cc=4)
    ours = hypodd.relocate(noisy.catalog, noisy.inventory, model, **kw)
    theirs = reference.relocate(
        noisy.catalog, noisy.inventory, model, workdir=tmp_path, **kw
    )
    # Measured 1.43 m horizontally and 1.73 m in depth.
    compare(ours, theirs, h_max=1.9, z_max=2.7)
    # The model top is the datum: depths and elevations in the files are
    # relative to it.
    events = io.read_events(tmp_path / "event.dat")
    first = noisy.catalog[0].preferred_origin()
    assert events["depth"][0] == pytest.approx(first.depth / 1000 + 1.5, abs=1e-3)
    stations = io.read_stations(tmp_path / "station.dat")
    assert (stations["elevation"] == -1500.0).all()


def test_defaults_match_the_reference(tmp_path):
    """The default call (SVD, ph2dt's MAXDIST 500 km and hypoDD's DIST 150
    km, which drops two of the stations out to 160 km). The distant
    stations widen the differences: measured 5.7 m horizontally, 3.1 m in
    depth and 4.3 ms in origin time beyond the print resolution (caps 30%
    above)."""
    dataset = rounded(
        make_synthetic_dataset(
            n_events=12, n_stations=32, seed=3, station_radius_km=160.0, pick_noise=0.01
        )
    )
    args = (dataset.catalog, dataset.inventory, dataset.model)
    ours = hypodd.relocate(*args)
    theirs = reference.relocate(*args, workdir=tmp_path)
    compare(ours, theirs, h_max=7.4, z_max=4.1, t_slack=5.6e-3)
    events = io.read_events(tmp_path / "event.dat")
    stations = io.read_stations(tmp_path / "station.dat")
    oracle_dt = io.read_dt_ct(tmp_path / "dt.ct", events, stations)
    assert len(hypodd.catalog_differential_times(*args)) == len(oracle_dt) > 1000
    assert io.read_ph2dt_inp(tmp_path / "ph2dt.inp")["max_distance"] == 500.0
    inp = io.read_hypodd_inp(tmp_path / "hypoDD.inp")
    assert inp["max_distance"] == hypodd.DEFAULTS["max_distance"] == 150.0
    assert inp["solver"] == "svd"
    log = (tmp_path / "hypoDD.log").read_text(errors="replace")
    assert "# stations < maxdist =     30" in log


def test_borehole_stations_under_a_velocity_inversion(tmp_path):
    """HypoDD puts stations below the top of the model on it, so a
    borehole under a fast lid never gets the refracted path along the
    lid's base: the port does the same, and the residuals of one
    iteration agree."""
    model = VelocityModel([0.0, 5.0], [8.0, 4.0], [4.6, 2.3])
    dataset = make_synthetic_dataset(
        n_events=10,
        n_stations=12,
        model=model,
        depth_range_km=(6.0, 9.0),
        seed=5,
        pick_noise=0.01,
    )
    stations = station_table(dataset.inventory)
    deep = np.arange(len(stations)) % 2 == 0
    stations.loc[deep, "elevation"] = -6000.0
    it = [[1, -9, -9, -9, -9, 1.0, 0.5, -9, -9, 70]]
    kw = dict(SMALL, solver="lsqr", iterations=it)
    reference.relocate(dataset.catalog, stations, model, workdir=tmp_path, **kw)
    assert "neg. elevation (set to 0) =    6" in (tmp_path / "hypoDD.log").read_text(
        errors="replace"
    )
    res = io.read_res(tmp_path / "hypoDD.res")
    events = io.read_events(tmp_path / "event.dat")
    sta = io.read_stations(tmp_path / "station.dat")
    arrays = io._event_columns(events)
    codes, columns = io._station_columns(sta)
    dt = _hypodd.parse_dt_ct((tmp_path / "dt.ct").read_text(), arrays["id"], codes)
    out = hypodd.relocate_arrays(
        arrays,
        columns,
        model,
        catalog_dt=dt,
        max_distance=200.0,
        min_obs_ct=4,
        solver="lsqr",
        iterations=it,
    )
    r = out["residuals"]
    port = pd.DataFrame(
        {
            "station": np.asarray(codes)[r["station"]],
            "id_1": arrays["id"][r["event_1"]],
            "id_2": arrays["id"][r["event_2"]],
            "kind": r["kind"],
            "port": r["residual"],
        }
    )
    merged = res.merge(port, on=["station", "id_1", "id_2", "kind"])
    assert len(merged) == len(res) == len(port) > 400
    on_deep = merged["station"].isin(np.asarray(codes)[deep])
    assert on_deep.sum() > 200
    # Residuals of about a second agree to a few ms (the oracle prints
    # them to 1e-6 ms, but computes in single precision).
    diff = (merged["residual"] - merged["port"]).abs()
    assert diff[on_deep].median() < 2e-3 and diff[~on_deep].median() < 2e-3
    assert merged["residual"].abs().median() > 0.2
    # Kept at 6 km, the deep stations would see different times.
    ev = arrays
    lat0, lon0 = ev["latitude"].mean(), ev["longitude"].mean()
    kx = 111.19 * np.cos(np.radians(lat0))
    rows = merged[on_deep]
    row_of = {int(i): k for k, i in enumerate(ev["id"])}
    a = rows["id_1"].map(row_of).to_numpy()
    b = rows["id_2"].map(row_of).to_numpy()
    s = rows["station"].map({c: k for k, c in enumerate(codes)}).to_numpy()
    phase = np.where(rows["kind"] == 4, "S", "P")

    def ddt(z):
        t = [
            hypodd.travel_times(
                model,
                phase,
                (ev["longitude"][e] - lon0) * kx,
                (ev["latitude"][e] - lat0) * 111.19,
                ev["depth"][e],
                (columns["longitude"][s] - lon0) * kx,
                (columns["latitude"][s] - lat0) * 111.19,
                z,
            )["time"]
            for e in (a, b)
        ]
        return t[0] - t[1]

    assert np.median(np.abs(ddt(6.0) - ddt(0.0))) > 0.1


def test_reference_argument_errors(noisy, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from aseis.core.programs import ProgramError
    from aseis.reference.hypodd import core as reference_core

    args = (noisy.catalog, noisy.inventory, noisy.model)
    with pytest.raises(ValueError, match="give cross_dt"):
        reference.relocate(*args, use_catalog=False)
    with pytest.raises(ValueError, match="solver must be"):
        reference.relocate(*args, solver="qr")
    dt = hypodd.catalog_differential_times(*args, min_links=2, min_observations=4)
    with pytest.raises(ValueError, match="no differential time data"):
        reference.relocate(*args, catalog_dt=dt.iloc[:0], workdir=tmp_path)
    monkeypatch.setattr(reference_core, "MAX_SVD_EVENTS", 5)
    with pytest.raises(ValueError, match="at most 5 events"):
        reference.relocate(*args, solver="svd")
    # A hypoDD run that writes no hypoDD.reloc is an error.
    monkeypatch.setattr(
        reference_core,
        "run_program",
        lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="failed"),
    )
    with pytest.raises(ProgramError):
        reference.relocate(*args, catalog_dt=dt, solver="lsqr")


def _oracle_dt_frame(path, catalog, inventory, model):
    """The oracle's dt.ct as a ``catalog_dt`` DataFrame (dt = TT1 - TT2, as
    printed: to 1 ms)."""
    inputs = collect(event_frame(catalog), inventory, model)
    events = pd.DataFrame({"id": inputs.events["id"]})
    d = io.read_dt_ct(path, events, pd.DataFrame({"code": inputs.codes}))
    row = pd.Index(inputs.events["id"])
    ids = np.asarray(inputs.event_ids, dtype=object)
    keys = np.asarray(inputs.station_keys, dtype=object).reshape(-1, 2)
    station = pd.Index(inputs.codes).get_indexer(d["station"])
    return pd.DataFrame(
        {
            "event_id_1": ids[row.get_indexer(d["id_1"])],
            "event_id_2": ids[row.get_indexer(d["id_2"])],
            "network": keys[station, 0],
            "station": keys[station, 1],
            "phase": d["phase"],
            "dt": d["travel_time_1"] - d["travel_time_2"],
            "weight": d["weight"],
        }
    )


@slow
def test_500_events_differ_only_through_the_differential_times(tmp_path):
    """500 events, all defaults (LSQR). The reference runs the original
    ph2dt, whose dt.ct prints differential times to 1 ms (the port keeps
    them unrounded: 0.4 ms RMS apart) and differs in 0.2% of its pairs at
    near-tie neighbours. Given the oracle's dt.ct, the port agrees with the
    oracle to 0.82 m horizontally and 1.61 m in depth (bounds 1.2 m and
    2.5 m: the depth is printed to 1 m). With its own differential times
    some poorly constrained depths move by up to 15 m; each event's
    difference must then be the move the port itself makes when given the
    oracle's dt.ct instead of its own, within the same bounds."""
    n = 500
    ds = make_synthetic_dataset(
        n_events=n,
        n_stations=30,
        pick_noise=0.01,
        event_radius_km=0.17 * n ** (1 / 3),
        seed=3,
    )
    args = (ds.catalog, ds.inventory, ds.model)
    reference.relocate(*args, workdir=tmp_path)
    events = io.read_events(tmp_path / "event.dat")
    oracle = io.read_reloc(tmp_path / "hypoDD.reloc").set_index("id")
    oracle = oracle.loc[events["id"]]
    assert len(oracle) == n
    own = hypodd.relocate_df(*args)
    same = hypodd.relocate_df(
        *args, catalog_dt=_oracle_dt_frame(tmp_path / "dt.ct", *args)
    )
    cos = np.cos(np.radians(oracle["latitude"].mean()))

    def apart(a, b_lat, b_lon, b_depth):
        dh = np.hypot(
            (a["latitude"].to_numpy() - b_lat) * 111195.0,
            (a["longitude"].to_numpy() - b_lon) * 111195.0 * cos,
        )
        return dh, a["depth"].to_numpy() - b_depth

    o = (oracle["latitude"].to_numpy(), oracle["longitude"].to_numpy())
    o_depth = oracle["depth"].to_numpy() * 1000.0
    h, z = apart(same, *o, o_depth)
    assert np.isfinite(h).all() and np.isfinite(z).all()
    assert h.max() < 1.2 and np.abs(z).max() < 2.5, (h.max(), np.abs(z).max())
    h, z = apart(own, *o, o_depth)
    moved_h, moved_z = apart(
        own,
        same["latitude"].to_numpy(),
        same["longitude"].to_numpy(),
        same["depth"].to_numpy(),
    )
    assert np.isfinite(h).all() and np.isfinite(z).all()
    # The cause, per event: the port's own move between the two inputs.
    assert (h <= moved_h + 1.2).all()
    assert (np.abs(z - moved_z) < 2.5).all()
    # The input matters: some events move by several metres.
    assert np.abs(moved_z).max() > 5.0
