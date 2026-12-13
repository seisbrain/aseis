"""
The rewrite against the original NonLinLoc (``aseis.reference.nonlinloc``):
locations, travel-time grids and every file the original programs write
(grids, control file, observations, hyp and scatter files), read and
written back by :mod:`aseis.nonlinloc`.

All rewrite travel times here come from the default fast-marching solver;
the original's come from Grid2Time (Podvin-Lecomte).
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pytest
from aseis._aseis import nonlinloc as _nll
from conftest import requires_reference
from nll_helpers import epicentral_km, is_mapped

from aseis import nonlinloc as nll
from aseis.reference.nonlinloc import locate as reference_locate
from aseis.testing import make_synthetic_dataset

pytestmark = requires_reference("Vel2Grid", "Grid2Time", "NLLoc")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """The original programs on a synthetic dataset; their files are kept."""
    ds = make_synthetic_dataset()
    wd = tmp_path_factory.mktemp("nll")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cat = reference_locate(ds.catalog, ds.inventory, ds.model, workdir=wd)
    return ds, cat, wd


def hyp_files(wd: Path) -> list[Path]:
    files = sorted(p for p in (wd / "loc").glob("aseis.2*.grid0.loc.hyp"))
    assert len(files) == 6
    return files


def test_catalog_locations_match(run):
    """``locate`` with its own grids (fast marching) against the original
    (Grid2Time) on the same picks: within 0.1 km horizontally, 0.15 km in
    depth (measured: 0.112 km for the shallowest event) and 0.03 s. Oct-tree
    sampling of nearly flat pdfs and the solvers' travel-time differences
    (up to 6e-3 relative in 2D grids, see grids.rs) bound the agreement."""
    ds, ref, _ = run
    new = nll.locate(ds.catalog, ds.inventory, ds.model)
    oriented = 0
    for a, b in zip(ref, new, strict=True):
        oa, ob = a.preferred_origin(), b.preferred_origin()
        assert ob.comments[0].text.startswith("NonLinLoc (aseis)")
        assert epicentral_km(oa.latitude, oa.longitude, ob.latitude, ob.longitude) < 0.1
        assert abs(oa.depth - ob.depth) < 150.0
        assert abs(oa.time - ob.time) < 0.03
        assert len(oa.arrivals) == len(ob.arrivals) == 32
        assert {x.pick_id for x in oa.arrivals} == {x.pick_id for x in ob.arrivals}
        assert ob.quality.used_phase_count == oa.quality.used_phase_count
        assert ob.quality.used_station_count == oa.quality.used_station_count
        assert ob.quality.azimuthal_gap == pytest.approx(
            oa.quality.azimuthal_gap, abs=1.0
        )
        assert ob.quality.minimum_distance == pytest.approx(
            oa.quality.minimum_distance, abs=2e-3
        )
        assert ob.quality.standard_error == pytest.approx(
            oa.quality.standard_error, abs=0.01
        )
        ea = oa.origin_uncertainty.confidence_ellipsoid
        eb = ob.origin_uncertainty.confidence_ellipsoid
        # obspy's hyp reader (used by the reference wrapper) leaves the
        # ellipsoid in km; QuakeML and the rewrite use m.
        assert eb.semi_major_axis_length == pytest.approx(
            1000 * ea.semi_major_axis_length, rel=0.35
        )
        assert eb.semi_minor_axis_length == pytest.approx(
            1000 * ea.semi_minor_axis_length, rel=0.35
        )
        assert ob.depth_errors.uncertainty == pytest.approx(
            oa.depth_errors.uncertainty, rel=0.35
        )
        # horizontal ellipse: its covariance within 20% (Frobenius norm,
        # measured 15%); its azimuth (an axis: modulo 180 deg) within 10
        # deg where both ellipses have axis ratios of at least 1.25
        # (measured 7.3 deg). Rounder ellipses (ratios 1.1-1.2 here) turn
        # a covariance change of a few percent into tens of degrees.
        ua, ub = oa.origin_uncertainty, ob.origin_uncertainty
        ca, cb = _horizontal_covariance(ua), _horizontal_covariance(ub)
        assert np.linalg.norm(cb - ca) < 0.2 * np.linalg.norm(ca)
        if min(_axis_ratio(ua), _axis_ratio(ub)) >= 1.25:
            oriented += 1
            assert (
                _axial(
                    ua.azimuth_max_horizontal_uncertainty,
                    ub.azimuth_max_horizontal_uncertainty,
                )
                < 10.0
            )
        # major axis direction (an axis), measured within 5 deg
        assert _axis_angle(ea, eb) < 8.0
    assert oriented == 2


def _axis_ratio(u) -> float:
    return u.max_horizontal_uncertainty / u.min_horizontal_uncertainty


def _horizontal_covariance(u) -> np.ndarray:
    """East-north covariance (m^2) of a QuakeML horizontal ellipse."""
    az = np.radians(u.azimuth_max_horizontal_uncertainty)
    major = np.array([np.sin(az), np.cos(az)])
    minor = np.array([-major[1], major[0]])
    return u.max_horizontal_uncertainty**2 * np.outer(
        major, major
    ) + u.min_horizontal_uncertainty**2 * np.outer(minor, minor)


def _axial(a: float, b: float, period: float = 180.0) -> float:
    d = (a - b) % period
    return min(d, period - d)


def _axis_angle(ea, eb) -> float:
    """Angle (deg) between the major axes of two QuakeML ellipsoids."""

    def axis(e):
        az, pl = np.radians(e.major_axis_azimuth), np.radians(e.major_axis_plunge)
        return np.array([np.cos(pl) * np.sin(az), np.cos(pl) * np.cos(az), np.sin(pl)])

    return math.degrees(math.acos(min(1.0, abs(float(axis(ea) @ axis(eb))))))


def test_catalog_errors_match(run):
    """Latitude and longitude errors in degrees against the original's:
    within 10% per event and 5% on average (measured 9.0% and 3.4%; the
    swapped axis differs by 14% and 7.3%). obspy's hyp reader divides the
    longitude error by km per degree without cos(latitude), so the
    original's value is compared with ours times cos(latitude). The
    ellipsoid rotation of ``legacy_nonlinloc`` (the original's formula)
    matches within 12 deg modulo 180 (measured 6.9) where it is defined
    well: the major axis is not within 5 deg of vertical (there rotation
    trades with azimuth) and the intermediate axis is at least 15% longer
    than the minor one (the rotation orients those two; measured 31 deg
    apart at 10%)."""
    ds, ref, _ = run
    new = nll.locate(ds.catalog, ds.inventory, ds.model)
    legacy = nll.locate(ds.catalog, ds.inventory, ds.model, legacy_nonlinloc=True)
    logs = []
    checked = 0
    for a, b, c in zip(ref, new, legacy, strict=True):
        oa, ob, oc = a.preferred_origin(), b.preferred_origin(), c.preferred_origin()
        cos = math.cos(math.radians(ob.latitude))
        pairs = [
            (oa.latitude_errors.uncertainty, ob.latitude_errors.uncertainty),
            (oa.longitude_errors.uncertainty, ob.longitude_errors.uncertainty * cos),
        ]
        for x, y in pairs:
            assert y == pytest.approx(x, rel=0.1)
            logs.append(abs(math.log(y / x)))
        ea = oa.origin_uncertainty.confidence_ellipsoid
        ec = oc.origin_uncertainty.confidence_ellipsoid
        distinct = min(
            e.semi_intermediate_axis_length / e.semi_minor_axis_length for e in (ea, ec)
        )
        if abs(ea.major_axis_plunge) < 85.0 and distinct >= 1.15:
            checked += 1
            assert _axial(ea.major_axis_rotation, ec.major_axis_rotation) < 12.0
    assert np.mean(logs) < 0.05
    assert checked == 1


def test_locations_with_the_original_files_match_the_hyp_files(run):
    """``locate_arrays`` on the original's memory-mapped float32 grids,
    observation file and control file finds the original's
    maximum-likelihood hypocenter and origin time (same grids, same oct-tree
    subdivision), and its statistics within the scatter sampling error."""
    _, _, wd = run
    inputs = nll.control_inputs(wd / "nll_P.in")
    kw = dict(inputs["locate"])
    search = (kw.pop("search_shape"), kw.pop("search_origin"), kw.pop("search_spacing"))
    obs = nll.parse_obs(
        wd / "aseis.obs", qual2err=inputs["qual2err"], phase_ids=inputs["phase_ids"]
    )
    grids = [nll.read_grid(p) for p in sorted((wd / "time").glob("*.time.hdr"))]
    assert len(grids) == 32 and all(is_mapped(g.data) for g in grids)
    assert all(g.data.dtype == np.float32 and not g.data.flags.writeable for g in grids)
    res = nll.locate_arrays(
        obs["station"],
        obs["phase"],
        obs["time"],
        obs["error"],
        obs["offsets"],
        grids,
        search,
        weight=obs["weight"],
        _debug_input_addresses=True,
        **kw,
    )
    addresses = res.pop("_input_addresses")
    for g, address in zip(grids, addresses["grid_times"], strict=True):
        assert address == _nll._data_address(g.data)
    assert list(res["status"]) == [0] * 6
    for row, path in enumerate(hyp_files(wd)):
        (h,) = nll.parse_hyp(path)
        v = h["values"]
        assert h["status"] == "LOCATED"
        hypo = res["hypocenter"][row]
        np.testing.assert_allclose(
            hypo, [v["HYPOCENTER.x"], v["HYPOCENTER.y"], v["HYPOCENTER.z"]], atol=1e-3
        )
        assert res["origin_time"][row] == pytest.approx(h["origin_time"], abs=1e-3)
        assert res["latitude"][row] == pytest.approx(v["GEOGRAPHIC.Lat"], abs=1e-5)
        assert res["rms"][row] == pytest.approx(v["QUALITY.RMS"], rel=1e-3)
        assert res["used_phase_count"][row] == v["QUALITY.Nphs"]
        sd = np.sqrt([v["STATISTICS.CovXX"], v["STATISTICS.YY"], v["STATISTICS.ZZ"]])
        expect = [v["STATISTICS.ExpectX"], v["STATISTICS.Y"], v["STATISTICS.Z"]]
        assert np.all(np.abs(res["expectation"][row] - expect) <= 0.2 * sd)
        np.testing.assert_allclose(np.diag(res["covariance"][row]), sd**2, rtol=0.3)
        ph = h["phases"]
        sel = res["arrival_event"] == row
        assert sel.sum() == len(ph["station"]) == 32
        # hyp phases are in distance order; match them by station and phase
        picks = res["arrival_pick"][sel]
        keys = [(obs["station"][k], obs["phase"][k]) for k in picks]
        order = [
            keys.index(key) for key in zip(ph["station"], ph["phase"], strict=True)
        ]
        np.testing.assert_allclose(
            res["arrival_residual"][sel][order], ph["residual"], atol=2e-3
        )
        np.testing.assert_allclose(
            res["arrival_distance"][sel][order], ph["distance"], atol=1e-3
        )
        dip = res["arrival_takeoff_angle"][sel][order]
        assert np.all(np.isfinite(dip)) and np.all(np.isfinite(ph["takeoff_angle"]))
        np.testing.assert_allclose(dip, ph["takeoff_angle"], atol=0.11)


def test_travel_times_match_grid2time(run):
    """Fast-marching 2D grids against Grid2Time's at random points of the
    search volume: ``|dt| / (1 + t) < 8e-3`` (the 2D bound of grids.rs,
    6e-3, plus interpolation), mean below 2e-3; take-off angles within 5
    degrees at 98% of the points (angles at layer interfaces differ more,
    see PORTING.md)."""
    ds, _, wd = run
    ref = {
        (g.source.label, g.phase): g
        for g in map(nll.read_grid, sorted((wd / "time").glob("*.time.hdr")))
    }
    proj = next(iter(ref.values())).projection
    new = nll.travel_time_grids(
        ds.inventory,
        ds.model,
        projection=proj,
        max_distance=130.0,
        top=-1.0,
        max_depth=40.0,
    )
    assert {(g.source.label, g.phase) for g in new} == set(ref)
    rng = np.random.default_rng(0)
    x, y, z = (
        rng.uniform(-40, 40, 400),
        rng.uniform(-40, 40, 400),
        rng.uniform(0, 30, 400),
    )
    rel, dangle = [], []
    for g in new:
        r = ref[(g.source.label, g.phase)]
        assert g.source.x == pytest.approx(r.source.x, abs=1e-3)
        a = g.travel_time(x, y, z, with_angles=True)
        b = r.travel_time(x, y, z, with_angles=True)
        assert np.all(np.isfinite(a["time"])) and np.all(np.isfinite(b["time"]))
        rel.append(np.abs(a["time"] - b["time"]) / (1 + b["time"]))
        dangle.append(np.abs(a["takeoff_angle"] - b["takeoff_angle"]))
    rel, dangle = np.concatenate(rel), np.concatenate(dangle)
    assert rel.max() < 8e-3 and rel.mean() < 2e-3, (rel.max(), rel.mean())
    assert np.all(np.isfinite(dangle))
    assert np.mean(dangle < 5.0) > 0.98, np.percentile(dangle, [50, 98, 100])


def test_grid_files_round_trip(run, tmp_path):
    """Original model, time and angle grids are read (memory-mapped or not)
    and written back byte for byte. Grid2Time writes 2D grids with the
    buffer of its 2-sheet computation grid; the header's single sheet is
    the first half, and only that is written back."""
    _, _, wd = run
    paths = [
        wd / "model" / "layer.P.mod",
        wd / "time" / "layer.S.XX_S003_--.time",
        wd / "time" / "layer.S.XX_S003_--.angle",
    ]
    for path in paths:
        g = nll.read_grid(path)
        assert is_mapped(g.data)
        h = nll.parse_grid_header(path.with_name(path.name + ".hdr"))
        assert g.shape == tuple(h["shape"])
        out = g.write(tmp_path / path.name)
        written = out.with_name(out.name + ".buf").read_bytes()
        assert len(written) == 4 * g.data.size
        assert (
            path.with_name(path.name + ".buf").read_bytes()[: len(written)] == written
        )
        assert (
            out.with_name(out.name + ".hdr").read_text()
            == path.with_name(path.name + ".hdr").read_text()
        )
        loaded = nll.read_grid(str(path) + ".buf", mmap=False)
        assert not is_mapped(loaded.data)
        np.testing.assert_array_equal(loaded.data, g.data)
    model = nll.read_grid(paths[0])
    assert model.grid_type == "SLOW_LEN" and model.source is None
    angles = nll.read_grid(paths[2])
    az, dip, q = angles.angle_values()
    assert np.all((q >= 0) & (q <= 10)) and (q > 0).mean() > 0.9
    # Edge nodes hold NonLinLoc's null angles (azimuth 400, dip 200),
    # unpacked as NaN.
    assert np.all((dip[q > 0] >= 0) & (dip[q > 0] <= 180))
    assert np.all(np.isnan(dip[q == 0])) and np.all(np.isnan(az[q == 0]))
    words = angles.data.view(np.uint32)
    assert np.all(words[q == 0] == (4000 << 16) | (2000 * 16))


def test_control_file_round_trip(run):
    _, _, wd = run
    text = (wd / "nll_P.in").read_text()
    statements = nll.parse_control(text=text)
    keywords = [k for k, _ in statements]
    assert keywords.count("LAYER") == 4 and keywords.count("GTSRCE") == 16
    assert nll.parse_control(text=nll.format_control(statements)) == statements
    assert dict(statements)["LOCGRID"]["save"] == "SAVE"
    inputs = nll.control_inputs(str(wd / "nll_P.in"))
    assert inputs["mode"] == "2D" and inputs["angles"] is True
    assert inputs["station_xyz"].shape == (16, 3)


def test_observations_match_the_catalog(run):
    ds, _, wd = run
    obs = nll.parse_obs(wd / "aseis.obs")
    assert list(np.diff(obs["offsets"])) == [32] * 6
    assert obs["public_id"] == [str(i) for i in range(1, 7)]
    picks = sorted(
        (p.time.timestamp, p.phase_hint) for e in ds.catalog for p in e.picks
    )
    got = sorted(zip(obs["time"], obs["phase"], strict=True))
    np.testing.assert_allclose([t for t, _ in got], [t for t, _ in picks], atol=1e-4)
    assert [p for _, p in got] == [p for _, p in picks]


def test_hyp_and_scatter_files(run, tmp_path):
    """Hyp files parse to the reference catalog; scatter files to samples
    whose mean is the hyp expectation; both are written back exactly."""
    _, ref, wd = run
    for event, path in zip(ref, hyp_files(wd), strict=True):
        (h,) = nll.parse_hyp(text=path.read_text())
        o = event.preferred_origin()
        assert h["values"]["GEOGRAPHIC.Lat"] == pytest.approx(o.latitude, abs=1e-6)
        assert h["values"]["HYPOCENTER.z"] * 1000 == pytest.approx(o.depth, abs=1.0)
        assert h["origin_time"] == pytest.approx(o.time.timestamp, abs=1e-3)
        assert h["text"]["SIGNATURE"].startswith("aseis")
        ph = h["phases"]
        assert len(ph["station"]) == 32 and np.all(np.isfinite(ph["residual"]))
        scat = path.with_suffix(".scat")
        prob_max, samples = nll.read_scatter(scat)
        # LOCSEARCH asks for 1000 samples; the oct-tree draws about that many
        assert 900 < len(samples) <= 1000 and np.all(np.isfinite(samples))
        v = h["values"]
        sd = math.sqrt(v["STATISTICS.ZZ"])
        assert samples[:, 2].mean() == pytest.approx(v["STATISTICS.Z"], abs=0.2 * sd)
        nll.write_scatter(tmp_path / "x.scat", samples, prob_max)
        assert (tmp_path / "x.scat").read_bytes() == scat.read_bytes()
    # The summary file holds every event.
    events = nll.parse_hyp(wd / "loc" / "aseis.sum.grid0.loc.hyp")
    assert len(events) == 6 and all(e["status"] == "LOCATED" for e in events)
