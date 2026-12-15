"""NonLinLoc's travel-time grids as xarray grids (:mod:`aseis.core.grid`);
grid files, projections and interpolation themselves are tested in
``tests/core``."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from nll_helpers import PROJECTION, is_mapped, small_grids

from aseis import nonlinloc as nll
from aseis.core import grid as G
from aseis.core.proj import Projection


def test_computed_grids_follow_the_grid_convention():
    """One Dataset per station and phase, keyed ``(label, phase)``: 2D grids
    by distance and depth with the header's x axis kept, angles packed,
    the projection and source in the attrs."""
    grids = small_grids()
    assert len(grids) == 16 and all(isinstance(k, tuple) for k in grids)
    ds = grids["XX_S01_--", "P"]
    assert isinstance(ds, xr.Dataset) and set(ds.data_vars) == {"time", "angles"}
    G.check_grid(ds)
    t, a = ds["time"], ds["angles"]
    assert t.dims == ("distance", "depth") and t.attrs["grid_type"] == "TIME2D"
    assert a.attrs["grid_type"] == "ANGLE2D" and a.dtype == np.float32
    assert t.attrs["station"] == "XX_S01_--" and t.attrs["phase"] == "P"
    assert (t.attrs["x0"], t.attrs["dx"]) == (0.0, 0.5)
    assert G.projection_of(ds) == PROJECTION
    assert ds.attrs["nll_transform"] == PROJECTION.transform
    sx, sy = PROJECTION.to_xy(*_station_latlon(1))
    np.testing.assert_allclose(t.attrs["source"][:2], [sx, sy], atol=1e-9)
    # Rust's arrays are moved into numpy, not copied
    for v in (t.values, a.values):
        assert not v.flags.owndata and v.base is not None
    three = small_grids("3D", grid_spacing=1.0, angles=False)
    t3 = three["XX_S01_--", "S"]
    assert isinstance(t3, xr.DataArray) and t3.dims == ("x", "y", "depth")
    assert "x0" not in t3.attrs and t3.attrs["grid_type"] == "TIME"


def _station_latlon(i: int):
    from nll_helpers import stations

    s = stations().iloc[i]
    return s["latitude"], s["longitude"]


def test_travel_times_and_angles_of_computed_grids():
    """2D grids are read by distance from the station; angles come with
    them. A homogeneous top layer (5 km/s): t = r / 5 near the station."""
    g = small_grids()["XX_S01_--", "P"]
    sx, sy, _ = g.attrs["source"]
    t = G.travel_time(
        g,
        sx + np.array([1.0, 0.0, -2.0]),
        sy + np.array([0.0, 2.0, 0.0]),
        [1.0, 2.0, 3.0],
    )
    np.testing.assert_allclose(
        t, np.hypot([1.0, 2.0, 2.0], [1.0, 2.0, 3.0]) / 5.0, rtol=0.02
    )
    out = G.travel_time(g, [sx + 3.0], [sy], [3.0], with_angles=True)
    # the angle at the event (3 km down, 3 km away) of the ray to the
    # station: 45 degrees from the upward vertical
    assert out["takeoff_angle"][0] == pytest.approx(135.0, abs=3.0)
    # 2D angle grids store a flag; travel_time resolves it from the
    # geometry: the ray at the event heads toward the station (rectangular
    # frame, clockwise from y)
    around = G.travel_time(
        g,
        sx + np.array([3.0, 0.0, -3.0, 0.0]),
        sy + np.array([0.0, 3.0, 0.0, -3.0]),
        np.full(4, 3.0),
        with_angles=True,
    )
    np.testing.assert_allclose(around["ray_azimuth"], [270.0, 180.0, 90.0, 0.0])
    assert np.isnan(G.travel_time(g, sx + 500.0, sy, 3.0))


def test_time_grids_with_angles_round_trip(tmp_path):
    """Grid2Time file names: phase from the name, angle grid attached."""
    g = small_grids()["XX_S02_--", "S"]
    root = tmp_path / "m.S.XX_S02_--.time"
    G.write_grid(root, g)
    back = G.read_grid(root)
    assert back.attrs["phase"] == "S" and back["time"].attrs["grid_type"] == "TIME2D"
    assert back.attrs["station"] == "XX_S02_--"
    # %f in the header
    np.testing.assert_allclose(back.attrs["source"], g.attrs["source"], atol=1e-6)
    assert is_mapped(back["time"].values) and is_mapped(back["angles"].values)
    np.testing.assert_array_equal(
        back["angles"].values.view(np.uint32), g["angles"].values.view(np.uint32)
    )
    pts = (np.array([0.0, 3.0]), np.array([1.0, -2.0]), np.array([4.0, 6.0]))
    a = G.travel_time(back, *pts, with_angles=True)
    b = G.travel_time(g, *pts, with_angles=True)
    for k in a:
        np.testing.assert_allclose(a[k], b[k], atol=1e-5)
    # without the angle file
    (tmp_path / "m.S.XX_S02_--.angle.hdr").unlink()
    alone = G.read_grid(root, phase="P")
    assert isinstance(alone, xr.DataArray) and alone.attrs["phase"] == "P"


def test_header_functions():
    text = nll.format_grid_header(
        [1, 3, 4],
        [0, 0, -1],
        [0.5, 0.5, 0.5],
        "TIME2D",
        source=("STA", 1.0, 2.0, -0.5),
        projection="SIMPLE 40 -120 0",
    )
    assert text == nll.format_grid_header(
        [1, 3, 4],
        [0, 0, -1],
        [0.5, 0.5, 0.5],
        "TIME2D",
        source=("STA", 1.0, 2.0, -0.5),
        projection=Projection.from_trans("SIMPLE 40 -120 0"),
    )
    h = nll.parse_grid_header(text=text)
    assert list(h["shape"]) == [1, 3, 4] and h["float_type"] == "FLOAT"
    assert h["source"] == ("STA", 1.0, 2.0, -0.5)
    assert h["projection"].kind == "simple"
    assert h["transform"].startswith("TRANSFORM  SIMPLE")
    assert (
        nll.parse_grid_header(text=text.replace(h["transform"], "TRANSFORM  NONE"))[
            "projection"
        ]
        is None
    )
    with pytest.raises(ValueError):
        nll.parse_grid_header(text="1 2")
    with pytest.raises(ValueError, match="NonLinLoc"):
        nll.format_grid_header(
            [1, 1, 1],
            [0, 0, 0],
            [1, 1, 1],
            "VELOCITY",
            projection=Projection.from_proj("tmerc", "WGS84", 40, -120),
        )


def test_null_angles_are_nan():
    """Edge nodes have NonLinLoc's null angles; every reader reports NaN."""
    t = small_grids()["XX_S01_--", "P"]
    u = G.unpack_angles(t)
    az, dip, q = (u[k].values for k in ("azimuth_flag", "dip", "quality"))
    null = np.isnan(dip)
    assert null[0, :].all() and null[-1, :].all() and null[:, -1].all()
    assert np.isnan(az[null]).all() and (q[null] == 0).all()
    assert not null[1:-1, 1:-1].any()
    # round trip: NaN packs to the null word
    back = G.pack_angles(az, dip, q)
    np.testing.assert_array_equal(
        back.view(np.uint32), t["angles"].values.view(np.uint32)
    )
    # take-off angles at an edge node and outside the grid
    sx, sy, _ = t.attrs["source"]
    reach = float(t["distance"].values[-1])
    out = G.travel_time(
        t,
        [sx + reach, sx + 2 * reach, sx + 3.0],
        [sy, sy, sy],
        [5.0, 5.0, 5.0],
        with_angles=True,
    )
    assert np.isfinite(out["time"][0]) and np.isnan(out["time"][1])
    assert (
        np.isnan(out["takeoff_angle"][:2]).all()
        and np.isnan(out["ray_azimuth"][:2]).all()
    )
    assert (out["ray_quality"][:2] == 0).all()
    assert np.isfinite(out["takeoff_angle"][2]) and out["ray_quality"][2] > 0
