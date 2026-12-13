"""
The catalog API of :mod:`aseis.nonlinloc` (:func:`locate`): picks and
station coordinates in, new preferred origins out. All ObsPy event
handling of the module lives here, so it can move to the shared event
tables of :mod:`aseis.core` in one swap.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence

import numpy as np
from obspy import Catalog, UTCDateTime
from obspy.core.event import (
    Comment,
    ConfidenceEllipsoid,
    Event,
    OriginQuality,
    OriginUncertainty,
    QuantityError,
)
from obspy.geodetics import kilometers2degrees

from aseis.core.events import (
    attach_origin,
    make_arrival,
    make_origin,
    pick_table,
)
from aseis.core.stations import StationLookup, StationsLike
from aseis.core.velocity import VelocityModel
from aseis.nonlinloc._grid import Grid, Projection, as_projection
from aseis.nonlinloc.core import (
    DEFAULTS,
    DROP_REASONS,
    PROGRAM,
    REASONS,
    STATUS,
    EventSkippedWarning,
    LocationFailedWarning,
    PickSkippedWarning,
    _centre_projection,
    _default,
    _station_rows,
    _warn,
    locate_arrays,
    station_label,
    stream_id,
    travel_time_grids,
)

KM_PER_DEG = 111.19492664455873

#: Keywords of :func:`aseis.reference.nonlinloc.locate` and their names here.
RENAMED = {
    "margin_km": "margin",
    "max_depth_km": "max_depth",
    "octtree": "octree (with num_scatter for the scatter count)",
    "default_uncertainty": "pick_uncertainty",
}


def _renamed_keywords(func):
    """Raise a TypeError naming the replacement of a renamed keyword."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        old = sorted(k for k in kwargs if k in RENAMED)
        if old:
            raise TypeError(
                f"{func.__name__}() keyword {old[0]!r} is now {RENAMED[old[0]]!r}"
            )
        return func(*args, **kwargs)

    return wrapper


def _search_grid(xy_points, z_top, max_depth, margin, spacing):
    xs, ys = xy_points
    x0 = math.floor((min(xs) - margin) / spacing) * spacing
    y0 = math.floor((min(ys) - margin) / spacing) * spacing
    nx = math.ceil((max(xs) + margin - x0) / spacing) + 1
    ny = math.ceil((max(ys) + margin - y0) / spacing) + 1
    nz = math.ceil((max_depth - z_top) / spacing - 1e-9) + 1
    return [nx, ny, nz], [x0, y0, z_top], [spacing] * 3


def _positive(name: str, value) -> float:
    v = float(value)
    if not (math.isfinite(v) and v > 0):
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return v


def _projection(grids, projection: Projection | None) -> Projection | None:
    """
    The map projection of a location: that of the grids, which must agree
    with each other and with ``projection``. Catalogs need latitudes and
    longitudes, so grids without one (``TRANSFORM NONE``) need
    ``projection``, and ``NONE`` itself is refused.
    """
    if projection is not None and projection.name == "NONE":
        raise ValueError("locating a catalog needs a map projection, not NONE")
    if grids is None:
        return projection
    found = {"NONE" if g.projection is None else g.projection.trans for g in grids}
    if len(found) > 1:
        raise ValueError(
            "the grids use different projections (NONE: no projection): "
            f"{sorted(found)}"
        )
    (trans,) = found or {"NONE"}
    if trans == "NONE":
        if projection is None:
            raise ValueError(
                "the grids have no map projection (TRANSFORM NONE); give projection="
            )
        return projection
    if projection is not None and projection.trans != trans:
        raise ValueError(
            f"projection {projection.trans!r} is not that of the grids ({trans!r})"
        )
    return as_projection(trans)


def _known_phases(grids, phase_ids) -> set[str]:
    """Phase codes NLLoc resolves: those of the grids and phase ids."""
    ids = DEFAULTS["phase_ids"] if phase_ids is None else phase_ids
    return {g.phase for g in grids} | {c for p, codes in ids for c in (p, *codes)}


def _check_parameters(search_grid, params: dict) -> None:
    """Validate the location parameters by a call without events."""
    empty = np.zeros(0)
    grid = search_grid if search_grid is not None else ([2, 2, 2], [0.0] * 3, [1.0] * 3)
    locate_arrays([], [], empty, empty, np.zeros(1, np.int64), [], grid, **params)


def _event_copy(event: Event) -> Event:
    """
    A new Event sharing every child object (picks, magnitudes...) with
    ``event``, with its own ``origins`` list. ``copy.copy`` would re-scope
    every resource id of the event (milliseconds per event), which shared
    children do not need.
    """
    new = Event.__new__(type(event))
    new.__dict__.update(event.__dict__)
    new.__dict__["origins"] = list(event.origins)
    return new


def _copy_catalog(catalog: Catalog) -> Catalog:
    return Catalog(
        events=[_event_copy(e) for e in catalog],
        resource_id=catalog.resource_id,
        description=catalog.description,
        comments=list(catalog.comments),
        creation_info=catalog.creation_info,
    )


def _collect(catalog: Catalog, stations: StationsLike, uncertainty: float):
    """Usable picks per event position, station coordinates and skips."""
    picks = pick_table(catalog)
    lookup = StationLookup(stations)
    rows, labels, missing = [], {}, []
    for r in picks.itertuples(index=False):
        if r.time is None:
            missing.append(f"{r.pick_id} (no time)")
            continue
        c = lookup.get(r.network, r.station, r.location, r.channel)
        if c is None:
            missing.append(
                f"{r.network}.{r.station}.{r.location}.{r.channel} (no coordinates)"
            )
            continue
        label = station_label(r.network, r.station, r.location)
        labels.setdefault(
            label,
            (
                float(c.latitude),
                float(c.longitude),
                -(float(c.elevation) - float(c.depth or 0.0)) / 1000.0,
            ),
        )
        u = r.uncertainty
        error = u if u is not None and np.isfinite(u) and u > 0 else uncertainty
        rows.append((r, label, error))
    events = {}
    for row in rows:
        events.setdefault(row[0].event_index, []).append(row)
    return events, labels, sorted(set(missing))


@_renamed_keywords
def locate(
    catalog: Catalog,
    stations: StationsLike,
    velocity_model: VelocityModel | None = None,
    *,
    grids: Sequence[Grid] | None = None,
    projection=None,
    search_grid=None,
    grid_spacing: float | None = None,
    search_spacing: float | None = None,
    margin: float | None = None,
    max_depth: float | None = None,
    pick_uncertainty: float | None = None,
    solver: str | None = None,
    search: str | None = None,
    octree=None,
    num_scatter: int | None = None,
    method: str | None = None,
    sigma_time: float | None = None,
    correlation_length: float | None = None,
    gau2=None,
    min_phases: int | None = None,
    max_phases: int | None = None,
    min_s_phases: int | None = None,
    max_station_distance: float | None = None,
    min_station_distance: float | None = None,
    duplicates: str | None = None,
    angles: bool | None = None,
    phase_ids=None,
    delays=None,
    exclude=None,
    seed: int | None = None,
    keep_scatter: bool | None = None,
    keep_pdf: bool | None = None,
    legacy_nonlinloc: bool | None = None,
    inplace: bool = False,
    return_arrays: bool = False,
):
    """
    Locate the events of a catalog (NLLoc).

    Travel times come from ``grids`` (e.g. :func:`travel_time_grids` or
    :func:`read_grid` of Grid2Time files, labelled ``NET_STA_LOC``) or
    are computed from ``velocity_model`` for the picked stations (2D
    grids, default solver; see :func:`travel_time_grids` for how its
    times compare with NonLinLoc's). Each event's P and S picks are
    located by oct-tree search on a grid covering all ``stations`` plus
    ``margin`` km, down to ``max_depth`` km. The search grid, projection
    and depths depend only on the stations and parameters, so an event
    gets the same location alone or with others (events outside the grid
    end on its boundary and are rejected). Parameters that are None take
    their value from :data:`DEFAULTS`.

    Parameters
    ----------
    catalog
        Events with P and S picks (phase hints P, Pg, Pn, S, ...).
    stations
        Inventory or DataFrame with the coordinates of the picked channels.
    velocity_model
        Layered model (depths km below sea level), if ``grids`` is None.
    grids
        Travel-time grids; their projection is used.
    projection
        :class:`Projection` or TRANS string; by default that of the grids
        or azimuthal equidistant around ``stations``.
    search_grid
        ``(shape, origin, spacing)`` of the search grid (km, depth below
        sea level), instead of the automatic one.
    grid_spacing, search_spacing
        Node spacing (km) of computed travel-time grids and of the
        search grid.
    margin
        Horizontal margin (km) of the search grid around the stations.
    max_depth
        Bottom (km below sea level) of the search grid; by default
        ``DEFAULTS["max_depth"]``, or with ``grids`` the bottom of the
        shallowest grid. With ``grids`` the automatic search grid also
        starts no higher than the grids; its horizontal extent is not
        reduced, so the grids must reach it (as those of
        :func:`travel_time_grids` with the same ``margin`` do); picks of
        smaller grids are dropped as ``grid_too_small`` with a
        :class:`PickSkippedWarning`.
    pick_uncertainty
        Error (s) of picks without a time uncertainty.
    solver
        Solver of computed travel-time grids, ``"fmm"`` or ``"plfd"`` (see
        :func:`travel_time_grids`).
    search, octree, num_scatter, method, sigma_time, correlation_length, \
gau2, min_phases, max_phases, min_s_phases, max_station_distance, \
min_station_distance, duplicates, angles, phase_ids, delays, exclude, \
seed, keep_scatter, keep_pdf, legacy_nonlinloc
        Location parameters, as in :func:`locate_arrays`. The random
        stream of each event is :func:`stream_id` of its resource id.
    inplace
        Add the origins to the events of ``catalog`` instead of to
        copies. The copies are shallow: they share picks, magnitudes and
        other children with the input, and only their origin lists differ.
    return_arrays
        Also return the result of :func:`locate_arrays` (pdf, scatter...).

    Returns
    -------
    The catalog (a new one unless ``inplace``) in which each located event
    has a new preferred origin: time, latitude, longitude and depth (m) of
    the maximum-likelihood point; errors from the covariance; the 68%
    confidence ellipsoid (m); quality (phase and station counts, RMS,
    gaps, distances in degrees); arrivals linked to the picks (residual,
    posterior weight, distance in degrees, azimuth, take-off angle from
    down, station correction); and comments with the search summary and
    the rectangular coordinates. Events not located keep their origins
    and are listed in one :class:`LocationFailedWarning`. With
    ``return_arrays`` returns ``(catalog, arrays)``;
    ``arrays["event_index"]`` maps result rows to catalog positions.
    """
    # parameters first, so errors come before any work on the catalog
    params = {
        "search": search,
        "octree": octree,
        "num_scatter": num_scatter,
        "method": method,
        "sigma_time": sigma_time,
        "correlation_length": correlation_length,
        "gau2": gau2,
        "min_phases": min_phases,
        "max_phases": max_phases,
        "min_s_phases": min_s_phases,
        "max_station_distance": max_station_distance,
        "min_station_distance": min_station_distance,
        "duplicates": duplicates,
        "angles": angles,
        "phase_ids": phase_ids,
        "delays": delays,
        "exclude": exclude,
        "seed": seed,
        "keep_scatter": keep_scatter,
        "keep_pdf": keep_pdf,
        "legacy_nonlinloc": legacy_nonlinloc,
    }
    if not isinstance(catalog, Catalog):
        raise TypeError("catalog must be an obspy Catalog")
    if grids is None and velocity_model is None:
        raise ValueError("give a velocity_model or grids")
    uncertainty = _positive(
        "pick_uncertainty", _default("pick_uncertainty", pick_uncertainty)
    )
    spacing = _positive("search_spacing", _default("search_spacing", search_spacing))
    grid_spacing = _positive("grid_spacing", _default("grid_spacing", grid_spacing))
    margin = float(_default("margin", margin))
    if not (math.isfinite(margin) and margin >= 0):
        raise ValueError(f"margin must be finite and >= 0, got {margin!r}")
    solver = _default("solver", solver)
    if solver not in ("fmm", "plfd"):
        raise ValueError(f"solver must be 'fmm' or 'plfd', got {solver!r}")
    if max_depth is not None and not math.isfinite(float(max_depth)):
        raise ValueError(f"max_depth must be finite, got {max_depth!r}")
    projection = _projection(grids, as_projection(projection))
    _check_parameters(search_grid, params)

    events, labels, missing = _collect(catalog, stations, uncertainty)
    skipped = [str(e.resource_id) for i, e in enumerate(catalog) if i not in events]
    _warn(EventSkippedWarning, "event(s) without usable picks skipped", skipped)
    out = catalog if inplace else _copy_catalog(catalog)
    if not events:
        _warn(PickSkippedWarning, "pick(s) not used", missing)
        return (out, None) if return_arrays else out

    # The projection, search grid and depths come from the stations and
    # the parameters only, so an event's location does not depend on the
    # other events of the call (convention 12).
    every = _station_rows(stations)
    lat = np.array([v[0] for v in every.values()])
    lon = np.array([v[1] for v in every.values()])
    if projection is None:
        projection = _centre_projection(lat, lon)
    lab = list(labels)
    ax, ay = projection.to_xy(lat, lon)
    az = np.array([v[2] for v in every.values()])
    if max_depth is None:
        max_depth = (
            DEFAULTS["max_depth"]
            if grids is None
            else min(g.origin[2] + (g.shape[2] - 1) * g.spacing[2] for g in grids)
        )
    if search_grid is None:
        z_top = math.floor(az.min() / spacing) * spacing - spacing
        if grids is not None:
            # inside the grids: NLLoc rejects grids the search grid leaves
            z_top = max([z_top, *(g.origin[2] for g in grids)])
            max_depth = (
                z_top + math.floor((float(max_depth) - z_top) / spacing) * spacing
            )
        search_grid = _search_grid((ax, ay), z_top, float(max_depth), margin, spacing)
    shape, origin, sp = search_grid
    if grids is None:
        # reach from each station to the far corners of the search grid,
        # and the top above every station: the grids of the picked stations
        # are those computed for all stations
        cx = [origin[0], origin[0] + (shape[0] - 1) * sp[0]]
        cy = [origin[1], origin[1] + (shape[1] - 1) * sp[1]]
        reach = max(
            math.hypot(a - x, b - y)
            for x, y in zip(ax, ay, strict=True)
            for a in cx
            for b in cy
        )
        bottom = origin[2] + (shape[2] - 1) * sp[2]
        top = min(
            origin[2], math.floor(az.min() / grid_spacing) * grid_spacing - grid_spacing
        )
        grids = travel_time_grids(
            stations,
            velocity_model,
            projection=projection,
            grid_spacing=grid_spacing,
            max_distance=1.05 * reach + 2 * grid_spacing,
            max_depth=bottom + grid_spacing,
            top=top,
            mode="2D",
            labels=lab,
            solver=solver,
        )

    order = sorted(events)
    known = _known_phases(grids, phase_ids)
    station, phase, time, error, offsets, pick_rows = [], [], [], [], [0], []
    for i in order:
        for r, label, err in events[i]:
            station.append(label)
            # the pick's own phase code (Pn, Pg...) selects grids, phase
            # ids, delays and exclusions, unless only its P/S is known
            hint = (r.phase_hint or "").strip()
            phase.append(hint if hint in known else r.phase)
            time.append(r.time.timestamp)
            error.append(err)
            pick_rows.append(r)
        offsets.append(len(station))
    stream = [stream_id(catalog[i].resource_id) for i in order]
    result = locate_arrays(
        station,
        phase,
        np.array(time),
        np.array(error),
        np.array(offsets, dtype=np.int64),
        grids,
        search_grid,
        stream=np.array(stream, dtype=np.int64),
        projection=projection,
        **params,
    )
    result["event_index"] = np.array(order, dtype=np.int64)
    dropped = [
        f"{pick_rows[int(k)].pick_id} ({DROP_REASONS[int(r)]})"
        for k, r in zip(result["dropped_pick"], result["dropped_reason"], strict=True)
    ]
    _warn(PickSkippedWarning, "pick(s) not used", missing + dropped)
    _add_origins(out, order, result, pick_rows, projection)
    return (out, result) if return_arrays else out


def _add_origins(catalog, order, res, pick_rows, projection: Projection) -> None:
    failed = []
    by_event = {}
    for k, e in enumerate(res["arrival_event"]):
        by_event.setdefault(int(e), []).append(k)
    # covariance in the east-north frame: the rectangular frame is rotated
    # clockwise by the projection's rotation, and rectangular azimuths are
    # geographic ones plus the rotation
    rot_deg = projection.rotation
    c, s = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    r2 = np.array([[c, -s], [s, c]])
    for row, i in enumerate(order):
        event = catalog[i]
        status = STATUS[int(res["status"][row])]
        if status != "located":
            reason = REASONS[int(res["reason"][row])]
            why = status if reason == "none" else f"{status}, {reason}"
            failed.append(f"{event.resource_id} ({why})")
            continue
        x, y, z = res["hypocenter"][row]
        lat, lon = float(res["latitude"][row]), float(res["longitude"][row])
        cov = res["covariance"][row]
        h = r2 @ cov[:2, :2] @ r2.T
        ce = res["confidence_ellipsoid"][row]
        origin = make_origin(
            PROGRAM,
            time=UTCDateTime(float(res["origin_time"][row])),
            latitude=lat,
            longitude=lon,
            depth_km=float(z),
            comments=[
                f"NonLinLoc (aseis): {res['search_info'][row]}; prob_max "
                f"{res['prob_max'][row]:.6g}; Vp/Vs {res['vp_vs'][row]:.4g} "
                f"({int(res['vp_vs_pairs'][row])} pairs)"
            ],
        )
        origin.latitude_errors = QuantityError(
            uncertainty=math.sqrt(max(h[1, 1], 0.0)) / KM_PER_DEG
        )
        origin.longitude_errors = QuantityError(
            uncertainty=math.sqrt(max(h[0, 0], 0.0))
            / (KM_PER_DEG * math.cos(math.radians(lat)))
        )
        origin.depth_errors = QuantityError(
            uncertainty=1000.0 * math.sqrt(max(cov[2, 2], 0.0))
        )
        origin.depth_errors.confidence_level = 68.3
        if np.all(np.isfinite(ce)):
            ellipse = res["ellipse"][row]
            origin.origin_uncertainty = OriginUncertainty(
                min_horizontal_uncertainty=1000.0 * float(ellipse[1]),
                max_horizontal_uncertainty=1000.0 * float(ellipse[2]),
                azimuth_max_horizontal_uncertainty=float(
                    (ellipse[0] + 90.0 - rot_deg) % 180.0
                ),
                confidence_ellipsoid=ConfidenceEllipsoid(
                    semi_major_axis_length=1000.0 * float(ce[0]),
                    semi_minor_axis_length=1000.0 * float(ce[1]),
                    semi_intermediate_axis_length=1000.0 * float(ce[2]),
                    major_axis_plunge=float(ce[3]),
                    major_axis_azimuth=float((ce[4] - rot_deg) % 360.0),
                    major_axis_rotation=float(ce[5]),
                ),
                preferred_description="confidence ellipsoid",
                confidence_level=68.3,
            )
        rows = by_event.get(row, [])
        for k in rows:
            p = pick_rows[int(res["arrival_pick"][k])]
            used = int(res["arrival_ignored"][k]) == 0
            origin.arrivals.append(
                make_arrival(
                    PROGRAM,
                    p.pick_id,
                    p.phase_hint or p.phase,
                    time_residual=float(res["arrival_residual"][k]),
                    time_weight=float(res["arrival_weight"][k]) if used else 0.0,
                    distance=kilometers2degrees(float(res["arrival_distance"][k])),
                    azimuth=float(res["arrival_azimuth"][k]),
                    takeoff_angle=float(res["arrival_takeoff_angle"][k]),
                    time_correction=float(res["arrival_delay"][k]) or None,
                )
            )
        stations = {
            (
                pick_rows[int(res["arrival_pick"][k])].network,
                pick_rows[int(res["arrival_pick"][k])].station,
            )
            for k in rows
        }
        origin.quality = OriginQuality(
            associated_phase_count=int(res["associated_phase_count"][row]),
            used_phase_count=int(res["used_phase_count"][row]),
            associated_station_count=len(stations),
            used_station_count=int(res["used_station_count"][row]),
            standard_error=float(res["rms"][row]),
            azimuthal_gap=float(res["azimuthal_gap"][row]),
            secondary_azimuthal_gap=float(res["secondary_azimuthal_gap"][row]),
            minimum_distance=kilometers2degrees(float(res["minimum_distance"][row])),
            maximum_distance=kilometers2degrees(float(res["maximum_distance"][row])),
            median_distance=kilometers2degrees(float(res["median_distance"][row])),
        )
        origin.comments.append(
            Comment(text=f"rectangular x {x:.4f} y {y:.4f} km ({projection.trans})")
        )
        attach_origin(event, origin)
    _warn(LocationFailedWarning, "event(s) not located", failed)
