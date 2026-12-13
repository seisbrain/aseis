"""Double-difference relocation with the HypoDD rewrite."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from obspy import Catalog, Inventory

from aseis._aseis import hypodd as _hypodd
from aseis.core.relative import DT_COLUMNS
from aseis.core.velocity import VelocityModel
from aseis.hypodd import io
from aseis.hypodd._catalog import (
    SKIPPED,
    DataDroppedWarning,
    Inputs,
    NotRelocatedWarning,
    _numbers,
    _times,
    add_origins,
    catalog_picks,
    collect,
    differential_time_columns,
    event_frame,
    model_columns,
    pick_frame,
    shallow_catalog,
    warn,
)

#: Defaults of the parameters left ``None``, from the Rust crate: ph2dt's
#: under ``"ph2dt"``, hypoDD's at the top level, with the default
#: iteration sets for cross-correlation, catalog and both kinds of data as
#: ``iterations_cc``, ``iterations_ct`` and ``iterations_both`` ((n, 10)
#: arrays) and the largest cluster the SVD solver takes as
#: ``max_svd_events``.
DEFAULTS = {
    **_hypodd.DEFAULTS,
    # Catalog API: pick uncertainty (s) up to which the a-priori weight is 1.
    "reference_uncertainty": 0.05,
    # Catalog API: use catalog differential times.
    "use_catalog": True,
    # Catalog API: solver=None takes SVD up to this many events, else LSQR.
    # SVD time grows with the cube of the number of events: on one core,
    # with the default 12 iterations, a synthetic catalog took 2.4 s at 50
    # events, 10 s at 100 and 88 s at 200, against 0.2 to 0.7 s for LSQR
    # (see the crate's PORTING.md).
    "auto_svd_events": 50,
}

#: Largest tables per call (more rows are a ValueError, checked before
#: anything is allocated): events, stations, picks, and differential
#: times of each kind (also the rows ph2dt keeps and the rays of
#: :func:`travel_times`).
MAX_EVENTS = _hypodd.MAX_EVENTS
MAX_STATIONS = _hypodd.MAX_STATIONS
MAX_PICKS = _hypodd.MAX_PICKS
MAX_DIFF_TIMES = _hypodd.MAX_DIFF_TIMES

#: Meaning of the ``status`` codes of :func:`relocate_arrays` (0:
#: relocated), and of -1 in the tables of :func:`relocate_df`.
EVENT_STATUS = {SKIPPED: "skipped: incomplete origin", **_hypodd.EVENT_STATUS}

#: Meaning of the ``status`` codes of :func:`ph2dt` (0: linked).
PH2DT_STATUS = dict(_hypodd.PH2DT_STATUS)

#: Columns of the per-event results of :func:`relocate_arrays`.
EVENT_RESULT_COLUMNS = (
    "status",
    "invalid_row",
    "cluster",
    "latitude",
    "longitude",
    "depth",
    "time",
    "x",
    "y",
    "z",
    "initial_x",
    "initial_y",
    "initial_z",
    "x_error",
    "y_error",
    "z_error",
    "time_error",
    "n_cc_p",
    "n_cc_s",
    "n_ct_p",
    "n_ct_s",
    "rms_cc",
    "rms_ct",
)


def ph2dt(
    events: dict,
    stations: dict,
    picks: dict,
    *,
    min_weight: float | None = None,
    max_distance: float | None = None,
    max_separation: float | None = None,
    max_neighbors: int | None = None,
    min_links: int | None = None,
    min_observations: int | None = None,
    max_observations: int | None = None,
    _debug_input_addresses: bool = False,
) -> dict:
    """
    Catalog differential times from absolute picks (ph2dt), on arrays.

    ``events`` (``id`` int64; ``time`` in s, ``latitude``, ``longitude``,
    ``depth`` in km), ``stations`` (``latitude``, ``longitude``,
    ``elevation`` in m) and ``picks`` (``event`` and ``station``: rows of
    those tables, int64; ``time``: travel time in s; ``weight``; ``phase``:
    0 for P, 1 for S) are dicts of one-dimensional arrays. float64 and
    int64 arrays are used without copying.

    Each event scans its neighbors within ``max_separation`` km, nearest
    first, until ``max_neighbors`` of them are strong (at least
    ``max(min_links, min_observations, 1)`` observations; weaker pairs are
    kept but not counted). Each pair gets the P and S travel time
    differences at common stations within ``max_distance`` km of the pair:
    those with a pick flagged by a negative weight always, the others from
    the station nearest the pair up to ``max_observations``. Pairs with
    fewer than ``min_observations`` are dropped. Picks with weights below
    ``min_weight`` (but not negative) are not used. Following the user
    guide, delay times larger than the inter-event travel time at 4 km/s
    (P) or 2.3 km/s (S) plus 0.5 s are removed as outliers. At most
    :data:`MAX_DIFF_TIMES` differential times and outliers are kept (a
    ValueError beyond).
    ``None`` takes the value of ``DEFAULTS["ph2dt"]``.

    Returns a dict with ``dt`` (columns event_1, event_2, station,
    travel_time_1, travel_time_2, weight, phase, and pick_1 and pick_2:
    the pick rows), ``outliers`` (differential times removed as too large
    for the separation), ``status`` (per event, see :data:`PH2DT_STATUS`),
    ``invalid_row`` (the invalid pick of events with status 3, else -1)
    and ``stats`` (counts and averages, as ph2dt.log reports them).
    """
    return _hypodd.ph2dt(
        events,
        stations,
        picks,
        min_weight=min_weight,
        max_distance=max_distance,
        max_separation=max_separation,
        max_neighbors=max_neighbors,
        min_links=min_links,
        min_observations=min_observations,
        max_observations=max_observations,
        _debug_input_addresses=_debug_input_addresses,
    )


def _iterations(iterations) -> np.ndarray | None:
    if iterations is None:
        return None
    a = np.asarray(iterations, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("iterations must be a two-dimensional (n, 10) array")
    return a


def relocate_arrays(
    events: dict,
    stations: dict,
    velocity_model: VelocityModel,
    *,
    catalog_dt: dict | None = None,
    cross_dt: dict | None = None,
    phases: str | None = None,
    max_distance: float | None = None,
    min_obs_cc: int | None = None,
    min_obs_ct: int | None = None,
    min_pair_station_distance: float | None = None,
    max_pair_station_distance: float | None = None,
    max_gap: float | None = None,
    start: str | None = None,
    solver: str | None = None,
    remove_airquakes: bool | None = None,
    iterations=None,
    cluster: int | None = None,
    event_ids=None,
    lsqr_errors: bool | None = None,
    _debug_input_addresses: bool = False,
) -> dict:
    """
    Double-difference relocation (hypoDD) on arrays.

    ``events`` holds ``id`` (int64), ``time`` (s), ``latitude``,
    ``longitude``, ``depth`` (km below the top of ``velocity_model``) and
    optionally ``magnitude``, ``horizontal_error`` and ``depth_error`` (km)
    and ``rms`` (s); ``stations`` holds ``latitude``, ``longitude`` and
    ``elevation`` (m above the top of the model; stations below it are put
    on it). ``catalog_dt`` (``event_1``, ``event_2``, ``station``: rows of
    those tables; ``travel_time_1``, ``travel_time_2`` in s; ``weight``;
    ``phase`` 0 for P, 1 for S) and ``cross_dt`` (the same with ``dt``,
    travel time 1 minus 2, instead of the travel times, and an optional
    ``origin_time_correction``, NaN for unknown: such rows are dropped when
    ``catalog_dt`` is also given, else corrected by 0) are the differential
    times; give at least one. All are dicts of one-dimensional arrays;
    float64 and int64 arrays are used without copying.

    Parameters, ``None`` taking the value of :data:`DEFAULTS`:

    phases ("PS")
        "P", "S" or "PS": the phases used (IPHA).
    max_distance (150)
        Stations farther (km) from the centroid of the events are not used
        (DIST; 150 km as in the user guide's example).
    min_obs_cc, min_obs_ct (0, 8)
        Observations per event pair needed to link the pair (OBSCC,
        OBSCT).
    min_pair_station_distance, max_pair_station_distance, max_gap (off)
        Limits (km, degrees) on the stations of each pair (MINDS, MAXDS,
        MAXGAP); not positive switches them off.
    start ("catalog")
        Start from the catalog locations or from the cluster centroid
        ("centroid") (ISTART).
    solver ("lsqr")
        "svd" or "lsqr" (ISOLV). SVD gives location errors; its time grows
        with the cube of the cluster size, and clusters of more than
        ``DEFAULTS["max_svd_events"]`` events are a ValueError.
    remove_airquakes (True)
        Remove events relocated above the top of the model, else put them
        back (IAQ).
    iterations
        (n, 10) array of iteration sets (NITER, WTCCP, WTCCS, WRCC, WDCC,
        WTCTP, WTCTS, WRCT, WDCT, DAMP), as in hypoDD.inp. By default
        ``DEFAULTS["iterations_<cc|ct|both>"]`` for the data given.
    cluster (0)
        Relocate only this cluster (1-based; 0 for all) (CID).
    event_ids
        Relocate only these event ids (ID).
    lsqr_errors (False)
        Report LSQR error estimates; they are not comparable with
        hypoDD's (see the crate's PORTING.md) and NaN by default.

    Returns a dict of tables (dicts of arrays): ``events`` (one row per
    input event: ``status``, see :data:`EVENT_STATUS`; ``cluster``; the
    new ``latitude``, ``longitude``, ``depth`` (km below the top of the
    model) and ``time`` (s); offsets ``x``, ``y``, ``z`` (m east, north and
    down from the cluster centroid) and their initial values; errors
    ``x_error``, ``y_error``, ``z_error`` (m) and ``time_error`` (s); the
    numbers of differential times used and their RMS residuals (s);
    NaN for events not relocated), ``clusters``, ``stations`` (residuals
    per station), ``residuals`` (per differential time of the last
    iteration, with ``input_row`` the row of its input table and ``kind``
    1 to 4 for cc P, cc S, ct P and ct S), ``iterations`` (the iteration
    log) and ``selection`` (counts of the data kept and dropped).
    """
    top, vp, vs = model_columns(velocity_model)
    return _hypodd.relocate(
        events,
        stations,
        top,
        vp,
        vs,
        catalog_dt=catalog_dt,
        cross_dt=cross_dt,
        phases=phases,
        max_distance=max_distance,
        min_obs_cc=min_obs_cc,
        min_obs_ct=min_obs_ct,
        min_pair_station_distance=min_pair_station_distance,
        max_pair_station_distance=max_pair_station_distance,
        max_gap=max_gap,
        start=start,
        solver=solver,
        remove_airquakes=remove_airquakes,
        iterations=_iterations(iterations),
        cluster=cluster,
        event_ids=None if event_ids is None else np.asarray(event_ids, dtype=np.int64),
        lsqr_errors=lsqr_errors,
        _debug_input_addresses=_debug_input_addresses,
    )


def travel_times(
    velocity_model: VelocityModel,
    phase,
    source_x,
    source_y,
    source_z,
    receiver_x,
    receiver_y,
    receiver_z,
) -> dict[str, np.ndarray]:
    """
    First-arrival rays through a layered model, as HypoDD traces them: the
    first arrival among the direct ray and the rays refracted along the
    layer tops below both ends. Unlike :func:`relocate`, sources are not
    moved off layer tops or down to 0.01 km, and receivers below the top
    of the model are not raised to it; a receiver below a layer top that
    is faster than the layers beneath it (a borehole under a velocity
    inversion) may have a faster refracted path that is not considered.
    HypoDD itself never traces such paths, because it raises stations
    below the top of the model to the top.

    Sources and receivers are given by east and north offsets (km) and
    depths (km below sea level, as the model's depths; a receiver at
    elevation e m is at depth -e/1000). ``phase`` is "P" or "S", or an
    array of them (or of the codes 0 and 1). The arrays broadcast to a
    common length. Returns a dict of ``time`` (s), ``dtdx``, ``dtdy``,
    ``dtdz`` (derivatives of the time with respect to the source position,
    s/km), ``takeoff`` (degrees from the downward vertical), ``azimuth``
    (degrees clockwise from north, from source to receiver) and
    ``refracted`` (True for a head wave).
    """
    coords = [
        np.asarray(c, dtype=np.float64)
        for c in (source_x, source_y, source_z, receiver_x, receiver_y, receiver_z)
    ]
    ph = np.asarray(phase)
    if ph.dtype.kind in "US":
        ph = io._phase_codes(ph.ravel()).reshape(ph.shape)
    else:
        ph = ph.astype(np.int64)
    *coords, ph = np.broadcast_arrays(*coords, ph)
    if ph.size > MAX_DIFF_TIMES:
        raise ValueError(f"{ph.size} rays exceed the limit of {MAX_DIFF_TIMES}")
    if ph.ndim != 1:
        coords = [c.reshape(-1) for c in coords]
        ph = ph.reshape(-1)
    coords = [np.ascontiguousarray(c) for c in coords]
    return _hypodd.travel_times(
        np.ascontiguousarray(velocity_model.depth, dtype=np.float64),
        np.ascontiguousarray(velocity_model.vp, dtype=np.float64),
        np.ascontiguousarray(velocity_model.vs, dtype=np.float64),
        np.ascontiguousarray(ph),
        *coords,
    )


def _reference_uncertainty(value: float | None) -> float:
    value = DEFAULTS["reference_uncertainty"] if value is None else float(value)
    if not (np.isfinite(value) and value > 0):
        raise ValueError("reference_uncertainty must be finite and positive")
    return value


def _picks(
    catalog: Catalog | pd.DataFrame,
    picks: pd.DataFrame | None,
    inputs: Inputs,
    reference_uncertainty: float,
) -> tuple[dict, list[str]]:
    cols, ids, unknown = catalog_picks(
        pick_frame(catalog, picks), inputs, reference_uncertainty
    )
    warn(
        DataDroppedWarning,
        "pick(s) at stations without coordinates dropped",
        unknown,
        count=len(unknown),
    )
    return cols, ids


#: Keywords of the ph2dt step.
PH2DT_KEYWORDS = tuple(_hypodd.DEFAULTS["ph2dt"])


def catalog_differential_times(
    catalog: Catalog | pd.DataFrame,
    stations: Inventory | pd.DataFrame,
    velocity_model: VelocityModel | None = None,
    *,
    picks: pd.DataFrame | None = None,
    min_weight: float | None = None,
    max_distance: float | None = None,
    max_separation: float | None = None,
    max_neighbors: int | None = None,
    min_links: int | None = None,
    min_observations: int | None = None,
    max_observations: int | None = None,
    reference_uncertainty: float | None = None,
) -> pd.DataFrame:
    """
    Catalog differential times of a catalog's picks, selected by ph2dt.

    ``catalog`` is a Catalog, or an events DataFrame in the obsplus
    ``events_to_df`` schema with a ``picks`` DataFrame in the
    ``picks_to_df`` schema; ``stations`` an Inventory (station or channel
    level) or a DataFrame with network, station, latitude, longitude and
    elevation (m). The P and S picks (by the first letter of the phase
    hint, else of the phase of the pick's arrival; the first per event,
    station and phase) of events with a complete (preferred, else last)
    origin at known stations are paired as :func:`ph2dt` does (see there
    for the parameters; ``None`` takes the value of ``DEFAULTS["ph2dt"]``).
    Picks get the a-priori weight 1 up to an uncertainty of
    ``reference_uncertainty`` s (default
    ``DEFAULTS["reference_uncertainty"]``) and ``(reference_uncertainty /
    uncertainty) ** 2`` above; without an uncertainty, the mean of the
    lower and upper uncertainties is used, and without those the weight is
    1. Only the top of ``velocity_model`` is used, as the datum of the
    depths; by default sea level.

    Returns the differential time table of :mod:`aseis.core.relative`
    (columns ``event_id_1``, ``event_id_2``, ``network``, ``station``,
    ``phase``, ``dt`` (travel time at event 1 minus at event 2, s) and
    ``weight``, the mean a-priori weight of the two picks, not a
    correlation coefficient) with the columns ``pick_id_1``,
    ``pick_id_2``, ``travel_time_1`` and ``travel_time_2`` (s) added.
    Events without a complete origin are skipped with an
    ``EventSkippedWarning``; picks at stations not in ``stations`` are
    dropped with a ``DataDroppedWarning``.
    """
    reference_uncertainty = _reference_uncertainty(reference_uncertainty)
    model = velocity_model or VelocityModel([0.0], [6.0], [3.5])
    inputs = collect(event_frame(catalog), stations, model)
    cols, pick_ids = _picks(catalog, picks, inputs, reference_uncertainty)
    out = ph2dt(
        inputs.events,
        inputs.stations,
        cols,
        min_weight=min_weight,
        max_distance=max_distance,
        max_separation=max_separation,
        max_neighbors=max_neighbors,
        min_links=min_links,
        min_observations=min_observations,
        max_observations=max_observations,
    )
    return _dt_frame(out["dt"], inputs, pick_ids)


def _dt_frame(dt: dict, inputs: Inputs, pick_ids: list[str]) -> pd.DataFrame:
    ids = np.asarray(inputs.event_ids, dtype=object)
    keys = np.asarray(inputs.station_keys, dtype=object).reshape(-1, 2)
    pid = np.asarray(pick_ids, dtype=object)
    sta = dt["station"]
    frame = pd.DataFrame(
        {
            "event_id_1": ids[dt["event_1"]] if len(sta) else [],
            "event_id_2": ids[dt["event_2"]] if len(sta) else [],
            "network": keys[sta, 0] if len(sta) else [],
            "station": keys[sta, 1] if len(sta) else [],
            "phase": io._phase_labels(dt["phase"]),
            "dt": dt["travel_time_1"] - dt["travel_time_2"],
            "weight": dt["weight"],
            "pick_id_1": pid[dt["pick_1"]] if len(sta) else [],
            "pick_id_2": pid[dt["pick_2"]] if len(sta) else [],
            "travel_time_1": dt["travel_time_1"],
            "travel_time_2": dt["travel_time_2"],
        }
    )
    return frame[
        [*DT_COLUMNS, "pick_id_1", "pick_id_2", "travel_time_1", "travel_time_2"]
    ]


#: Columns of :func:`relocate_df` (obsplus ``events_to_df`` names where
#: they exist; depths and spatial uncertainties in m).
ORIGIN_COLUMNS = (
    "event_id",
    "time",
    "latitude",
    "longitude",
    "depth",
    "horizontal_uncertainty",
    "min_horizontal_uncertainty",
    "max_horizontal_uncertainty",
    "azimuth_max_horizontal_uncertainty",
    "vertical_uncertainty",
    "time_uncertainty",
    "relocated",
    "status",
    "reason",
    "cluster",
    "n_cc_p",
    "n_cc_s",
    "n_ct_p",
    "n_ct_s",
    "rms_cc",
    "rms_ct",
)

#: Keywords of :func:`relocate_df` and :func:`relocate` (besides
#: ``picks`` and ``inplace``): the data, the catalog reading and ph2dt
#: (:func:`catalog_differential_times`), and hypoDD
#: (:func:`relocate_arrays`). ``max_distance`` goes to both programs.
RELOCATE_KEYWORDS = (
    "catalog_dt",
    "cross_dt",
    "use_catalog",
    "reference_uncertainty",
    *PH2DT_KEYWORDS,
    "phases",
    "min_obs_cc",
    "min_obs_ct",
    "min_pair_station_distance",
    "max_pair_station_distance",
    "max_gap",
    "start",
    "solver",
    "remove_airquakes",
    "iterations",
    "lsqr_errors",
)

#: Keywords that were renamed.
_RENAMED = {
    "differential_times": "catalog_dt",
    "cross_correlation": "cross_dt",
}


def check_keywords(function: str, options: dict) -> None:
    """A TypeError for keywords of ``options`` that ``function`` does not
    take, naming the new names of renamed ones."""
    for key in options:
        if key in _RENAMED:
            raise TypeError(
                f"{function}() got the keyword {key!r}, which is now "
                f"{_RENAMED[key]!r} (catalog_dt: catalog differential times; "
                "cross_dt: cross-correlation differential times)"
            )
        if key not in RELOCATE_KEYWORDS:
            raise TypeError(f"{function}() got an unexpected keyword argument {key!r}")


def _run(
    catalog: Catalog | pd.DataFrame,
    stations: Inventory | pd.DataFrame,
    velocity_model: VelocityModel,
    picks: pd.DataFrame | None,
    options: dict,
) -> pd.DataFrame:
    """Collect, relocate and tabulate; see :func:`relocate_df`."""
    opt = dict.fromkeys(RELOCATE_KEYWORDS) | options
    use_catalog = opt["use_catalog"]
    use_catalog = DEFAULTS["use_catalog"] if use_catalog is None else bool(use_catalog)
    if not use_catalog and opt["cross_dt"] is None:
        raise ValueError("give cross_dt or use catalog differential times")
    reference_uncertainty = _reference_uncertainty(opt["reference_uncertainty"])
    if not isinstance(velocity_model, VelocityModel):
        raise TypeError("velocity_model must be an aseis VelocityModel")
    events = event_frame(catalog)
    inputs = collect(events, stations, velocity_model)
    n = len(inputs.event_ids)
    solver = opt["solver"]
    if solver is None:
        solver = "svd" if n <= DEFAULTS["auto_svd_events"] else "lsqr"
    elif solver == "svd" and n > DEFAULTS["max_svd_events"]:
        raise ValueError(
            f"solver='svd' takes at most {DEFAULTS['max_svd_events']} events "
            f"(its time grows with the cube of the number of events); there "
            f"are {n}: use solver='lsqr'"
        )
    unknown, dropped = [], 0
    catalog_dt = None
    if use_catalog and opt["catalog_dt"] is None:
        cols, _ = _picks(catalog, picks, inputs, reference_uncertainty)
        out = ph2dt(
            inputs.events,
            inputs.stations,
            cols,
            **{k: opt[k] for k in PH2DT_KEYWORDS},
        )
        catalog_dt = {
            k: v for k, v in out["dt"].items() if k not in ("pick_1", "pick_2")
        }
    elif use_catalog:
        catalog_dt, u, d = differential_time_columns(opt["catalog_dt"], inputs, "ct")
        unknown, dropped = unknown + u, dropped + d
    cross_dt = None
    if opt["cross_dt"] is not None:
        cross_dt, u, d = differential_time_columns(opt["cross_dt"], inputs, "cc")
        unknown, dropped = unknown + u, dropped + d
    warn(
        DataDroppedWarning,
        "differential time(s) of unknown (or skipped) events or stations dropped",
        unknown,
        count=dropped,
    )
    hypodd_keys = RELOCATE_KEYWORDS[RELOCATE_KEYWORDS.index("max_distance") :]
    kwargs = {k: opt[k] for k in hypodd_keys if k not in PH2DT_KEYWORDS}
    result = relocate_arrays(
        inputs.events,
        inputs.stations,
        velocity_model,
        catalog_dt=catalog_dt,
        cross_dt=cross_dt,
        max_distance=opt["max_distance"],
        **(kwargs | {"solver": solver}),
    )
    return _origin_frame(events, inputs, result)


def _origin_frame(events: pd.DataFrame, inputs: Inputs, result: dict) -> pd.DataFrame:
    """One row per row of ``events``: the relocated origins, and the input
    origins of the events not relocated."""
    n = len(events)
    ev = result["events"]
    rows = inputs.rows
    status = np.full(n, SKIPPED, dtype=np.int64)
    status[rows] = ev["status"]
    ok = status == 0
    cluster = np.full(n, -1, dtype=np.int64)
    cluster[rows] = ev["cluster"]
    messages = dict(
        zip(result["clusters"]["number"], result["clusters"]["message"], strict=True)
    )
    reason = list(inputs.reasons)
    for k, r in enumerate(rows):
        s, c = int(ev["status"][k]), int(ev["cluster"][k])
        if s:
            reason[r] = EVENT_STATUS[s] + (
                f": {messages[c]}" if messages.get(c) else ""
            )

    def spread(values, fill=np.nan, dtype=np.float64):
        out = np.full(n, fill, dtype=dtype)
        out[rows] = values
        return out

    ex, ey = spread(ev["x_error"]), spread(ev["y_error"])
    moved = ev["status"] == 0
    time = _times(events["time"]).copy()
    time[rows[moved]] = np.round(ev["time"][moved] * 1e9).astype("datetime64[ns]")
    lat = _numbers(events, "latitude").copy()
    lon = _numbers(events, "longitude").copy()
    depth = _numbers(events, "depth").copy()
    lat[rows[moved]] = ev["latitude"][moved]
    lon[rows[moved]] = ev["longitude"][moved]
    depth[rows[moved]] = (ev["depth"][moved] + inputs.datum) * 1000.0
    frame = pd.DataFrame(
        {
            "event_id": events["event_id"].astype(str).to_numpy(),
            "time": time,
            "latitude": lat,
            "longitude": lon,
            "depth": depth,
            "horizontal_uncertainty": np.fmax(ex, ey),
            "min_horizontal_uncertainty": np.fmin(ex, ey),
            "max_horizontal_uncertainty": np.fmax(ex, ey),
            "azimuth_max_horizontal_uncertainty": np.where(
                np.isfinite(ex) & np.isfinite(ey), np.where(ex >= ey, 90.0, 0.0), np.nan
            ),
            "vertical_uncertainty": spread(ev["z_error"]),
            "time_uncertainty": spread(ev["time_error"]),
            "relocated": ok,
            "status": status,
            "reason": reason,
            "cluster": cluster,
            **{
                k: spread(ev[k], 0, np.int64)
                for k in ("n_cc_p", "n_cc_s", "n_ct_p", "n_ct_s")
            },
            "rms_cc": spread(ev["rms_cc"]),
            "rms_ct": spread(ev["rms_ct"]),
        }
    )
    failed = [
        f"{inputs.event_ids[k]} ({reason[r]})"
        for k, r in enumerate(rows)
        if ev["status"][k] != 0
    ]
    warn(NotRelocatedWarning, "event(s) not relocated", failed)
    return frame


_PARAMETERS = """
    stations
        Inventory (station or channel level), or a DataFrame with network,
        station, latitude, longitude and elevation (m).
    velocity_model
        Layered model (depths of the layer tops in km below sea level). Its
        top is HypoDD's surface: events relocated above it are air quakes,
        and stations below it are put on it.
    catalog_dt
        Catalog differential times (the table of
        :func:`catalog_differential_times` or
        :func:`aseis.core.relative.catalog_differential_times`: event_id_1,
        event_id_2, network, station, phase, dt, weight). ``dt`` is used;
        optional travel_time_1 and travel_time_2 columns must agree with
        it. By default they are made from the picks with
        :func:`catalog_differential_times` and the ph2dt parameters below.
    cross_dt
        Waveform cross-correlation differential times, in the same table
        format (dt is the travel time at event 1 minus at event 2, weight
        the correlation coefficient or another weight).
    use_catalog
        Use catalog differential times (default True).
    reference_uncertainty, min_weight, max_separation, max_neighbors,
    min_links, min_observations, max_observations
        As in :func:`catalog_differential_times`, when the catalog
        differential times are made here.
    max_distance
        Stations farther (km) are not used: from the pair, when the catalog
        differential times are made here (ph2dt MAXDIST, default
        ``DEFAULTS["ph2dt"]["max_distance"]``, 500 km), and from the
        centroid of the events (hypoDD DIST, default
        ``DEFAULTS["max_distance"]``, 150 km). These are the values of the
        user guide's examples; :mod:`aseis.reference.hypodd` uses the same.
    phases, min_obs_cc, min_obs_ct, min_pair_station_distance,
    max_pair_station_distance, max_gap, start, remove_airquakes,
    iterations, lsqr_errors
        As in :func:`relocate_arrays`.
    solver
        "svd" or "lsqr". By default SVD when there are at most
        ``DEFAULTS["auto_svd_events"]`` (50) events, where it takes a few
        seconds and gives location errors, else LSQR. SVD time grows with
        the cube of the number of events; more than
        ``DEFAULTS["max_svd_events"]`` events with ``solver="svd"`` are a
        ValueError.

    ``None`` takes the value of :data:`DEFAULTS`. Events without a complete
    origin are skipped (named in one ``EventSkippedWarning``); data at
    unknown stations or events are dropped with a ``DataDroppedWarning``;
    events HypoDD does not relocate are listed in one
    :class:`NotRelocatedWarning`. The location errors are 1.96 sigma (95%
    confidence) relative errors within the cluster.
"""


def relocate_df(
    catalog: Catalog | pd.DataFrame,
    stations: Inventory | pd.DataFrame,
    velocity_model: VelocityModel,
    *,
    picks: pd.DataFrame | None = None,
    catalog_dt: pd.DataFrame | None = None,
    cross_dt: pd.DataFrame | None = None,
    use_catalog: bool | None = None,
    reference_uncertainty: float | None = None,
    min_weight: float | None = None,
    max_distance: float | None = None,
    max_separation: float | None = None,
    max_neighbors: int | None = None,
    min_links: int | None = None,
    min_observations: int | None = None,
    max_observations: int | None = None,
    phases: str | None = None,
    min_obs_cc: int | None = None,
    min_obs_ct: int | None = None,
    min_pair_station_distance: float | None = None,
    max_pair_station_distance: float | None = None,
    max_gap: float | None = None,
    start: str | None = None,
    solver: str | None = None,
    remove_airquakes: bool | None = None,
    iterations: Sequence[Sequence[float]] | None = None,
    lsqr_errors: bool | None = None,
    **renamed,
) -> pd.DataFrame:
    """
    Relocate events with the HypoDD double-difference method; DataFrame
    in and out.

    Parameters
    ----------
    catalog
        A Catalog, or an events DataFrame in the obsplus ``events_to_df``
        schema (event_id, time, latitude, longitude, depth in m; optionally
        magnitude, horizontal_uncertainty and vertical_uncertainty in m,
        standard_error). The (preferred, else last) origins are the
        starting locations.
    picks
        Picks DataFrame (obsplus ``picks_to_df`` schema: resource_id,
        event_id, network, station, phase_hint, time, optionally
        uncertainty, lower_uncertainty and upper_uncertainty) for catalog
        differential times; by default the picks of the Catalog. Required
        with an events DataFrame unless ``catalog_dt`` is given or
        ``use_catalog`` is False.{parameters}
    Returns
    -------
    One row per row of the events table, in its order
    (:data:`ORIGIN_COLUMNS`, obsplus names where they exist):
    ``event_id``; the ``time``, ``latitude``, ``longitude`` and ``depth``
    (m below sea level), relocated where ``relocated`` is True and the
    input origin's otherwise; the relative location errors (m;
    ``horizontal_uncertainty`` is the larger of the east and north errors)
    and ``time_uncertainty`` (s) when the solver gives them (SVD, or LSQR
    with ``lsqr_errors``); ``relocated``, ``status`` (see
    :data:`EVENT_STATUS`; -1 for events skipped for an incomplete origin)
    and ``reason`` (empty for relocated events); the ``cluster`` (-1 when
    none); the numbers of P and S cross-correlation and catalog
    differential times used; and their rms residuals (s).
    """
    check_keywords("relocate_df", renamed)
    options = {k: v for k, v in locals().items() if k in RELOCATE_KEYWORDS}
    return _run(catalog, stations, velocity_model, picks, options)


def relocate(
    catalog: Catalog,
    stations: Inventory | pd.DataFrame,
    velocity_model: VelocityModel,
    *,
    inplace: bool = False,
    **options,
) -> Catalog:
    """
    Relocate a catalog with the HypoDD double-difference method.

    Parameters
    ----------
    catalog
        A Catalog. The (preferred, else last) origins are the starting
        locations, and its picks give the catalog differential times.
        :func:`relocate_df` also takes DataFrames.{parameters}
    inplace
        Add the origins to ``catalog`` itself. By default they go to a new
        Catalog of shallow copies of its events and their origins, with new
        lists (origins, comments, picks, arrivals, ...) but the same
        objects in them (picks, arrivals, magnitudes, the old origins'
        uncertainties, ...): adding to or removing from a list of the
        result leaves ``catalog`` unchanged, but changing such an object
        changes it in ``catalog`` too; ``catalog.copy()`` first gives a
        fully independent result.

    The keywords are those of :func:`relocate_df` (except ``picks``).

    Returns
    -------
    The catalog with the results (a new Catalog unless ``inplace``).
    Every relocated event gets a new preferred origin (method
    ``smi:local/aseis/method/hypodd``) whose comment gives its cluster and
    the data used, with the errors as origin uncertainty, depth and time
    errors (95% confidence level) when the solver gives them (SVD, or LSQR
    with ``lsqr_errors``). Events that HypoDD did not relocate keep their
    origins and get a comment saying why; events skipped for an incomplete
    origin are unchanged.
    """
    if not isinstance(catalog, Catalog):
        raise TypeError(
            "catalog must be an obspy Catalog; relocate_df takes DataFrames"
        )
    if "picks" in options:
        raise TypeError(
            "relocate() takes the picks of the catalog; relocate_df takes a picks table"
        )
    check_keywords("relocate", options)
    frame = _run(catalog, stations, velocity_model, None, options)
    if not inplace:
        catalog = shallow_catalog(catalog)
    add_origins(catalog, frame)
    return catalog


relocate_df.__doc__ = relocate_df.__doc__.replace("{parameters}", _PARAMETERS)
relocate.__doc__ = relocate.__doc__.replace("{parameters}", _PARAMETERS)
