"""Earthquake locations with the Hypoinverse rewrite."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from obspy import Catalog, UTCDateTime

from aseis._aseis import hypoinverse as _hyp
from aseis.core.stations import StationsLike
from aseis.core.velocity import VelocityModel
from aseis.hypoinverse import _catalog
from aseis.hypoinverse._catalog import STATUS, PickSkippedWarning, layered_model

#: A P or S velocity model: ``CrustModel.layered`` (CRH),
#: ``CrustModel.table`` (CRT), ``CrustModel.linear_gradient`` (CRL) or
#: ``CrustModel.gradient_over_halfspace`` (CRV); ``read_crh`` and
#: ``read_crt`` also return them. ``CrustModel.ray`` computes travel times
#: and takeoff angles.
CrustModel = _hyp.CrustModel


def _python_names(settings: dict) -> dict:
    out = dict(settings)
    depths = out.pop("trial_depths")
    out["trial_depth"] = depths[0] if len(depths) == 1 else depths
    return out


#: Default values of the location settings of :func:`locate_arrays` and
#: :func:`locate` (those of the aseis reference wrapper's command file),
#: plus the catalog settings of :func:`locate`. Weightings are
#: ``(start_iteration, cutoff, factor1, factor2)``.
DEFAULTS = {
    **_python_names(_hyp.defaults()),
    "use_catalog_trial": True,
    "weight_thresholds": (0.05, 0.1, 0.2, 0.4),
}

#: The location settings as Hypoinverse 1.41 sets them without commands
#: (``hypoinverse_defaults=True`` of :func:`locate_arrays`).
HYPOINVERSE_DEFAULTS = _python_names(_hyp.defaults(hypoinverse=True))

#: The location settings: the keywords both :func:`locate_arrays` and
#: :func:`locate` take, with the binding's names.
_SETTINGS = (
    "trial_depth",
    "fix_depth",
    "min_stations",
    "reading_error",
    "rms_error_factor",
    "max_iterations",
    "min_adjustment",
    "min_rms_change",
    "dxfix",
    "dzmax",
    "dzair",
    "damp",
    "eigtol",
    "rback",
    "bacfac",
    "dxmax",
    "d2far",
    "distance_weighting",
    "initial_distance_weighting",
    "residual_weighting",
    "keep_weak_events",
    "s_weight",
    "code_weights",
    "min_datum_elevation",
    "legacy_hypoinverse141",
)

#: Keywords of the reference wrapper that this API replaces.
_REPLACED = {
    "commands": (
        "pass the settings as keywords, e.g. commands=['DIS 4 50 1 3'] is "
        "distance_weighting=(4, 50, 1, 3); see aseis.hypoinverse.DEFAULTS"
    ),
    "workdir": "the rewrite runs in memory and writes no files",
    "timeout": "the rewrite runs in memory; there is no program to stop",
}


def _given(values: dict) -> dict:
    """The location settings in ``values`` that are not None."""
    return {k: values[k] for k in _SETTINGS if values[k] is not None}


def _binding(settings: dict) -> dict:
    """Location settings with the binding's names."""
    out = dict(settings)
    if "trial_depth" in out:
        depth = out.pop("trial_depth")
        out["trial_depths"] = (
            [float(depth)] if np.ndim(depth) == 0 else np.asarray(depth, float).tolist()
        )
    return out


def _array(x, dtype, name):
    if x is None:
        return None
    a = np.asarray(x, dtype=dtype)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return a


def locate_arrays(
    station_latitude,
    station_longitude,
    station_elevation,
    event_offsets,
    pick_station,
    pick_phase,
    pick_time,
    pick_weight_code,
    *,
    p_model: CrustModel,
    s_model: CrustModel | None = None,
    vp_vs: float | None = None,
    s_offset: float | None = None,
    station_p_delay=None,
    station_s_delay=None,
    station_weight=None,
    station_site=None,
    trial_latitude=None,
    trial_longitude=None,
    trial_model_depth=None,
    trial_origin_time=None,
    trial_fix=None,
    trial_depth: float | Sequence[float] | None = None,
    fix_depth: bool | None = None,
    min_stations: int | None = None,
    reading_error: float | None = None,
    rms_error_factor: float | None = None,
    max_iterations: int | None = None,
    min_adjustment: float | None = None,
    min_rms_change: float | None = None,
    dxfix: float | None = None,
    dzmax: float | None = None,
    dzair: float | None = None,
    damp: float | None = None,
    eigtol: float | None = None,
    rback: float | None = None,
    bacfac: float | None = None,
    dxmax: float | None = None,
    d2far: float | None = None,
    distance_weighting: tuple | None = None,
    initial_distance_weighting: tuple | None = None,
    residual_weighting: tuple | None = None,
    keep_weak_events: bool | None = None,
    s_weight: float | None = None,
    code_weights: Sequence[float] | None = None,
    min_datum_elevation: float | None = None,
    legacy_hypoinverse141: bool | None = None,
    hypoinverse_defaults: bool | None = None,
    _debug_input_addresses: bool | None = None,
) -> dict[str, np.ndarray]:
    """
    Locate many events from arrays.

    Stations are rows of the ``station_*`` arrays (latitude and longitude
    in degrees, elevation in m above sea level, at most 20 000 m in size;
    P and S delays in s, at most 3600 s in size; weights from 0 to 1;
    ``station_site`` gives rows of one site the same number, so that the
    depth datum counts the site once).
    The picks of event ``i`` are rows ``event_offsets[i]:event_offsets[i +
    1]`` of the ``pick_*`` arrays: ``pick_station`` is a station row,
    ``pick_phase`` 0 (P) or 1 (S), ``pick_time`` an absolute time (e.g.
    epoch seconds) and ``pick_weight_code`` a Hypoinverse weight code 0-9.
    As Hypoinverse does, picks more than 6 minutes from the event's
    reference minute (that of the trial origin time, else of its first
    pick) are skipped (``pick_skipped``).
    The optional ``trial_*`` arrays (all or none) have one value per event,
    NaN where not given; ``trial_fix`` is 0 (free), 1 (depth), 2
    (hypocenter, given a trial epicenter) or 3 (hypocenter and origin time,
    given both); otherwise 2 and 3 fix only the depth. Without a trial the
    location starts below the station of the earliest weighted P, 2 s
    before it. ``trial_model_depth`` and ``trial_depth`` are model depths
    in km: below the model top for layered and table models, below sea
    level for gradient models.

    S travel times come from ``s_model``, or from the P model times
    ``vp_vs`` (default 1.73) plus ``s_offset`` (s, default 0). Arrays of
    the right dtype (float64, int64) are used without copying, and the
    models are shared, not copied.

    Location settings (``None`` takes the value of :data:`DEFAULTS`, or of
    :data:`HYPOINVERSE_DEFAULTS` with ``hypoinverse_defaults``; the
    Hypoinverse command each mirrors is in brackets):

    - ``trial_depth``: trial depth or depths (km, model depth) of events
      without their own; with several, each free-depth event is located
      from each and the best result kept [ZTR].
    - ``fix_depth``: hold every depth fixed at its trial depth [ZTR].
    - ``min_stations``: fewest weighted readings for a location [MIN].
    - ``reading_error`` (s) and ``rms_error_factor``: the error estimate
      uses ``reading_error**2 + rms_error_factor * rms**2`` [ERR, ERC].
    - ``max_iterations``, ``min_adjustment`` (km) and ``min_rms_change``
      (s): iteration limit and convergence tests [MIN].
    - ``dxfix``, ``dzmax``, ``dzair``, ``damp``, ``eigtol``, ``rback``,
      ``bacfac``, ``dxmax``, ``d2far``: damping and step limits [DAM].
    - ``distance_weighting``, ``initial_distance_weighting`` and
      ``residual_weighting``: ``(start_iteration, cutoff, factor1,
      factor2)`` [DIS, DI1, RMS].
    - ``keep_weak_events``: locate events left with fewer than 4 weighted
      readings without distance and residual weighting [JUN].
    - ``s_weight``: weight factor of S readings [SWT];
      ``code_weights``: weights of codes 0-3 [WET].
    - ``min_datum_elevation`` (m): lowest station elevation used for the
      depth datum.
    - ``legacy_hypoinverse141``: reproduce Hypoinverse 1.41's precision
      accidents and bugs (see the crate's PORTING.md).

    Returns a dict of columns. Per event: status (see :data:`STATUS`),
    invalid_pick (row of the first invalid pick, -1 for an invalid trial
    or none), origin_time (s, on the time scale of the picks), latitude
    and longitude (degrees), depth (km below sea level), model_depth (km,
    as the trial depths), depth_datum (m above sea level), datum_stations,
    rms (s), erh and erz (km), error_axis_length (km), error_axis_azimuth
    (degrees clockwise from north) and error_axis_dip (degrees down), each
    (n, 3), covariance (n, 4, 4; origin time in s, north, east and depth
    down in km), singular_values (n, 4), n_weighted, n_s_weighted,
    n_valid, gap (degrees), min_distance (km), iterations, n_free, remark
    (``" "``, ``"#"``, ``"-"``, ``"X"`` or ``"O"``) and quality (``"A"``
    to ``"D"``, blank when not located) as ``str`` arrays, stopped_far
    (iterations stopped because the second closest station was beyond
    ``d2far``) and trial_depth (km, model depth). Per pick, in input
    order: pick_skipped, pick_residual (s), pick_weight, pick_distance
    (km), pick_azimuth (degrees clockwise from north, station seen from
    the epicenter), pick_takeoff (degrees from the downward vertical),
    pick_travel_time (s), pick_delay (s) and pick_importance.
    """
    settings = _binding(_given(locals()))
    f, i = np.float64, np.int64
    options = {
        "vp_vs": vp_vs,
        "s_offset": s_offset,
        "hypoinverse_defaults": hypoinverse_defaults,
        "_debug_input_addresses": _debug_input_addresses,
    }
    out = _hyp.locate(
        _array(station_latitude, f, "station_latitude"),
        _array(station_longitude, f, "station_longitude"),
        _array(station_elevation, f, "station_elevation"),
        _array(event_offsets, i, "event_offsets"),
        _array(pick_station, i, "pick_station"),
        _array(pick_phase, i, "pick_phase"),
        _array(pick_time, f, "pick_time"),
        _array(pick_weight_code, i, "pick_weight_code"),
        p_model=p_model,
        s_model=s_model,
        station_p_delay=_array(station_p_delay, f, "station_p_delay"),
        station_s_delay=_array(station_s_delay, f, "station_s_delay"),
        station_weight=_array(station_weight, f, "station_weight"),
        station_site=_array(station_site, i, "station_site"),
        trial_latitude=_array(trial_latitude, f, "trial_latitude"),
        trial_longitude=_array(trial_longitude, f, "trial_longitude"),
        trial_model_depth=_array(trial_model_depth, f, "trial_model_depth"),
        trial_origin_time=_array(trial_origin_time, f, "trial_origin_time"),
        trial_fix=_array(trial_fix, i, "trial_fix"),
        **{k: v for k, v in options.items() if v is not None},
        **settings,
    )
    for key in ("remark", "quality"):
        out[key] = out[key].view("S1").astype(str)
    return out


def _models(velocity_model, s_velocity_model, vp_vs, s_offset, has_s: bool):
    """The P model and the S model keywords of ``locate_arrays``."""
    if isinstance(velocity_model, tuple) and len(velocity_model) == 2:
        velocity_model = velocity_model[1]  # (name, model) from read_crh
    if isinstance(velocity_model, VelocityModel):
        if s_velocity_model is not None or vp_vs is not None or s_offset is not None:
            raise ValueError(
                "a layered VelocityModel has its own S velocities; s_velocity_model, "
                "vp_vs and s_offset apply to CrustModel models"
            )
        p = layered_model(velocity_model, "P")
        # Built only when needed, so a model without usable S velocities
        # still locates P-only catalogs.
        return p, {"s_model": layered_model(velocity_model, "S")} if has_s else {}
    if not isinstance(velocity_model, CrustModel):
        raise TypeError(
            "velocity_model must be an aseis.core VelocityModel, an "
            f"aseis.hypoinverse.CrustModel or a read_crh result, not "
            f"{type(velocity_model).__name__}"
        )
    s = {"s_model": s_velocity_model, "vp_vs": vp_vs, "s_offset": s_offset}
    return velocity_model, {k: v for k, v in s.items() if v is not None}


def locate(
    catalog: Catalog,
    stations: StationsLike,
    velocity_model: VelocityModel | CrustModel,
    *,
    s_velocity_model: CrustModel | None = None,
    vp_vs: float | None = None,
    s_offset: float | None = None,
    use_catalog_trial: bool | None = None,
    weight_thresholds: Sequence[float] | None = None,
    trial_depth: float | Sequence[float] | None = None,
    fix_depth: bool | None = None,
    min_stations: int | None = None,
    reading_error: float | None = None,
    rms_error_factor: float | None = None,
    max_iterations: int | None = None,
    min_adjustment: float | None = None,
    min_rms_change: float | None = None,
    dxfix: float | None = None,
    dzmax: float | None = None,
    dzair: float | None = None,
    damp: float | None = None,
    eigtol: float | None = None,
    rback: float | None = None,
    bacfac: float | None = None,
    dxmax: float | None = None,
    d2far: float | None = None,
    distance_weighting: tuple | None = None,
    initial_distance_weighting: tuple | None = None,
    residual_weighting: tuple | None = None,
    keep_weak_events: bool | None = None,
    s_weight: float | None = None,
    code_weights: Sequence[float] | None = None,
    min_datum_elevation: float | None = None,
    legacy_hypoinverse141: bool | None = None,
    **replaced,
) -> Catalog:
    """
    Locate the events of a catalog with the Hypoinverse rewrite.

    The catalog settings are those of :func:`aseis.reference.hypoinverse.locate`,
    which runs the original program on the same inputs.

    Parameters
    ----------
    catalog
        Events with P and S picks. Picks on channels without coordinates or
        without a time, and second P or S picks of a channel, are left out
        with a warning.
    stations
        Inventory or DataFrame with the coordinates of the picked channels.
    velocity_model
        A layered :class:`aseis.core.velocity.VelocityModel`, whose top is
        the station datum (stations are placed on the model surface) and
        whose S velocities give S travel times; or a :data:`CrustModel`
        (CRH, CRT, CRL or CRV, or the ``(name, model)`` of ``read_crh``)
        for P, with S from ``s_velocity_model`` or ``vp_vs`` (default 1.73)
        and ``s_offset`` (s, default 0).
    use_catalog_trial
        Start from each event's reference origin (default True): its
        epicenter (a latitude or longitude of exactly 0 counts as not
        given, as in Hypoinverse's files), its depth below sea level
        converted to a model depth with the depth datum at that epicenter
        (depths at or above the model top count as not given), and its
        time (else the earliest pick). Otherwise each event starts below
        the station of the earliest weighted P, 2 s before it, at
        ``trial_depth``.
    weight_thresholds
        Pick uncertainties (s) at or below which weight codes 0, 1, 2 and 3
        are assigned (default (0.05, 0.1, 0.2, 0.4)); larger uncertainties
        get code 4 (unused). Picks without uncertainty get full weight.
    trial_depth
        Trial depth or depths in km below the model top (default 5), used
        for events without a catalog depth (see ``use_catalog_trial``).
    fix_depth
        Hold each event's depth fixed at its trial depth: the catalog depth
        when used, else ``trial_depth`` (default False).
    min_stations, reading_error, ..., legacy_hypoinverse141
        The location settings of :func:`locate_arrays`; ``None`` takes the
        value of :data:`DEFAULTS`.

    Returns
    -------
    A copy of the catalog in which every located event has a new preferred
    origin (depth in m below sea level) with arrivals linked to the picks
    (residual, weight, distance, azimuth and takeoff angle), quality,
    uncertainties and comments with the model depth, depth datum,
    principal errors, remark and quality letter. Picks more than 6 minutes
    from an event's reference minute are skipped as Hypoinverse does (one
    :class:`PickSkippedWarning`). Events that cannot be located, located
    with fewer than ``min_stations`` weighted readings, or whose iterations
    stopped far from the stations (``d2far``) are unchanged, listed in one
    :class:`LocationFailedWarning`.
    """
    for key in replaced:
        if key in _REPLACED:
            raise TypeError(f"locate() does not take {key!r}: {_REPLACED[key]}")
        raise TypeError(f"locate() got an unexpected keyword argument {key!r}")
    settings = _given(locals())
    use_catalog_trial = (
        DEFAULTS["use_catalog_trial"]
        if use_catalog_trial is None
        else use_catalog_trial
    )
    weight_thresholds = (
        DEFAULTS["weight_thresholds"]
        if weight_thresholds is None
        else weight_thresholds
    )
    inputs = _catalog.collect(
        catalog,
        stations,
        weight_thresholds=weight_thresholds,
        use_catalog_trial=use_catalog_trial,
    )
    has_s = any(p.phase == "S" for ev in inputs.events for p in ev.picks)
    p_model, s_kw = _models(velocity_model, s_velocity_model, vp_vs, s_offset, has_s)
    # Fail on bad settings before the work and the copy of the catalog.
    _check(p_model, s_kw, _binding(settings))
    if use_catalog_trial:
        _catalog.trial_model_depths(inputs, p_model, **_binding(settings))
    out = locate_arrays(
        **inputs.arrays(),
        **inputs.trials(),
        p_model=p_model,
        station_site=inputs.site,
        **s_kw,
        **settings,
    )
    catalog = catalog.copy()
    _attach(catalog, inputs, out)
    return catalog


def _check(p_model, s_kw: dict, settings: dict) -> None:
    """Raise ValueError for invalid settings or models (no events located)."""
    empty_f, empty_i = np.zeros(0), np.zeros(0, dtype=np.int64)
    _hyp.locate(
        empty_f,
        empty_f,
        empty_f,
        np.zeros(1, dtype=np.int64),
        empty_i,
        empty_i,
        empty_f,
        empty_i,
        p_model=p_model,
        **s_kw,
        **settings,
    )


def _attach(catalog: Catalog, inputs: _catalog.Inputs, out: dict) -> None:
    solutions, failed, skipped = {}, {}, []
    start = 0
    for e, ev in enumerate(inputs.events):
        rows = range(start, start + len(ev.picks))
        start = rows.stop
        skipped.extend(
            ev.picks[k - rows.start].pick_id for k in rows if out["pick_skipped"][k]
        )
        status = int(out["status"][e])
        if status != 0:
            failed[ev.index] = STATUS[status]
            continue
        if out["stopped_far"][e]:
            failed[ev.index] = "stopped far from the stations (d2far)"
            continue
        arrivals = [
            _catalog.Arrival(
                p.pick_id,
                p.phase,
                residual=float(out["pick_residual"][k]),
                weight=float(out["pick_weight"][k]),
                distance=float(out["pick_distance"][k]),
                azimuth=float(out["pick_azimuth"][k]),
                takeoff=float(out["pick_takeoff"][k]),
            )
            for p, k in zip(ev.picks, rows, strict=True)
            if not out["pick_skipped"][k]
        ]
        solutions[ev.index] = _catalog.Solution(
            time=UTCDateTime(float(out["origin_time"][e])),
            latitude=float(out["latitude"][e]),
            longitude=float(out["longitude"][e]),
            depth=float(out["depth"][e]),
            model_depth=float(out["model_depth"][e]),
            datum=float(out["depth_datum"][e]),
            rms=float(out["rms"][e]),
            erh=float(out["erh"][e]),
            erz=float(out["erz"][e]),
            gap=float(out["gap"][e]),
            min_distance=float(out["min_distance"][e]),
            principal_errors=list(
                zip(
                    out["error_axis_azimuth"][e].tolist(),
                    out["error_axis_dip"][e].tolist(),
                    out["error_axis_length"][e].tolist(),
                    strict=True,
                )
            ),
            remark=str(out["remark"][e]),
            quality=str(out["quality"][e]),
            arrivals=arrivals,
        )
    _catalog.warn(
        PickSkippedWarning,
        "pick(s) more than 6 minutes from their event's reference minute left out",
        skipped,
    )
    _catalog.attach(catalog, solutions, failed)
