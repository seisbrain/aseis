"""
ObsPy catalogs for :mod:`aseis.growclust`: the only module of the package
that handles ObsPy objects. It turns a catalog into the events table of
:func:`aseis.growclust.relocate_tables` and attaches the results as new
origins. (It is to be replaced by the shared event-table layer of
``aseis.core``.)
"""

from __future__ import annotations

import copy
import time as _time
from collections.abc import Mapping

import numpy as np
import pandas as pd
from obspy import Catalog, UTCDateTime
from obspy.core.event import OriginQuality, OriginUncertainty, QuantityError

from aseis.core.events import attach_origin, make_origin, reference_origin
from aseis.core.stations import StationsLike, station_table
from aseis.core.velocity import VelocityModel
from aseis.growclust.core import PROGRAM, _check_sizes, _config, relocate_tables

_OUTPUTS = ("obspy", "tables", "pydantic")


def events_table(catalog: Catalog) -> pd.DataFrame:
    """
    The events table of a catalog: ``event_id``, ``time``, ``latitude``,
    ``longitude`` and ``depth`` (m) of each event's preferred origin (else
    its last origin; NaN without one), in catalog order.
    """
    rows = []
    for event in catalog:
        o = reference_origin(event)
        t = o.time if o is not None and o.time is not None else None
        rows.append(
            (
                str(event.resource_id),
                np.nan if t is None else t.ns,
                np.nan if o is None or o.latitude is None else o.latitude,
                np.nan if o is None or o.longitude is None else o.longitude,
                np.nan if o is None or o.depth is None else o.depth,
            )
        )
    table = pd.DataFrame(
        rows, columns=["event_id", "time", "latitude", "longitude", "depth"]
    )
    table["time"] = pd.to_datetime(table["time"], unit="ns")
    return table


def relocate(
    catalog: Catalog | pd.DataFrame,
    stations: StationsLike,
    differential_times: pd.DataFrame,
    velocity_model: VelocityModel | None = None,
    *,
    grids: Mapping | None = None,
    projection=None,
    output: str | None = None,
    inplace: bool = False,
    return_results: bool = False,
    **options,
):
    """
    Relocate a catalog with GrowClust (Trugman & Shearer, 2017) or, with a
    projection or travel-time grids, GrowClust3D (Trugman et al., 2023),
    rewritten in Rust.

    ``catalog`` is an ObsPy :class:`~obspy.core.event.Catalog` (the
    starting locations are the preferred origins, depths in m) or an events
    table (see :func:`aseis.growclust.relocate_tables`). ``stations`` is an
    ObsPy Inventory or a station table (elevations in m).
    ``differential_times``, ``velocity_model``, ``grids``, ``projection``
    and the keyword ``options`` (algorithm parameters, defaults in
    :data:`aseis.growclust.DEFAULTS`) are those of
    :func:`~aseis.growclust.relocate_tables`.

    ``output`` selects the result: ``"obspy"`` (the default for a Catalog)
    returns a catalog in which every relocated event has a new preferred
    origin (depth in m) with the cluster number, size, data counts and
    residuals in a comment, the RMS residual as ``quality.standard_error``
    and, with enough bootstrap resamples, the MAD uncertainties; other
    events keep their origins.
    ``"tables"`` (the default for a table) returns the result table of
    :func:`~aseis.growclust.relocate_tables`. ``"pydantic"`` is reserved
    for the shared event model and not available yet.

    With ``inplace=False`` (default) the input catalog is not changed: the
    result holds shallow copies of its events (see
    :func:`shallow_copy_catalog`), each with its own lists, so adding or
    removing origins, picks, magnitudes, focal mechanisms, comments and so
    on in the result (for example by a later ``inplace=True`` step) leaves
    the input unchanged. The objects in those lists (the existing origins,
    picks, ...) are shared with the input; replace rather than modify them.
    With ``inplace=True`` the new origins are added to the input catalog,
    which is returned.

    With ``return_results``, a tuple ``(result, results)`` where
    ``results`` is the binding's dict (depths in km) with
    ``catalog_index`` and ``timings`` (seconds: ``catalog`` conversion,
    ``collect``, ``tables``, ``rust``, ``copy``, ``attach``).
    """
    is_catalog = isinstance(catalog, Catalog)
    if not is_catalog and not isinstance(catalog, pd.DataFrame):
        raise TypeError(
            "catalog must be an ObsPy Catalog or a DataFrame, "
            f"got {type(catalog).__name__}"
        )
    output = output or ("obspy" if is_catalog else "tables")
    if output not in _OUTPUTS:
        raise ValueError(f"output must be one of {_OUTPUTS}, got {output!r}")
    if output == "pydantic":
        raise NotImplementedError(
            "output='pydantic' arrives with the shared aseis event model"
        )
    if output == "obspy" and not is_catalog:
        raise ValueError("output='obspy' needs an ObsPy Catalog")
    if inplace and output != "obspy":
        raise ValueError("inplace=True applies only to output='obspy'")
    if (velocity_model is None) == (grids is None):
        raise ValueError("give either a velocity_model or grids")
    # Check the parameters and sizes before converting or copying anything.
    config = _config(options, grids is not None or projection is not None)
    _check_sizes(catalog, (), differential_times, config)

    tic = _time.perf_counter()
    events = events_table(catalog) if is_catalog else catalog
    stas = station_table(stations)
    convert = _time.perf_counter() - tic
    table, results = relocate_tables(
        events,
        stas,
        differential_times,
        velocity_model,
        grids=grids,
        projection=projection,
        return_results=True,
        **options,
    )
    results["timings"]["catalog"] = convert
    if output == "tables":
        return (table, results) if return_results else table
    out = _attach(catalog, table, inplace, results["timings"])
    return (out, results) if return_results else out


def shallow_copy_catalog(catalog: Catalog) -> Catalog:
    """
    A copy of ``catalog`` whose events are shallow copies, each with its own
    list objects (``origins``, ``picks``, ``magnitudes``,
    ``focal_mechanisms``, ``amplitudes``, ``comments`` and the other list
    attributes), so appending to or removing from any list of the copy, or
    of the copy's catalog, leaves the input unchanged. The objects in the
    lists (an Origin, a Pick, ...) are shared: changing one of them in place
    changes the input as well.

    Self-contained, for adoption by ``aseis.core``. The attribute dict is
    copied directly: ``copy.copy`` goes through ``__reduce_ex__`` and
    ObsPy's attribute checks and is about 400 times slower (0.7 s per 1000
    events).
    """
    events = []
    for event in catalog:
        e = object.__new__(type(event))
        e.__dict__.update(
            {
                k: list(v) if isinstance(v, list) else v
                for k, v in event.__dict__.items()
            }
        )
        events.append(e)
    out = copy.copy(catalog)
    out.__dict__.update(
        {k: list(v) if isinstance(v, list) else v for k, v in catalog.__dict__.items()}
    )
    out.events = events
    return out


def _attach(catalog: Catalog, table: pd.DataFrame, inplace: bool, timings: dict):
    """New preferred origins for the relocated rows of ``table``."""
    tic = _time.perf_counter()
    out = catalog if inplace else shallow_copy_catalog(catalog)
    timings["copy"] = _time.perf_counter() - tic
    tic = _time.perf_counter()
    ns = table["time"].to_numpy("datetime64[ns]").astype(np.int64)
    cols = {c: table[c].to_numpy() for c in table.columns}
    for k in np.flatnonzero(cols["relocated"]):
        origin = make_origin(
            PROGRAM,
            time=UTCDateTime(ns=int(ns[k])),
            latitude=float(cols["latitude"][k]),
            longitude=float(cols["longitude"][k]),
            depth_km=float(cols["depth"][k]) / 1000.0,
            comments=[
                f"GrowClust cluster {cols['cluster'][k]} with "
                f"{cols['cluster_size'][k]} events; {cols['n_pairs'][k]} pairs, "
                f"{cols['n_dt_p'][k]} P and {cols['n_dt_s'][k]} S differential "
                f"times; rms P {cols['rms_p'][k]:.3f} s, rms S "
                f"{cols['rms_s'][k]:.3f} s"
            ],
            depth_type="from location",
            quality=OriginQuality(standard_error=float(cols["standard_error"][k])),
        )
        if np.isfinite(cols["horizontal_uncertainty"][k]):
            origin.origin_uncertainty = OriginUncertainty(
                horizontal_uncertainty=float(cols["horizontal_uncertainty"][k]),
                preferred_description="horizontal uncertainty",
            )
            origin.depth_errors = QuantityError(
                uncertainty=float(cols["vertical_uncertainty"][k])
            )
            origin.time_errors = QuantityError(
                uncertainty=float(cols["time_uncertainty"][k])
            )
        attach_origin(out[k], origin)
    timings["attach"] = _time.perf_counter() - tic
    return out
