"""
Catalog reading shared by :mod:`aseis.hypodd` and the reference wrapper
:mod:`aseis.reference.hypodd`, so both give HypoDD the same events,
stations, picks and differential times.

Events and picks are read through obsplus tables (``events_to_df``,
``picks_to_df``) and stations through :func:`aseis.core.stations.
station_table`, so DataFrames in those schemas can replace the Catalog and
the Inventory.

HypoDD measures depths from the top of its velocity model and treats
sources above it as air quakes. Both paths therefore use the top of the
model (``velocity_model.depth[0]``, km below sea level) as the datum:
event depths and layer tops are given relative to it, and station
elevations as heights above it (HypoDD puts stations below the datum on
it).
"""

from __future__ import annotations

import copy
import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import obsplus
import pandas as pd
from obspy import Catalog, Inventory, UTCDateTime
from obspy.core.event import Comment, OriginUncertainty, QuantityError

from aseis.core.events import attach_origin, make_origin, new_id
from aseis.core.relative import check_differential_times, station_codes
from aseis.core.stations import station_table
from aseis.core.velocity import VelocityModel
from aseis.hypodd.io import _phase_codes

PROGRAM = "hypodd"

#: Longest station code of the HypoDD files.
STATION_CODE_LENGTH = 7

#: Event ids listed in one warning; the count covers all of them.
MAX_LISTED = 20

#: Columns an events DataFrame (obsplus ``events_to_df`` schema) needs.
EVENT_COLUMNS = ("event_id", "time", "latitude", "longitude", "depth")

#: Columns a picks DataFrame (obsplus ``picks_to_df`` schema) needs.
PICK_COLUMNS = ("resource_id", "event_id", "network", "station", "phase_hint", "time")

#: Warnings are attributed to the first caller outside the aseis package.
_PACKAGE = (os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep,)

#: Status of events that are not given to HypoDD (incomplete origin).
SKIPPED = -1

#: Largest difference (s) between ``dt`` and ``travel_time_1 -
#: travel_time_2`` in a differential time table (the core table rounds
#: travel times to microseconds).
DT_TOLERANCE = 2e-6


class HypoddWarning(UserWarning):
    """Base class of the warnings of :mod:`aseis.hypodd`."""


class EventSkippedWarning(HypoddWarning):
    """Events left out: no origin, or one without a time, latitude,
    longitude or depth."""


class DataDroppedWarning(HypoddWarning):
    """Picks or differential times dropped: unknown station or event."""


class NotRelocatedWarning(HypoddWarning):
    """Events that kept their origin because HypoDD did not relocate them."""


def warn(
    category: type[HypoddWarning],
    what: str,
    items: Sequence[str],
    count: int | None = None,
) -> None:
    """
    One warning of ``category``: ``count`` (default: the number of
    ``items``) ``what``, listing the distinct ``items`` (event ids, stations
    and details). It is attributed to the caller's code.
    """
    if not items:
        return
    items = list(dict.fromkeys(items))
    listed = ", ".join(items[:MAX_LISTED])
    more = f" and {len(items) - MAX_LISTED} more" if len(items) > MAX_LISTED else ""
    n = len(items) if count is None else count
    warnings.warn(f"{n} {what}: {listed}{more}", category, skip_file_prefixes=_PACKAGE)


def pick_weights(uncertainty: np.ndarray, reference: float) -> np.ndarray:
    """HypoDD a-priori weights of picks: 1 up to ``reference`` s of
    uncertainty, then ``(reference / uncertainty) ** 2``; 1 without an
    uncertainty."""
    u = np.asarray(uncertainty, dtype=np.float64)
    known = np.isfinite(u) & (u > 0)
    w = np.ones(len(u))
    w[known] = np.minimum(1.0, (reference / u[known]) ** 2)
    return w


def _require(frame: pd.DataFrame, columns: Sequence[str], what: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"the {what} DataFrame is missing the columns {missing}")


def event_frame(catalog: Catalog | pd.DataFrame) -> pd.DataFrame:
    """The events table (obsplus schema: preferred, else last, origins;
    depths and uncertainties in m) of a Catalog, or a checked copy of an
    events DataFrame."""
    if isinstance(catalog, pd.DataFrame):
        _require(catalog, EVENT_COLUMNS, "events")
        frame = catalog.reset_index(drop=True)
    elif isinstance(catalog, Catalog):
        frame = obsplus.events_to_df(catalog)
    else:
        raise TypeError("catalog must be an obspy Catalog or an events DataFrame")
    ids = frame["event_id"].astype(str)
    if ids.duplicated().any():
        raise ValueError("event ids must be unique")
    return frame


def _arrival_phases(catalog: Catalog) -> dict[str, str]:
    """Phase of each pick id among the arrivals of the (preferred, else
    last) origins."""
    phases = {}
    for event in catalog:
        origin = event.preferred_origin() or (
            event.origins[-1] if event.origins else None
        )
        for arrival in origin.arrivals if origin is not None else ():
            if arrival.phase and arrival.pick_id is not None:
                phases[str(arrival.pick_id)] = str(arrival.phase)
    return phases


def pick_frame(
    catalog: Catalog | pd.DataFrame, picks: pd.DataFrame | None
) -> pd.DataFrame:
    """
    The picks table (obsplus schema) of a Catalog, or ``picks``. Picks of
    a Catalog without a phase hint take the phase of their arrival at the
    (preferred, else last) origin.
    """
    if picks is not None:
        if not isinstance(picks, pd.DataFrame):
            raise TypeError("picks must be a DataFrame")
        _require(picks, PICK_COLUMNS, "picks")
        return picks
    if isinstance(catalog, pd.DataFrame):
        raise ValueError(
            "catalog differential times need picks: give picks with an events "
            "DataFrame, or use_catalog=False"
        )
    frame = obsplus.picks_to_df(catalog)
    hint = frame["phase_hint"].fillna("").astype(str).str.strip()
    if len(frame) and (hint == "").any():
        phases = frame["resource_id"].astype(str).map(_arrival_phases(catalog))
        frame["phase_hint"] = hint.where(hint != "", phases).fillna("")
    return frame


def station_frame(stations: Inventory | pd.DataFrame) -> pd.DataFrame:
    """One row per network and station (the first channel's coordinates,
    or the station's for stations without channels) of an Inventory or a
    stations DataFrame (network, station, latitude, longitude, elevation
    in m)."""
    if not isinstance(stations, Inventory | pd.DataFrame):
        raise TypeError("stations must be an obspy Inventory or a stations DataFrame")
    return station_table(stations)


def _numbers(frame: pd.DataFrame, name: str, scale: float = 1.0) -> np.ndarray:
    """A numeric column (NaN where missing or not a number), scaled."""
    if name not in frame.columns:
        return np.full(len(frame), np.nan)
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(np.float64) * scale


def _times(values) -> np.ndarray:
    """datetime64[ns] of a time column (NaT where missing)."""
    return pd.to_datetime(pd.Series(values), errors="coerce").to_numpy("datetime64[ns]")


@dataclass
class Inputs:
    """An events table and stations in HypoDD's terms."""

    #: Datum: depth (km below sea level) of the top of the model.
    datum: float
    #: Row in the events table of each event given to HypoDD.
    rows: np.ndarray
    #: Event id of each event given to HypoDD.
    event_ids: list[str]
    #: Event columns (``id``: events-table row + 1; time in s since 1970;
    #: depth in km below the datum; errors in km; NaN when unknown).
    events: dict[str, np.ndarray]
    #: Origin time of each event (datetime64[ns]).
    times: np.ndarray
    #: (network, station) of each station row.
    station_keys: list[tuple[str, str]]
    #: HypoDD station code of each station row.
    codes: list[str]
    #: Station columns (elevation in m above the datum).
    stations: dict[str, np.ndarray]
    #: Why each events-table row was skipped ('' for the events given to
    #: HypoDD).
    reasons: list[str]


def model_columns(model: VelocityModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Layer tops (km below the datum), vp and vs of a model."""
    top = np.ascontiguousarray(model.depth - model.depth[0], dtype=np.float64)
    return (
        top,
        np.ascontiguousarray(model.vp, dtype=np.float64),
        np.ascontiguousarray(model.vs, dtype=np.float64),
    )


def collect(
    events: pd.DataFrame, stations: Inventory | pd.DataFrame, model: VelocityModel
) -> Inputs:
    """
    The events of an events table (:func:`event_frame`) with a complete
    origin, and the stations, in HypoDD's terms; events without one are
    skipped with an :class:`EventSkippedWarning`.
    """
    datum = float(model.depth[0])
    times = _times(events["time"])
    lat, lon = _numbers(events, "latitude"), _numbers(events, "longitude")
    depth = _numbers(events, "depth", 1e-3)
    missing = {
        "time": np.isnat(times),
        "latitude": ~np.isfinite(lat),
        "longitude": ~np.isfinite(lon),
        "depth": ~np.isfinite(depth),
    }
    absent = [[k for k, m in missing.items() if m[i]] for i in range(len(events))]
    reasons = [
        ""
        if not a
        else "no origin"
        if len(a) == len(missing)
        else f"no {', '.join(a)} in its origin"
        for a in absent
    ]
    ok = np.array([not r for r in reasons], dtype=bool)
    ids = events["event_id"].astype(str).to_numpy()
    warn(
        EventSkippedWarning,
        "event(s) without a complete origin skipped (they are returned unchanged)",
        [f"{ids[i]} ({reasons[i]})" for i in np.flatnonzero(~ok)],
    )
    rows = np.flatnonzero(ok)
    ns = times[rows].astype(np.int64)
    cols = {
        "id": rows.astype(np.int64) + 1,
        "time": (ns // 1_000_000_000) + (ns % 1_000_000_000) / 1e9,
        "latitude": lat[rows],
        "longitude": lon[rows],
        "depth": depth[rows] - datum,
        "magnitude": _numbers(events, "magnitude")[rows],
        "horizontal_error": _numbers(events, "horizontal_uncertainty", 1e-3)[rows],
        "depth_error": _numbers(events, "vertical_uncertainty", 1e-3)[rows],
        "rms": _numbers(events, "standard_error")[rows],
    }
    table = station_frame(stations)
    keys = list(zip(table["network"], table["station"], strict=True))
    codes = station_codes(keys, STATION_CODE_LENGTH)
    return Inputs(
        datum=datum,
        rows=rows,
        event_ids=list(ids[rows]),
        events={k: np.ascontiguousarray(v) for k, v in cols.items()},
        times=times[rows],
        station_keys=keys,
        codes=[codes[k] for k in keys],
        stations={
            "latitude": _numbers(table, "latitude"),
            "longitude": _numbers(table, "longitude"),
            "elevation": _numbers(table, "elevation") + datum * 1000.0,
        },
        reasons=reasons,
    )


def catalog_picks(
    picks: pd.DataFrame, inputs: Inputs, reference_uncertainty: float
) -> tuple[dict[str, np.ndarray], list[str], list[str]]:
    """
    The P and S picks of a picks table (:func:`pick_frame`) of the events
    of ``inputs``, the first per event, station and phase, as pick
    columns (time: travel time in s from the event's origin; the weight
    from the uncertainty, else the mean of the lower and upper
    uncertainties); their pick ids; and the station (network.station) of
    each pick dropped at an unknown station.
    """
    hint = picks["phase_hint"].fillna("").astype(str).str.strip().str[:1].str.upper()
    event = (
        picks["event_id"]
        .astype(str)
        .map(pd.Series(np.arange(len(inputs.event_ids)), index=inputs.event_ids))
    )
    station_row = {k: r for r, k in enumerate(inputs.station_keys)}
    keys = list(
        zip(
            picks["network"].fillna("").astype(str),
            picks["station"].astype(str),
            strict=True,
        )
    )
    station = pd.Series([station_row.get(k) for k in keys], dtype=object)
    time = _times(picks["time"])
    usable = hint.isin(["P", "S"]).to_numpy() & event.notna().to_numpy()
    usable &= ~np.isnat(time)
    known = station.notna().to_numpy()
    table = pd.DataFrame(
        {
            "event": event.to_numpy(),
            "station": station.to_numpy(),
            "phase": hint.to_numpy(),
        }
    )[usable & known]
    pos = np.flatnonzero(~table.duplicated(["event", "station", "phase"]).to_numpy())
    table = table.iloc[pos]
    pos = table.index.to_numpy()
    ev = table["event"].to_numpy(np.int64)
    travel = (time[pos] - inputs.times[ev]).astype(np.int64) / 1e9
    unc = _numbers(picks, "uncertainty")
    bounds = 0.5 * (
        _numbers(picks, "lower_uncertainty") + _numbers(picks, "upper_uncertainty")
    )
    unc = np.where(np.isfinite(unc), unc, bounds)[pos]
    out = {
        "event": ev,
        "station": table["station"].to_numpy(np.int64),
        "time": np.ascontiguousarray(travel, dtype=np.float64),
        "weight": pick_weights(unc, reference_uncertainty),
        "phase": _phase_codes(table["phase"].to_numpy()),
    }
    ids = [str(i) for i in picks["resource_id"].to_numpy()[pos]]
    unknown = [".".join(keys[k]) for k in np.flatnonzero(usable & ~known)]
    return out, ids, unknown


def differential_time_columns(
    dt: pd.DataFrame, inputs: Inputs, kind: str
) -> tuple[dict[str, np.ndarray], list[str], int]:
    """
    Columns of a differential time table (:data:`aseis.core.relative.
    DT_COLUMNS`) for HypoDD, ``kind`` 'ct' (catalog) or 'cc'
    (cross-correlation, origin time correction 0). ``dt`` is the data:
    catalog rows get travel_time_1 = dt and travel_time_2 = 0, or the
    table's travel_time_1 and travel_time_2 columns when it has them and
    they agree with ``dt`` (a ValueError otherwise). Rows of events or
    stations not in ``inputs`` are dropped; returns the columns, the
    unknown event ids and stations, and the number of rows dropped.
    """
    table = check_differential_times(dt)
    event_row = {e: r for r, e in enumerate(inputs.event_ids)}
    station_row = {k: r for r, k in enumerate(inputs.station_keys)}
    id1 = table["event_id_1"].astype(str).to_numpy()
    id2 = table["event_id_2"].astype(str).to_numpy()
    keys = list(zip(table["network"], table["station"], strict=True))
    e1 = np.array([event_row.get(e, -1) for e in id1], dtype=np.int64)
    e2 = np.array([event_row.get(e, -1) for e in id2], dtype=np.int64)
    sta = np.array([station_row.get(k, -1) for k in keys], dtype=np.int64)
    keep = (e1 >= 0) & (e2 >= 0) & (sta >= 0)
    unknown = sorted(
        {e for e, r in zip(id1, e1, strict=True) if r < 0}
        | {e for e, r in zip(id2, e2, strict=True) if r < 0}
    ) + sorted({".".join(k) for k, r in zip(keys, sta, strict=True) if r < 0})
    values = table["dt"].to_numpy(np.float64)
    out = {
        "event_1": e1[keep],
        "event_2": e2[keep],
        "station": sta[keep],
        "phase": _phase_codes(table["phase"].to_numpy())[keep],
        "weight": table["weight"].to_numpy(np.float64)[keep],
    }
    if kind == "ct":
        if {"travel_time_1", "travel_time_2"} <= set(dt.columns):
            tt1 = pd.to_numeric(dt["travel_time_1"]).to_numpy(np.float64)
            tt2 = pd.to_numeric(dt["travel_time_2"]).to_numpy(np.float64)
            bad = np.flatnonzero(~(np.abs(tt1 - tt2 - values) <= DT_TOLERANCE))
            if len(bad):
                raise ValueError(
                    f"catalog differential times: dt differs from travel_time_1 - "
                    f"travel_time_2 in {len(bad)} row(s) (first at position "
                    f"{bad[0]}); drop the travel_time columns after editing dt"
                )
            out["travel_time_1"] = tt1[keep]
            out["travel_time_2"] = tt2[keep]
        else:
            out["travel_time_1"] = values[keep]
            out["travel_time_2"] = np.zeros(int(keep.sum()))
    else:
        out["dt"] = values[keep]
        out["origin_time_correction"] = np.zeros(int(keep.sum()))
    return out, unknown, int((~keep).sum())


def _shallow(obj):
    """A copy of an ObsPy event object with new lists and the same items.
    The attribute dict is copied directly: ``copy.copy`` goes through
    ``__reduce_ex__`` and ObsPy's attribute checks and is much slower."""
    new = object.__new__(type(obj))
    new.__dict__.update(
        {k: list(v) if isinstance(v, list) else v for k, v in obj.__dict__.items()}
    )
    return new


def shallow_catalog(catalog: Catalog) -> Catalog:
    """
    A copy of ``catalog`` whose events and their origins are shallow
    copies with new lists (comments, origins, picks, magnitudes,
    arrivals, ...): adding to or removing from any list of the catalog,
    an event or an origin of the copy leaves ``catalog`` unchanged. The
    other objects (picks, arrivals, magnitudes, ...) are shared.
    """
    out = copy.copy(catalog)
    out.__dict__.update(
        {k: list(v) if isinstance(v, list) else v for k, v in catalog.__dict__.items()}
    )
    events = []
    for event in catalog:
        new = _shallow(event)
        new.origins = [_shallow(o) for o in event.origins]
        events.append(new)
    out.events = events
    return out


def _finite(v) -> float | None:
    v = float(v)
    return v if np.isfinite(v) else None


def add_origins(catalog: Catalog, frame: pd.DataFrame) -> None:
    """Add the relocated origins of a :func:`aseis.hypodd.relocate_df`
    table to the events of ``catalog`` (matched by resource id), and a
    comment to the events that HypoDD did not relocate; skipped events
    are left unchanged."""
    by_id = {str(e.resource_id): e for e in catalog}
    for row in frame.itertuples(index=False):
        event = by_id[row.event_id]
        if row.status == SKIPPED:
            continue
        if not row.relocated:
            event.comments.append(
                Comment(
                    resource_id=new_id(PROGRAM, "comment"),
                    text=f"HypoDD (aseis): not relocated ({row.reason})",
                )
            )
            continue
        rms_text = ", ".join(
            f"rms {k} {v:.4f} s"
            for k, v in (("cc", row.rms_cc), ("ct", row.rms_ct))
            if np.isfinite(v)
        )
        origin = make_origin(
            PROGRAM,
            time=UTCDateTime(row.time.value / 1e9),
            latitude=float(row.latitude),
            longitude=float(row.longitude),
            depth_km=float(row.depth) / 1000.0,
            comments=[
                f"HypoDD cluster {int(row.cluster)}; {row.n_cc_p} P and "
                f"{row.n_cc_s} S cross-correlation, {row.n_ct_p} P and "
                f"{row.n_ct_s} S catalog differential times"
                + (f"; {rms_text}" if rms_text else "")
            ],
            depth_type="from location",
        )
        if np.isfinite(row.horizontal_uncertainty):
            # The errors are 1.96 sigma: a 95% confidence level.
            origin.origin_uncertainty = OriginUncertainty(
                horizontal_uncertainty=float(row.horizontal_uncertainty),
                min_horizontal_uncertainty=float(row.min_horizontal_uncertainty),
                max_horizontal_uncertainty=float(row.max_horizontal_uncertainty),
                azimuth_max_horizontal_uncertainty=float(
                    row.azimuth_max_horizontal_uncertainty
                ),
                preferred_description="uncertainty ellipse",
                confidence_level=95.0,
            )
        ez = _finite(row.vertical_uncertainty)
        if ez is not None:
            origin.depth_errors = QuantityError(uncertainty=ez, confidence_level=95.0)
        et = _finite(row.time_uncertainty)
        if et is not None:
            origin.time_errors = QuantityError(uncertainty=et, confidence_level=95.0)
        attach_origin(event, origin)
