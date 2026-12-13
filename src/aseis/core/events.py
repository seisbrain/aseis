"""
ObsPy-object helpers of the reference wrappers: a pick table and result
objects, all made on the event-table path (:mod:`aseis.core.tables`,
:mod:`aseis.core.select`), so there is one rule for each.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.core.event import (
    Arrival,
    CreationInfo,
    Event,
    Origin,
    OriginQuality,
    ResourceIdentifier,
)

import aseis
from aseis.core import _objects, select, tables
from aseis.core.times import to_datetime64, to_utcdatetimes

PICK_COLUMNS = [
    "event_index",
    "event_id",
    "pick_id",
    "network",
    "station",
    "location",
    "channel",
    "phase",
    "phase_hint",
    "time",
    "polarity",
    "onset",
    "uncertainty",
    "time_weight",
]


def reference_origin(event: Event) -> Origin | None:
    """Return the preferred origin of an event, else its last origin."""
    origin = event.preferred_origin()
    if origin is None and event.origins:
        origin = event.origins[-1]
    return origin


def _none(values) -> list:
    return [v if v else None for v in values]


def pick_table(catalog, phases=("P", "S")) -> pd.DataFrame:
    """
    One row per pick of the given phases (:func:`aseis.core.select.phase_picks`
    on the catalog's tables), with ``time`` as ``UTCDateTime`` and
    ``event_index`` the event's position in ``catalog.events``.

    ``phase`` is P or S; ``phase_hint`` is the pick's hint, or the phase of
    the reference origin's arrival that uses the pick. Missing text is None.
    """
    events = tables._events_of(catalog)
    t = tables.to_tables(catalog)
    picks = select.phase_picks(t, phases)
    index = pd.Index(_objects.event_keys(events)).get_indexer(picks["event_id"])
    ids = np.array([str(e.resource_id) for e in events], dtype=object)
    hint = picks["phase_hint"].to_numpy(dtype=object)
    blank = hint == ""
    if blank.any():
        arrivals = t.arrivals
        pos = tables._keys(arrivals, "event_id", "resource_id").get_indexer(
            tables._keys(picks, "event_id", "arrival_id")
        )
        hint = hint.copy()
        hint[blank] = arrivals["phase"].to_numpy(dtype=object)[pos[blank]]
    return pd.DataFrame(
        {
            "event_index": index,
            "event_id": ids[index] if len(index) else [],
            "pick_id": picks["resource_id"].to_numpy(dtype=object),
            "network": picks["network"].to_numpy(dtype=object),
            "station": picks["station"].to_numpy(dtype=object),
            "location": picks["location"].to_numpy(dtype=object),
            "channel": picks["channel"].to_numpy(dtype=object),
            "phase": picks["phase"].to_numpy(dtype=object),
            "phase_hint": _none(hint),
            "time": to_utcdatetimes(picks["time"].to_numpy()),
            "polarity": _none(picks["polarity"].tolist()),
            "onset": _none(picks["onset"].tolist()),
            "uncertainty": picks["uncertainty"].to_numpy(dtype=np.float64),
            "time_weight": picks["time_weight"].to_numpy(dtype=np.float64),
        },
        columns=PICK_COLUMNS,
    )


def new_id(program: str, kind: str) -> ResourceIdentifier:
    """A new resource identifier (:func:`aseis.core.tables.new_ids`)."""
    return ResourceIdentifier(tables.new_ids(program, kind, 1)[0])


def creation_info(program: str) -> CreationInfo:
    """Creation info of :func:`aseis.core.tables.new_rows` as an ObsPy object."""
    return CreationInfo(
        author=f"aseis/{program}",
        creation_time=UTCDateTime(),
        version=aseis.__version__,
    )


def _build(table: str, program: str, **columns):
    rows = tables.new_rows(table, program, event_id="-", **columns)
    k = _objects.ObsPyKit()
    if table == "origins":
        return _objects.build_origins(rows, {}, k)[0]
    return _objects.build_arrivals(rows, k)[0]


def make_origin(
    program: str,
    *,
    time: UTCDateTime,
    latitude: float,
    longitude: float,
    depth_km: float,
    comments: list[str] | None = None,
    **columns,
) -> Origin:
    """
    A new ObsPy origin made as :func:`aseis.core.tables.new_rows` makes
    origins rows; ``columns`` are further origins columns
    (:data:`aseis.core.schema.ORIGIN_SCHEMA`).
    """
    texts = np.empty(1, dtype=object)
    texts[0] = tuple(comments or ())
    return _build(
        "origins",
        program,
        time=to_datetime64([time]),
        latitude=latitude,
        longitude=longitude,
        depth=depth_km * 1000.0,
        comments=texts,
        **columns,
    )


def make_arrival(program: str, pick_id: str, phase: str, **columns) -> Arrival:
    """
    A new ObsPy arrival referencing a pick, made as arrivals rows are;
    ``columns`` are arrivals columns, None and NaN meaning missing.
    """
    columns = {k: (np.nan if v is None else v) for k, v in columns.items()}
    return _build(
        "arrivals", program, origin_id="-", pick_id=str(pick_id), phase=phase, **columns
    )


def attach_origin(event: Event, origin: Origin, preferred: bool = True) -> None:
    """Append an origin to an event and optionally make it preferred."""
    event.origins.append(origin)
    if preferred:
        event.preferred_origin_id = origin.resource_id


def origin_quality(
    origin: Origin, pick_stations: dict[str, tuple[str, str]], **kwargs
) -> OriginQuality:
    """
    Return an OriginQuality with phase and station counts of the origin's
    arrivals; ``pick_stations`` maps pick ids to (network, station).
    """
    used = [a for a in origin.arrivals if (a.time_weight is None or a.time_weight > 0)]
    stations = {pick_stations.get(str(a.pick_id)) for a in used} - {None}
    kwargs.setdefault("used_phase_count", len(used))
    kwargs.setdefault("associated_phase_count", len(origin.arrivals))
    kwargs.setdefault("used_station_count", len(stations))
    kwargs.setdefault(
        "associated_station_count",
        len({pick_stations.get(str(a.pick_id)) for a in origin.arrivals} - {None}),
    )
    return OriginQuality(**kwargs)
