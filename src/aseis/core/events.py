"""Read picks from, and add results to, ObsPy catalogs."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from obspy import Catalog, UTCDateTime
from obspy.core.event import (
    Arrival,
    Comment,
    CreationInfo,
    Event,
    Origin,
    OriginQuality,
    ResourceIdentifier,
)

import aseis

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


def normalize_phase(hint: str | None) -> str | None:
    """Map a phase hint (P, Pg, Pn, s, Sg, ...) to 'P' or 'S', else None."""
    if not hint:
        return None
    first = hint.strip()[:1].upper()
    return first if first in ("P", "S") else None


def reference_origin(event: Event) -> Origin | None:
    """Return the preferred origin of an event, else its last origin."""
    origin = event.preferred_origin()
    if origin is None and event.origins:
        origin = event.origins[-1]
    return origin


def pick_table(catalog: Catalog | Event, phases=("P", "S")) -> pd.DataFrame:
    """
    Return one row per pick of a P or S phase.

    The phase column is the phase hint (or the reference origin's arrival
    phase if the pick has no hint) normalized to P or S. time_weight comes
    from the arrival of the event's reference origin that uses the pick.
    """
    events = [catalog] if isinstance(catalog, Event) else list(catalog)
    rows = []
    for i, event in enumerate(events):
        origin = reference_origin(event)
        arrivals = {}
        if origin is not None:
            arrivals = {str(a.pick_id): a for a in origin.arrivals if a.pick_id}
        for pick in event.picks:
            wid = pick.waveform_id
            if wid is None or not wid.station_code:
                continue
            arrival = arrivals.get(str(pick.resource_id))
            hint = pick.phase_hint or (arrival.phase if arrival else None)
            phase = normalize_phase(hint)
            if phase not in phases:
                continue
            terr = pick.time_errors
            unc = terr.uncertainty if terr is not None else None
            if unc is None and terr is not None and terr.lower_uncertainty is not None:
                unc = 0.5 * (
                    (terr.lower_uncertainty or 0) + (terr.upper_uncertainty or 0)
                )
            weight = arrival.time_weight if arrival is not None else None
            rows.append(
                (
                    i,
                    str(event.resource_id),
                    str(pick.resource_id),
                    wid.network_code or "",
                    wid.station_code,
                    wid.location_code or "",
                    wid.channel_code or "",
                    phase,
                    hint,
                    pick.time,
                    pick.polarity,
                    pick.onset,
                    np.nan if unc is None else float(unc),
                    np.nan if weight is None else float(weight),
                )
            )
    return pd.DataFrame(rows, columns=PICK_COLUMNS)


def new_id(program: str, kind: str) -> ResourceIdentifier:
    """Return a new resource identifier for an object made by a program."""
    return ResourceIdentifier(prefix=f"smi:local/aseis/{program}/{kind}")


def creation_info(program: str) -> CreationInfo:
    """Return creation info marking an object as made by aseis and a program."""
    return CreationInfo(
        author=f"aseis/{program}",
        creation_time=UTCDateTime(),
        version=aseis.__version__,
    )


def make_origin(
    program: str,
    *,
    time: UTCDateTime,
    latitude: float,
    longitude: float,
    depth_km: float,
    comments: list[str] | None = None,
    **kwargs,
) -> Origin:
    """Return a new origin with aseis method and creation information."""
    origin = Origin(
        resource_id=new_id(program, "origin"),
        time=time,
        latitude=latitude,
        longitude=longitude,
        depth=depth_km * 1000.0,
        method_id=ResourceIdentifier(f"smi:local/aseis/method/{program}"),
        creation_info=creation_info(program),
        **kwargs,
    )
    for text in comments or []:
        origin.comments.append(Comment(text=text))
    return origin


def make_arrival(program: str, pick_id: str, phase: str, **kwargs) -> Arrival:
    """Return a new arrival referencing a pick; NaN values are dropped."""
    clean = {
        k: v
        for k, v in kwargs.items()
        if v is not None and not (isinstance(v, float) and math.isnan(v))
    }
    return Arrival(
        resource_id=new_id(program, "arrival"),
        pick_id=ResourceIdentifier(pick_id),
        phase=phase,
        **clean,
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
