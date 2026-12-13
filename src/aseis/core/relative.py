"""Differential times and station codes for relative relocation programs."""

from __future__ import annotations

import itertools
import math

import pandas as pd
from obspy import Catalog
from obspy.geodetics import gps2dist_azimuth

from aseis.core.events import pick_table, reference_origin

#: Columns of a differential time table. dt is the travel time at event 1
#: minus the travel time at event 2 (the HypoDD dt.cc convention); weight is
#: a cross-correlation coefficient or another weight between 0 and 1.
DT_COLUMNS = ["event_id_1", "event_id_2", "network", "station", "phase", "dt", "weight"]


def station_codes(keys, max_length: int) -> dict[tuple[str, str], str]:
    """
    Assign unique codes of at most ``max_length`` characters to (network,
    station) pairs: the station code when unique, else network + station
    when that fits, else a generated code.
    """
    keys = sorted(set(keys))
    by_station: dict[str, list] = {}
    for net, sta in keys:
        by_station.setdefault(sta, []).append(net)
    codes, used = {}, set()
    for net, sta in keys:
        candidates = []
        if len(by_station[sta]) == 1:
            candidates.append(sta)
        candidates.append(f"{net}{sta}")
        code = next(
            (c for c in candidates if len(c) <= max_length and c not in used), None
        )
        if code is None:
            for i in itertools.count(1):
                code = f"Z{i:0{max_length - 1}d}"
                if code not in used:
                    break
        codes[(net, sta)] = code
        used.add(code)
    return codes


def check_differential_times(dt: pd.DataFrame) -> pd.DataFrame:
    """Validate a differential time table and normalize its types."""
    missing = set(DT_COLUMNS) - set(dt.columns)
    if missing:
        raise ValueError(f"differential times are missing columns {sorted(missing)}")
    out = dt[DT_COLUMNS].copy()
    out["event_id_1"] = out["event_id_1"].astype(str)
    out["event_id_2"] = out["event_id_2"].astype(str)
    out["phase"] = out["phase"].astype(str).str[:1].str.upper()
    if not out["phase"].isin(["P", "S"]).all():
        raise ValueError("differential time phases must be P or S")
    return out


def catalog_differential_times(
    catalog: Catalog,
    max_separation_km: float = 10.0,
    min_links: int = 1,
) -> pd.DataFrame:
    """
    Differential travel times between event pairs from catalog picks.

    For every pair of events whose reference origins are at most
    ``max_separation_km`` apart, the travel-time differences (pick time minus
    origin time) of the P and S phases picked at the same station by both
    events are returned with weight 1. Pairs with fewer than ``min_links``
    observations are dropped. This is the catalog counterpart of waveform
    cross-correlation differential times.
    """
    picks = pick_table(catalog)
    origins = {}
    for i, event in enumerate(catalog):
        origin = reference_origin(event)
        if (
            origin is not None
            and origin.latitude is not None
            and origin.time is not None
        ):
            origins[i] = origin
    travel = {}
    for row in picks.itertuples(index=False):
        if row.event_index in origins:
            key = (row.network, row.station, row.phase)
            travel.setdefault(row.event_index, {}).setdefault(
                key, row.time - origins[row.event_index].time
            )
    rows = []
    for i, j in itertools.combinations(sorted(travel), 2):
        oi, oj = origins[i], origins[j]
        hdist = gps2dist_azimuth(oi.latitude, oi.longitude, oj.latitude, oj.longitude)[
            0
        ]
        zdist = (oi.depth or 0.0) - (oj.depth or 0.0)
        if math.hypot(hdist, zdist) / 1000.0 > max_separation_km:
            continue
        common = travel[i].keys() & travel[j].keys()
        if len(common) < min_links:
            continue
        id_i, id_j = str(catalog[i].resource_id), str(catalog[j].resource_id)
        for net, sta, phase in sorted(common):
            rows.append(
                (
                    id_i,
                    id_j,
                    net,
                    sta,
                    phase,
                    travel[i][(net, sta, phase)] - travel[j][(net, sta, phase)],
                    1.0,
                )
            )
    return pd.DataFrame(rows, columns=DT_COLUMNS)


def event_numbers(catalog: Catalog) -> dict[str, int]:
    """Map event resource ids to 1-based event numbers (catalog order)."""
    return {str(ev.resource_id): i + 1 for i, ev in enumerate(catalog)}


def max_station_distance(catalog: Catalog, coords: dict) -> float:
    """Largest epicentral distance (km) between a reference origin and a station."""
    best = 0.0
    for event in catalog:
        origin = reference_origin(event)
        if origin is None or origin.latitude is None:
            continue
        for lat, lon in coords.values():
            best = max(
                best,
                gps2dist_azimuth(origin.latitude, origin.longitude, lat, lon)[0]
                / 1000.0,
            )
    return best


__all__ = [
    "DT_COLUMNS",
    "catalog_differential_times",
    "check_differential_times",
    "event_numbers",
    "max_station_distance",
    "station_codes",
]
