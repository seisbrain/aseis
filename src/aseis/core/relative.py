"""Differential times and station codes for relative relocation programs."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from aseis.core import _objects, geo, select, tables
from aseis.core import warnings as aw
from aseis.core._keys import id_strings, isin
from aseis.core.checks import require_columns

#: Required columns of a differential time table. dt is the travel time at
#: event 1 minus the travel time at event 2 (the HypoDD dt.cc convention);
#: weight is the observation's quality weight (0 to 1).
DT_COLUMNS = ["event_id_1", "event_id_2", "network", "station", "phase", "dt", "weight"]

#: The columns of the differential time tables made here: :data:`DT_COLUMNS`
#: and the optional ``cc``, the cross-correlation coefficient (NaN when
#: unknown, e.g. for catalog differential times). GrowClust's rxcor, which
#: ``min_cc`` selects on, is ``cc`` where finite and 1.0 where NaN
#: (:func:`growclust_rxcor`); ``weight`` is never read as a correlation.
DT_ALL_COLUMNS = [*DT_COLUMNS, "cc"]


def growclust_rxcor(dt: pd.DataFrame) -> np.ndarray:
    """
    GrowClust's rxcor of each differential time: ``cc`` where finite, 1.0
    where NaN or infinite (a catalog differential time counts as fully
    correlated, as the catalog weight 1.0 did).
    """
    cc = dt["cc"].to_numpy(dtype=np.float64)
    return np.where(np.isfinite(cc), cc, 1.0)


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


def check_differential_times(
    dt: pd.DataFrame, *, reads_cc: bool = False
) -> pd.DataFrame:
    """
    Validate a differential time table and normalize it to
    :data:`DT_ALL_COLUMNS`: ids as text (:func:`aseis.core._keys.id_strings`,
    so ObsPy and pydantic resource ids give their id), ``phase`` P or S
    (:func:`aseis.core.select.phase_kind`), ``cc`` NaN when not given.

    ``reads_cc`` is for callers that read ``cc`` (GrowClust's rxcor,
    :func:`growclust_rxcor`): a table without a ``cc`` column then raises
    one :class:`aseis.core.warnings.MissingCorrelationWarning`, since every
    rxcor becomes 1.0 and ``min_cc`` selects nothing out (``weight`` is not
    read as a correlation).
    """
    require_columns(dt, DT_COLUMNS, "differential times")
    if "cc" not in dt.columns:
        if reads_cc and len(dt):
            aw.warn(
                aw.MissingCorrelationWarning,
                f"the {len(dt)} differential time(s) have no cc column, so "
                "GrowClust's rxcor is set to 1.0 for all of them and min_cc "
                "removes none (weight is not read as a correlation); give cc, "
                "NaN where unknown",
            )
        dt = dt.assign(cc=np.nan)
    out = dt[DT_ALL_COLUMNS].copy()
    out["event_id_1"] = id_strings(out["event_id_1"])
    out["event_id_2"] = id_strings(out["event_id_2"])
    out["phase"] = select.phase_kind(out["phase"])
    if (out["phase"] == "").any():
        raise ValueError("differential time phases must be P or S")
    return out


def _located(t) -> pd.DataFrame:
    """Reference origins with a time and an epicentre, in event order."""
    origins = select.preferred_origins(t)
    ok = origins["time"].notna() & origins["latitude"].notna()
    return origins[ok & origins["longitude"].notna()]


def _pick_weights(time_weight) -> np.ndarray:
    """A pick's weight: its arrival's ``time_weight`` where finite, else 1.0."""
    w = np.asarray(time_weight, dtype=np.float64)
    return np.where(np.isfinite(w), w, 1.0)


def catalog_differential_times(
    catalog,
    max_separation_km: float = 10.0,
    min_links: int = 1,
) -> pd.DataFrame:
    """
    Differential travel times between event pairs from catalog picks.

    ``catalog`` is anything :func:`aseis.core.tables.to_tables` accepts. For
    every pair of events whose reference origins
    (:func:`aseis.core.select.preferred_origins`) are at most
    ``max_separation_km`` apart (straight-line distance between the
    hypocentres on the 6371 km sphere; a missing depth counts as 0), the
    travel-time differences (pick time minus origin time, exact to the ns
    before the conversion to float) of the P and S phases picked at the
    same station by both events are returned; the first pick of a station
    and phase in an event counts. ``weight`` is the mean of the two picks'
    weights, a pick's weight being its arrival's ``time_weight`` where that
    is set and finite and 1.0 otherwise. Only the averaging was checked
    against HypoDD's ph2dt (which reads its per-pick weights from its input
    file); this is aseis's one catalog weight rule. ``cc`` is NaN.
    Pairs with fewer than ``min_links`` observations are dropped. Rows are
    ordered by the events' order, then network, station and phase. This is
    the catalog counterpart of waveform cross-correlation differential
    times.
    """
    t = tables.to_tables(catalog)
    origins = _located(t)
    empty = pd.DataFrame({c: [] for c in DT_ALL_COLUMNS})
    if len(origins) < 2:
        return empty
    picks = select.phase_picks(t)
    picks = picks[isin(picks["event_id"], set(origins.index))]
    travel = select.relative_seconds(picks, origins)
    obs = pd.DataFrame(
        {
            "event": pd.Index(origins.index).get_indexer(picks["event_id"]),
            "network": picks["network"].to_numpy(dtype=object),
            "station": picks["station"].to_numpy(dtype=object),
            "phase": picks["phase"].to_numpy(dtype=object),
            "travel": travel,
            "weight": _pick_weights(picks["time_weight"]),
        }
    )
    obs = obs[np.isfinite(obs["travel"])]
    obs = obs.drop_duplicates(["event", "network", "station", "phase"])
    depth = np.nan_to_num(origins["depth"].to_numpy(dtype=np.float64)) / 1000.0
    xyz = geo.ecef_km(origins["latitude"], origins["longitude"], depth)
    pairs = cKDTree(xyz).query_pairs(max_separation_km, output_type="ndarray")
    if not len(pairs):
        return empty
    pairs = pd.DataFrame({"event": pairs.min(axis=1), "event_2": pairs.max(axis=1)})
    links = pairs.merge(obs, on="event").merge(
        obs.rename(columns={"event": "event_2"}),
        on=["event_2", "network", "station", "phase"],
        suffixes=("", "_2"),
    )
    counts = links.groupby(["event", "event_2"])["travel"].transform("size")
    links = links[counts >= min_links].sort_values(
        ["event", "event_2", "network", "station", "phase"]
    )
    ids = origins.index.to_numpy(dtype=object)
    return pd.DataFrame(
        {
            "event_id_1": ids[links["event"].to_numpy()],
            "event_id_2": ids[links["event_2"].to_numpy()],
            "network": links["network"].to_numpy(),
            "station": links["station"].to_numpy(),
            "phase": links["phase"].to_numpy(),
            "dt": (links["travel"] - links["travel_2"]).to_numpy(),
            "weight": 0.5 * (links["weight"] + links["weight_2"]).to_numpy(),
            "cc": np.full(len(links), np.nan),
        },
        columns=DT_ALL_COLUMNS,
    )


def event_numbers(catalog) -> dict[str, int]:
    """
    1-based event numbers (catalog order) by event id of the tables: the
    resource id, ``x#2`` for the second event with id ``x`` (as the
    differential time tables name events), and
    ``smi:local/aseis/event/<digest>`` (from its content) for an event
    without one. ``catalog`` is an ObsPy or pydantic catalog or event.
    """
    keys = _objects.event_keys(tables.events_of(catalog))
    return {key: i + 1 for i, key in enumerate(keys)}


def max_station_distance(catalog, coords: dict) -> float:
    """
    Largest epicentral distance (km, on the 6371 km sphere) between a
    reference origin of ``catalog`` and a station; ``coords`` maps station
    keys to (latitude, longitude).
    """
    origins = _located(tables.to_tables(catalog))
    if not len(origins) or not coords:
        return 0.0
    lat, lon = np.array(list(coords.values()), dtype=np.float64).reshape(-1, 2).T
    elat = origins["latitude"].to_numpy(dtype=np.float64)
    elon = origins["longitude"].to_numpy(dtype=np.float64)
    best = 0.0
    for i in range(0, len(elat), 4096):  # bounded memory: 4096 x stations
        d = geo.distance_km(
            elat[i : i + 4096, None], elon[i : i + 4096, None], lat, lon
        )
        best = max(best, float(np.nanmax(d, initial=0.0)))
    return best


__all__ = [
    "DT_ALL_COLUMNS",
    "DT_COLUMNS",
    "catalog_differential_times",
    "check_differential_times",
    "event_numbers",
    "growclust_rxcor",
    "max_station_distance",
    "station_codes",
]
