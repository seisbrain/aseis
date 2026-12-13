"""
Vectorized selections on event tables (:mod:`aseis.core.tables`): the
reference origin of each event, P/S phases, polarity codes, pick times
relative to a per-event reference, and picks joined to station coordinates.

A typical pick input for a program::

    from aseis.core import select, tables

    t = tables.to_tables(catalog)
    origins = select.preferred_origins(t)                     # one per event
    picks = select.phase_picks(t)                             # P and S only
    picks = select.join_stations(picks, stations)             # + coordinates
    picks["t"] = select.relative_seconds(picks, origins)      # s after origin
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aseis.core.stations import StationsLike, channel_table, first_channels
from aseis.core.times import seconds_since


def preferred_origins(tables) -> pd.DataFrame:
    """
    One origin per event that has any: the preferred one, else the last
    one listed (as ``Event.preferred_origin`` falls back in obsplus), in
    the order of the events table. The index is the event id.
    """
    origins = tables.origins
    if not len(origins):
        return origins.set_index("event_id", drop=False)
    rank = np.where(origins["preferred"].to_numpy(), 1, 0)
    order = pd.DataFrame({"rank": rank, "pos": np.arange(len(origins))})
    keys = order.assign(event_id=origins["event_id"].to_numpy())
    best = keys.sort_values(["event_id", "rank", "pos"]).drop_duplicates(
        "event_id", keep="last"
    )
    out = origins.iloc[best["pos"].to_numpy()]
    events = pd.Index(tables.events["event_id"])
    out = out.iloc[np.argsort(events.get_indexer(out["event_id"]), kind="stable")]
    return out.set_index("event_id", drop=False)


def phase_kind(hints) -> np.ndarray:
    """
    ``"P"``, ``"S"`` or ``""`` for each phase hint, by its first letter
    (``Pg``, ``pP``... count as P; anything else, or empty, as "").
    """
    first = pd.Series(np.asarray(hints, dtype=object)).fillna("").astype(str)
    first = first.str.strip().str[:1].str.upper().to_numpy(dtype=object)
    return np.where(first == "P", "P", np.where(first == "S", "S", "")).astype(object)


#: Integer codes of pick polarities.
POLARITY_CODES = {"positive": 1, "negative": -1, "undecidable": 0, "": 0}


def polarity_codes(polarity) -> np.ndarray:
    """+1 (positive), -1 (negative) or 0 (undecidable or missing), int8."""
    values = pd.Series(np.asarray(polarity, dtype=object)).fillna("").astype(str)
    return values.map(POLARITY_CODES).fillna(0).to_numpy(dtype=np.int8)


def phase_picks(tables, phases=("P", "S"), *, arrivals: bool = True) -> pd.DataFrame:
    """
    The picks of the given phases, with a ``phase`` column (P or S). A pick
    without a phase hint takes the phase of an arrival of its event's
    reference origin that uses it; with ``arrivals`` the arrival's
    ``time_weight`` and ``arrival_id`` are joined too (NaN and "" without).
    Picks without a station code are dropped. Where ``uncertainty`` is
    missing, it is the mean of ``lower_uncertainty`` and
    ``upper_uncertainty`` (a missing one counting as 0) when either is
    given.
    """
    picks = tables.picks
    hint = picks["phase_hint"].to_numpy(dtype=object)
    weight = np.full(len(picks), np.nan)
    arrival_id = np.full(len(picks), "", dtype=object)
    if len(tables.arrivals):
        ref = preferred_origins(tables)
        # (event, origin) pairs: origin ids may repeat across events.
        ref_keys = pd.MultiIndex.from_arrays(
            [
                ref["event_id"].to_numpy(dtype=object),
                ref["resource_id"].to_numpy(dtype=object),
            ]
        )
        arrivals_of = pd.MultiIndex.from_arrays(
            [
                tables.arrivals["event_id"].to_numpy(dtype=object),
                tables.arrivals["origin_id"].to_numpy(dtype=object),
            ]
        )
        arr = tables.arrivals[arrivals_of.isin(ref_keys)]
        # Arrivals name picks of their own event only.
        arr = arr.drop_duplicates(["event_id", "pick_id"], keep="last")
        keys = pd.MultiIndex.from_arrays(
            [
                arr["event_id"].to_numpy(dtype=object),
                arr["pick_id"].to_numpy(dtype=object),
            ]
        )
        pos = keys.get_indexer(
            pd.MultiIndex.from_arrays(
                [
                    picks["event_id"].to_numpy(dtype=object),
                    picks["resource_id"].to_numpy(dtype=object),
                ]
            )
        )
        hit = pos >= 0
        missing = hit & (hint == "")
        hint = hint.copy()
        hint[missing] = arr["phase"].to_numpy(dtype=object)[pos[missing]]
        if arrivals:
            weight[hit] = arr["time_weight"].to_numpy()[pos[hit]]
            arrival_id[hit] = arr["resource_id"].to_numpy(dtype=object)[pos[hit]]
    kind = phase_kind(hint)
    keep = np.isin(kind, list(phases)) & (picks["station"].to_numpy(dtype=object) != "")
    out = picks[keep].copy()
    unc = out["uncertainty"].to_numpy(dtype=np.float64)
    lo = out["lower_uncertainty"].to_numpy(dtype=np.float64)
    hi = out["upper_uncertainty"].to_numpy(dtype=np.float64)
    fill = np.isnan(unc) & ~(np.isnan(lo) & np.isnan(hi))
    if fill.any():
        mean = 0.5 * (np.nan_to_num(lo) + np.nan_to_num(hi))
        out["uncertainty"] = np.where(fill, mean, unc)
    out["phase"] = pd.array(kind[keep].astype(str), dtype="str")
    if arrivals:
        out["time_weight"] = weight[keep]
        out["arrival_id"] = pd.array(arrival_id[keep].astype(str), dtype="str")
    return out.reset_index(drop=True)


def relative_seconds(rows: pd.DataFrame, reference, column: str = "time") -> np.ndarray:
    """
    Seconds of ``rows[column]`` after the reference time of each row's
    event (exact to the nanosecond before the conversion to float).
    ``reference`` maps event ids to times: a DataFrame indexed by event id
    with a ``time`` column (e.g. :func:`preferred_origins`), or a Series.
    Rows of events without a reference give NaN.
    """
    ref = reference["time"] if isinstance(reference, pd.DataFrame) else reference
    pos = pd.Index(ref.index).get_indexer(rows["event_id"])
    times = np.append(
        np.asarray(ref.to_numpy(), dtype="datetime64[ns]"), np.datetime64("NaT", "ns")
    )
    ref_times = times[pos]  # -1 (no reference) picks the NaT appended last
    return seconds_since(rows[column].to_numpy(), ref_times)


def join_stations(
    rows: pd.DataFrame, stations: StationsLike, *, how: str = "inner"
) -> pd.DataFrame:
    """
    ``rows`` (with network, station, location and channel columns) joined
    to station coordinates (latitude, longitude, elevation in m, depth in
    m): by channel, else by station (its first channel), so a station-level
    inventory serves picks of any channel. ``how="inner"`` drops rows
    without coordinates (see :func:`missing_stations` to warn about them),
    ``"left"`` keeps them with NaN.
    """
    if how not in ("inner", "left"):
        raise ValueError(f"how must be 'inner' or 'left', not {how!r}")
    chan = channel_table(stations)
    coords = ["latitude", "longitude", "elevation", "depth"]
    nslc = ["network", "station", "location", "channel"]
    by_chan = pd.MultiIndex.from_frame(chan[nslc].astype(object))
    pos = by_chan.get_indexer(pd.MultiIndex.from_frame(rows[nslc].astype(object)))
    first = first_channels(chan)
    by_sta = pd.MultiIndex.from_frame(first[["network", "station"]].astype(object))
    pos_sta = by_sta.get_indexer(
        pd.MultiIndex.from_frame(rows[["network", "station"]].astype(object))
    )
    out = rows.copy()
    for col in coords:
        # Index -1 (not found) picks the NaN appended last.
        by_chan = np.append(chan[col].to_numpy(dtype=np.float64), np.nan)[pos]
        by_sta = np.append(first[col].to_numpy(dtype=np.float64), np.nan)[pos_sta]
        out[col] = np.where(pos >= 0, by_chan, by_sta)
    if how == "inner":
        out = out[(pos >= 0) | (pos_sta >= 0)].reset_index(drop=True)
    return out


def missing_stations(rows: pd.DataFrame, stations: StationsLike) -> list[str]:
    """``NET.STA`` codes of ``rows`` without coordinates in ``stations``."""
    joined = join_stations(rows, stations, how="left")
    lost = joined[joined["latitude"].isna()]
    return list(dict.fromkeys(lost["network"] + "." + lost["station"]))


__all__ = [
    "POLARITY_CODES",
    "join_stations",
    "missing_stations",
    "phase_kind",
    "phase_picks",
    "polarity_codes",
    "preferred_origins",
    "relative_seconds",
]
