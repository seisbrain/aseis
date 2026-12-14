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
import pyarrow as pa

from aseis.core._keys import isin, keys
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
    codes, kinds = phase_kind_codes(hints)
    return kinds[codes]


def phase_kind_codes(hints) -> tuple[np.ndarray, np.ndarray]:
    """
    :func:`phase_kind` factorized: ``(codes, kinds)`` with
    ``kinds[codes]`` the phase kind of each hint, worked out once per
    distinct hint (a missing hint has code -1, the last kind, "").
    """
    if not isinstance(hints, pd.Series | pd.Index | pd.api.extensions.ExtensionArray):
        hints = np.asarray(hints, dtype=object)
    arrow = _arrow_strings(hints)
    if arrow is not None:
        return _arrow_phase_codes(arrow)
    codes, uniques = pd.factorize(hints)
    first = pd.Series(np.asarray(uniques, dtype=object), dtype=object).astype(str)
    first = first.str.strip().str[:1].str.upper().to_numpy(dtype=object)
    kinds = np.where(first == "P", "P", np.where(first == "S", "S", "")).astype(object)
    return codes, np.append(kinds, "").astype(object)


def _arrow_strings(values):
    """The one pyarrow string array behind ``values`` (pandas ``str``), else None."""
    array = getattr(values, "array", values)
    if not (
        isinstance(array.dtype, pd.StringDtype) and array.dtype.storage == "pyarrow"
    ):
        return None
    chunked = array.__arrow_array__()
    return chunked.combine_chunks() if chunked.num_chunks != 1 else chunked.chunk(0)


#: The kinds that :func:`_arrow_phase_codes` codes refer to.
_KINDS = np.array(["P", "S", ""], dtype=object)


def _arrow_phase_codes(array) -> tuple[np.ndarray, np.ndarray]:
    """
    :func:`phase_kind_codes` of a pyarrow string array from the first byte
    of each string (no Python object per row): P, p, S and s are their
    kind; only other non-empty strings (leading spaces, other letters)
    take the general rule.
    """
    n = len(array)
    _, offsets_buf, data_buf = array.buffers()
    width = np.int64 if pa.types.is_large_string(array.type) else np.int32
    offsets = np.frombuffer(offsets_buf, dtype=width)[
        array.offset : array.offset + n + 1
    ]
    data = np.frombuffer(data_buf, dtype=np.uint8) if data_buf is not None else None
    start = offsets[:-1]
    full = offsets[1:] > start  # (a null is empty or masked below)
    if array.null_count:
        full &= array.is_valid().to_numpy(zero_copy_only=False)
    if data is None or not len(data):
        first = np.zeros(n, dtype=np.uint8)
    else:  # (gathered without a mask, then cleared where empty)
        first = data[np.minimum(start, len(data) - 1)]
        first &= full.view(np.uint8) * np.uint8(0xFF)
    upper = first & np.uint8(0xDF)  # (ASCII letters to upper case)
    is_p, is_s = upper == ord("P"), upper == ord("S")
    # P 0, S 1, else 2 (the two are exclusive).
    codes = (2 - 2 * is_p.view(np.int8) - is_s.view(np.int8)).astype(np.int8)
    other = full & ~(is_p | is_s)
    if other.any():
        rows = np.flatnonzero(other)
        kinds = phase_kind(
            np.asarray(array.take(pa.array(rows)).to_pylist(), dtype=object)
        )
        codes[rows] = np.where(kinds == "P", 0, np.where(kinds == "S", 1, 2))
    return codes, _KINDS


def pick_weights(time_weight) -> np.ndarray:
    """
    A pick's weight (float64): its arrival's ``time_weight`` where finite,
    else 1.0 (aseis's one catalog weight rule).
    """
    w = np.asarray(time_weight, dtype=np.float64)
    return np.where(np.isfinite(w), w, 1.0)


#: Integer codes of pick polarities.
POLARITY_CODES = {"positive": 1, "negative": -1, "undecidable": 0, "": 0}


def polarity_codes(polarity) -> np.ndarray:
    """+1 (positive), -1 (negative) or 0 (undecidable or missing), int8."""
    values = pd.Series(np.asarray(polarity, dtype=object)).fillna("").astype(str)
    return values.map(POLARITY_CODES).fillna(0).to_numpy(dtype=np.int8)


def derived_uncertainty(uncertainty, lower, upper) -> np.ndarray:
    """
    One time uncertainty per pick from its QuantityError fields (float64
    arrays, NaN where missing): ``uncertainty`` where it is not NaN, else
    the mean of ``lower`` and ``upper`` when both are given, else the one
    that is given, else NaN. NaN therefore means missing, never invalid.

    Values are not validated here, but an invalid one is never hidden: a
    negative bound (including -inf) makes the result the smaller bound
    (negative), not a mean that may look valid (-0.1 and 0.3 give -0.1,
    not 0.1; +inf and -inf give -inf, not NaN), and a +inf bound gives
    +inf. A program that rejects negative or infinite uncertainties thus
    sees every pick that has one.
    """
    unc = np.asarray(uncertainty, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    has_lo, has_hi = ~np.isnan(lo), ~np.isnan(hi)
    with np.errstate(invalid="ignore"):  # (inf and -inf: NaN, replaced below)
        # Halves first: the sum of two large finite values would overflow.
        mean = 0.5 * lo + 0.5 * hi
    mean = np.where((lo < 0) | (hi < 0), np.minimum(lo, hi), mean)
    side = np.where(has_lo & has_hi, mean, np.where(has_lo, lo, hi))
    return np.where(np.isnan(unc), side, unc)


def phase_picks(tables, phases=("P", "S"), *, arrivals: bool = True) -> pd.DataFrame:
    """
    The picks of the given phases, with a ``phase`` column (P or S, by
    :func:`phase_kind`). A pick without a phase hint takes the phase of an
    arrival of its event's reference origin (:func:`preferred_origins`)
    that uses it, written into its ``phase_hint``; with ``arrivals`` that
    arrival's ``time_weight`` and ``arrival_id`` are joined too (NaN and
    "" without one). Picks without a station code are dropped.

    The time errors are those of the picks table, as given
    (``uncertainty``, ``lower_uncertainty``, ``upper_uncertainty``, NaN
    where missing), for a program that keeps its own rule; the column
    ``derived_uncertainty`` holds one value per pick by the shared rule
    (:func:`derived_uncertainty`: the uncertainty, else the mean of both
    bounds, else the one bound given, else NaN for missing; a negative or
    infinite value given stays visible as negative or infinite).
    """
    picks = tables.picks
    hint = picks["phase_hint"].to_numpy(dtype=object)
    weight = np.full(len(picks), np.nan)
    arrival_id = np.full(len(picks), "", dtype=object)
    if len(tables.arrivals):
        ref = preferred_origins(tables)
        # (event, origin) keys: origin ids may repeat across events.
        arr = tables.arrivals[
            isin(
                keys(tables.arrivals, "event_id", "origin_id"),
                keys(ref, "event_id", "resource_id"),
            )
        ]
        # Arrivals name picks of their own event only.
        arr = arr.drop_duplicates(["event_id", "pick_id"], keep="last")
        pos = pd.Index(keys(arr, "event_id", "pick_id")).get_indexer(
            keys(picks, "event_id", "resource_id")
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
    out["derived_uncertainty"] = derived_uncertainty(
        out["uncertainty"].to_numpy(dtype=np.float64),
        out["lower_uncertainty"].to_numpy(dtype=np.float64),
        out["upper_uncertainty"].to_numpy(dtype=np.float64),
    )
    out["phase_hint"] = pd.array(hint[keep].astype(str), dtype="str")
    out["phase"] = pd.array(kind[keep].astype(str), dtype="str")
    if arrivals:
        out["time_weight"] = weight[keep]
        out["arrival_id"] = pd.array(arrival_id[keep], dtype="str")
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
    ``"left"`` keeps them with NaN. ``stations`` may be a channel table
    (:func:`aseis.core.stations.channel_table`), used as is: build it once
    for several joins.
    """
    if how not in ("inner", "left"):
        raise ValueError(f"how must be 'inner' or 'left', not {how!r}")
    chan = channel_table(stations)
    coords = ["latitude", "longitude", "elevation", "depth"]
    nslc = ("network", "station", "location", "channel")
    pos = pd.Index(keys(chan, *nslc)).get_indexer(keys(rows, *nslc))
    first = first_channels(chan)
    pos_sta = pd.Index(keys(first, "network", "station")).get_indexer(
        keys(rows, "network", "station")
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
    "derived_uncertainty",
    "join_stations",
    "missing_stations",
    "phase_kind",
    "phase_kind_codes",
    "phase_picks",
    "pick_weights",
    "polarity_codes",
    "preferred_origins",
    "relative_seconds",
]
