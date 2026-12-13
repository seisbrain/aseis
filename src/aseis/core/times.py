"""
Time columns: conversion to ``datetime64[ns]`` and to the float seconds
that the Rust bindings take.

Precision. The event tables store times as ``datetime64[ns]`` (UTC). ObsPy
``UTCDateTime`` values convert exactly (they hold integer nanoseconds);
Python ``datetime`` values, which the obsplus pydantic models hold, have
microseconds. Rust takes times as float64 seconds, either since 1970
(:func:`epoch_seconds`: about 0.24 microsecond resolution for present-day
dates) or relative to a reference such as the origin time
(:func:`seconds_since`: the difference is formed exactly in integer
nanoseconds, then converted, so it is exact to 1 ns for differences up to
about 104 days).

Units are never assumed: pandas 3 gives ``datetime64[us]`` for ``datetime``
objects and for strings without sub-microsecond digits, and numpy arrays
may have any unit; every input is converted to nanoseconds explicitly.
"""

from __future__ import annotations

import datetime as _dt

import numpy as np
import pandas as pd
from obspy import UTCDateTime

_NAT = np.iinfo(np.int64).min
_MAX_NS = np.iinfo(np.int64).max
_EPOCH = _dt.datetime(1970, 1, 1)

#: Range of ``datetime64[ns]`` in seconds since 1970 (about 1677-09-21 to
#: 2262-04-11). Numbers of seconds at or beyond it are out of range.
MAX_SECONDS = 9_223_372_036.0

_RANGE = "times must lie between 1677-09-21 and 2262-04-11 (datetime64[ns])"

# Nanoseconds per unit of the linear datetime64 units, and the divisors of
# the units finer than a nanosecond.
_NS_PER = {
    "W": 604_800 * 10**9,
    "D": 86_400 * 10**9,
    "h": 3_600 * 10**9,
    "m": 60 * 10**9,
    "s": 10**9,
    "ms": 10**6,
    "us": 10**3,
    "ns": 1,
}
_SUB_NS = {"ps": 10**3, "fs": 10**6, "as": 10**9}


def _missing(value) -> bool:
    """Whether a scalar is a missing value (None, NaN, NaT, pd.NA)."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, float | np.floating):
        return value != value
    if isinstance(value, np.datetime64):
        return bool(np.isnat(value))
    return False


def _scalar_ns(value) -> int | None:
    """
    Nanoseconds since 1970 of one value, a Python int that may lie outside
    int64 (checked by the caller); None if missing.
    """
    if _missing(value):
        return None
    if isinstance(value, UTCDateTime):
        return value.ns
    if isinstance(value, pd.Timestamp):
        if value.tzinfo is not None:
            value = value.tz_convert("UTC").tz_localize(None)
        return int(value._value) * _NS_PER[value.unit]
    if isinstance(value, _dt.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(_dt.UTC).replace(tzinfo=None)
        delta = value - _EPOCH
        return (
            delta.days * 86_400 + delta.seconds
        ) * 1_000_000_000 + delta.microseconds * 1000
    if isinstance(value, np.datetime64):
        ns, bad = _datetime_ns(np.asarray(value).reshape(1))
        return _MAX_NS + 1 if bad[0] else int(ns[0])
    if isinstance(value, float | int | np.floating | np.integer) and not isinstance(
        value, bool
    ):
        value = float(value)
        if abs(value) >= MAX_SECONDS:
            return _MAX_NS + 1
        return round(value * 1e9)
    if isinstance(value, str):
        value = str(value)  # np.str_ is a str that older pandas refuse
        if not value.strip():
            return None
        try:  # keeps nanoseconds, which UTCDateTime rounds to its precision
            return _scalar_ns(pd.Timestamp(value))
        except ValueError:
            pass
        try:
            return _scalar_ns(UTCDateTime(value))
        except (TypeError, ValueError) as e:
            raise ValueError(f"cannot read {value!r} as a time") from e
    raise TypeError(f"cannot read {value!r} ({type(value).__name__}) as a time")


def _datetime_ns(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Nanoseconds (int64, ``_NAT`` for NaT and out of range) and the
    out-of-range mask of a ``datetime64`` array of any unit. The range is
    checked in the array's own unit before scaling, as numpy casts wrap
    silently in some versions.
    """
    unit, count = np.datetime_data(arr.dtype)
    ints = arr.view(np.int64).ravel()
    missing = ints == _NAT
    if unit in ("Y", "M"):  # calendar units: whole days first
        bad = ~missing & (np.abs(np.where(missing, 0, ints)) > 10**6 // count)
        days = np.where(missing | bad, np.int64(_NAT), ints).view(arr.dtype)
        days = days.astype("datetime64[D]").view(np.int64)
        ns, bad_days = _scaled(days, _NS_PER["D"], days == _NAT)
        bad |= bad_days
    elif unit in _SUB_NS:
        # Finer than 1 ns: floored to whole nanoseconds.
        div = _SUB_NS[unit]
        if count % div == 0:
            ns, bad = _scaled(ints, count // div, missing)
        else:
            ns, bad = _scaled(ints, count, missing)
            ns = np.where(ns == _NAT, _NAT, ns // div)
    elif unit == "generic":  # holds only NaT
        ns, bad = np.full(ints.shape, _NAT), np.zeros(ints.shape, dtype=bool)
    else:
        ns, bad = _scaled(ints, _NS_PER[unit] * count, missing)
    ns = np.where(bad, _NAT, ns)
    return ns.reshape(arr.shape), bad.reshape(arr.shape)


def _scaled(ints, factor: int, missing) -> tuple[np.ndarray, np.ndarray]:
    """``ints * factor`` with the products outside int64 marked (and NaT)."""
    limit = _MAX_NS // factor
    values = np.where(missing, 0, ints)
    bad = (values > limit) | (values < -limit)
    ns = np.where(missing | bad, _NAT, np.where(bad, 0, values) * factor)
    return ns.astype(np.int64), bad


def to_datetime64(values, *, out_of_range: str = "raise") -> np.ndarray:
    """
    Times as a ``datetime64[ns]`` array (UTC, NaT for missing values).

    ``values`` is any sequence, Series, Index or array of: ``datetime64``
    of any unit, timezone-aware or naive datetimes (naive means UTC),
    ``UTCDateTime``, ``pd.Timestamp``, numbers (seconds since 1970),
    strings (ISO 8601), or None/NaN/NaT/``pd.NA``. A scalar gives a 0-d
    array. Times outside the range of ``datetime64[ns]`` raise
    ``ValueError``, or become NaT with ``out_of_range="nat"``.
    """
    if out_of_range not in ("raise", "nat"):
        raise ValueError(f"out_of_range must be 'raise' or 'nat', not {out_of_range!r}")
    ns, bad = checked_ns(values)
    if out_of_range == "raise" and bad.any():
        raise ValueError(_RANGE)
    return ns.view("datetime64[ns]")


def checked_ns(values) -> tuple[np.ndarray, np.ndarray]:
    """
    Nanoseconds since 1970 of times (int64, ``-2**63`` for missing and for
    out-of-range values) and the mask of the out-of-range ones; accepts
    what :func:`to_datetime64` accepts.
    """
    if isinstance(values, pd.Series | pd.Index):
        values = _pandas_times(values)
    arr = np.asarray(values) if not isinstance(values, list | tuple) else None
    if arr is not None:
        if arr.dtype.kind == "M":
            return _datetime_ns(arr)
        if arr.dtype.kind in "fiu":
            finite = (
                np.isfinite(arr) if arr.dtype.kind == "f" else np.ones(arr.shape, bool)
            )
            seconds = np.where(finite, arr, 0).astype(np.float64)
            bad = finite & (np.abs(seconds) >= MAX_SECONDS)
            ok = finite & ~bad
            ns = np.full(arr.shape, _NAT, dtype=np.int64)
            ns[ok] = np.round(seconds[ok] * 1e9).astype(np.int64)
            return ns, bad
        if arr.ndim == 0:
            ns, bad = _from_ints([_scalar_ns(arr[()])])
            return ns.reshape(()), bad.reshape(())
        shape = arr.shape
        values = arr.ravel().tolist()
    else:
        shape = (len(values),)
    if values and all(isinstance(v, str) or _missing(v) for v in values):
        # Vectorized ISO 8601 parsing; the unit pandas picks is converted
        # (and range checked) explicitly.
        try:
            parsed = pd.to_datetime(
                pd.Series(values, dtype=object), utc=True, format="ISO8601"
            )
        except (ValueError, OverflowError):
            pass  # each value on its own, for the error or the range
        else:
            ns, bad = _datetime_ns(parsed.dt.tz_localize(None).to_numpy())
            return ns.reshape(shape), bad.reshape(shape)
    ns, bad = _from_ints([_scalar_ns(v) for v in values])
    return ns.reshape(shape), bad.reshape(shape)


def _from_ints(values: list) -> tuple[np.ndarray, np.ndarray]:
    """Python ints (None for missing) as int64 ns and the out-of-range mask."""
    bad = np.array(
        [v is not None and not (_NAT < v <= _MAX_NS) for v in values], dtype=bool
    )
    ns = np.fromiter(
        (_NAT if v is None or b else v for v, b in zip(values, bad, strict=True)),
        dtype=np.int64,
        count=len(values),
    )
    return ns, bad


def _pandas_times(values: pd.Series | pd.Index):
    """A Series or Index as a numpy array (``datetime64`` where possible)."""
    dtype = values.dtype
    if isinstance(dtype, pd.ArrowDtype) and dtype.kind == "M":
        import pyarrow as pa
        import pyarrow.compute as pc

        # Arrow timestamps hold UTC integers whatever their zone; nulls are
        # filled in Arrow so the integers never pass through float64.
        arr = values.array._pa_array.combine_chunks()
        unit = arr.type.unit
        ints = pc.fill_null(arr.cast(pa.int64()), _NAT).to_numpy()
        return ints.view(f"datetime64[{unit}]")
    if isinstance(dtype, pd.DatetimeTZDtype):
        if isinstance(values, pd.Series):
            values = values.dt.tz_convert("UTC").dt.tz_localize(None)
        else:
            values = values.tz_convert("UTC").tz_localize(None)
        dtype = values.dtype
    if dtype.kind == "M":
        return values.to_numpy()
    return (
        values.to_numpy(dtype=object) if dtype.kind not in "fiu" else values.to_numpy()
    )


def epoch_ns(times) -> np.ndarray:
    """Integer nanoseconds since 1970 (int64; NaT is ``-2**63``)."""
    return to_datetime64(times).view(np.int64)


def epoch_seconds(times):
    """
    Float seconds since 1970 (float64 array; NaN for NaT); a scalar time
    gives a numpy float.
    """
    ns = epoch_ns(times)
    out = np.where(ns == _NAT, np.nan, ns / 1e9)
    return out[()] if out.ndim == 0 else out


def seconds_since(times, reference) -> np.ndarray:
    """
    ``times - reference`` in float seconds, formed exactly in integer
    nanoseconds before the conversion (NaN where either is missing).
    ``reference`` is one time or one per element of ``times``; two scalars
    give a numpy float.
    """
    t = epoch_ns(times)
    shape = t.shape
    t = t.reshape(-1)
    r = np.broadcast_to(epoch_ns(reference), shape).reshape(-1)
    missing = (t == _NAT) | (r == _NAT)
    t, r = np.where(missing, 0, t), np.where(missing, 0, r)
    with np.errstate(over="ignore"):
        diff = t - r
    # Differences beyond int64 (about 292 years) wrap: take those in float.
    wrapped = (t >= 0) != (r >= 0)
    wrapped &= (diff >= 0) != (t >= 0)
    out = diff.astype(np.float64) / 1e9
    out[wrapped] = t[wrapped] / 1e9 - r[wrapped] / 1e9
    out[missing] = np.nan
    return out[0] if shape == () else out.reshape(shape)


def from_seconds(seconds, reference=None) -> np.ndarray:
    """
    ``datetime64[ns]`` times of float seconds since ``reference`` (one time
    or one per element), or since 1970 when ``reference`` is None; NaN
    gives NaT. Rounds to the nearest nanosecond.
    """
    s = np.asarray(seconds, dtype=np.float64)
    out = to_datetime64(s)
    if reference is None:
        return out
    r = np.broadcast_to(epoch_ns(reference), s.shape)
    ns = out.view(np.int64)
    missing = (ns == _NAT) | (r == _NAT)
    a, b = np.where(missing, 0, ns), np.where(missing, 0, r)
    with np.errstate(over="ignore"):
        total = a + b
    wrapped = ((a >= 0) == (b >= 0)) & ((total >= 0) != (a >= 0))
    if np.any(wrapped & ~missing) or np.any(total[~missing] == _NAT):
        raise ValueError(_RANGE)
    total = np.where(missing, _NAT, total)
    return total.astype(np.int64).view("datetime64[ns]")


def to_utcdatetimes(times) -> list:
    """ObsPy ``UTCDateTime`` objects of times (exact to the ns); None for NaT."""
    ns = epoch_ns(times).ravel().tolist()
    return [None if n == _NAT else UTCDateTime(ns=n) for n in ns]


def to_pydatetimes(times) -> list:
    """
    Naive UTC ``datetime`` objects (as the obsplus pydantic models hold
    them) of times, rounded to the nearest microsecond; None for NaT.
    """
    ns = epoch_ns(times).ravel()
    missing = ns == _NAT
    ns = np.where(missing, 0, ns)
    us = ns // 1000 + (ns % 1000 >= 500)  # rounds half up without overflow
    out = (us.astype("datetime64[us]")).astype(object).tolist()
    if missing.any():
        for i in np.flatnonzero(missing):
            out[i] = None
    return out


__all__ = [
    "epoch_ns",
    "epoch_seconds",
    "from_seconds",
    "seconds_since",
    "to_datetime64",
    "to_pydatetimes",
    "to_utcdatetimes",
]
