"""
Columnar event tables: the internal representation of catalogs.

Every catalog API converts its input once with :func:`to_tables`, reads
columns from the tables (numpy views go to Rust), writes its results as
new rows (:func:`new_rows`) and returns them with :func:`output_results`,
which offers the same three output types in every program::

    from aseis.core import tables as T

    def locate(catalog, stations, *, output=None, inplace=False, **params):
        output = T.check_output(output, source=catalog, inplace=inplace)  # fail fast
        tables = T.to_tables(catalog)
        ...  # read tables.picks, tables.origins; run Rust
        origins = T.new_rows("origins", "hypoinverse", event_id=..., time=..., ...)
        arrivals = T.new_rows("arrivals", "hypoinverse", origin_id=..., ...)
        return T.output_results(
            catalog, tables, {"origins": origins, "arrivals": arrivals},
            output=output, inplace=inplace,
        )

Outputs (``output=``): ``"pydantic"`` (the default for every input: an
obsplus ``schema.Catalog``, or a ``schema.Event`` for one Event),
``"obspy"`` (an ObsPy ``Catalog`` or ``Event``) or ``"tables"``
(:class:`EventTables`). Released obsplus (0.3.5) gives its pydantic
``Catalog`` no sequence behaviour, so use ``catalog.events`` for its
length, indexing and iteration (``len(cat.events)``, ``cat.events[0]``).

For an object output the new objects are attached to the input's own
events, so nothing of the input is lost: an input of the other object kind
is first converted with obsplus (``schema.Catalog.model_validate`` from
ObsPy, ``to_obspy`` from pydantic); the events that gain objects are
shallow copies; unchanged events and existing child objects are shared
with the input, not copied; ``inplace=True`` modifies the input itself.
Only a tables input (or :func:`from_tables`) builds objects from tables.

The tables hold every field of the obsplus pydantic schema except those in
:data:`aseis.core.schema.UNREPRESENTED` (the catalog's own attributes,
comment ids and creation info, and the derived ``seed_string``); those are
lost only when objects are built from tables. ObsPy fields that obsplus
cannot hold (e.g. nodal-plane and principal-axis errors) are lost in the
tables and in pydantic objects. Text that is empty
or None becomes ``""`` in the tables and None in objects. Times are exact
to the nanosecond in tables, from ObsPy and in ObsPy outputs built from
tables, and rounded to the microsecond in pydantic objects (Python
``datetime``).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, fields

import numpy as np
import pandas as pd
from obsplus.events import schema as sc
from obspy.core import event as _ev

import aseis
from aseis.core import _objects
from aseis.core import warnings as aw
from aseis.core.schema import ENUMS, SCHEMAS, TABLES, empty_table
from aseis.core.times import checked_ns, to_datetime64

#: Output types of the catalog APIs, the first being the default.
OUTPUTS = ("pydantic", "obspy", "tables")

#: The default output type.
DEFAULT_OUTPUT = OUTPUTS[0]

#: Preferred-object columns of the events table, by table name.
PREFERRED = {
    "origins": "preferred_origin_id",
    "focal_mechanisms": "preferred_focal_mechanism_id",
    "magnitudes": "preferred_magnitude_id",
}


@dataclass(eq=False)
class EventTables:
    """
    Event data as one DataFrame per object type (see :mod:`aseis.core.schema`
    for the columns). Construct it with :func:`to_tables`; the constructor
    normalizes and validates the frames it is given (missing tables are
    empty, missing columns take their missing value, dtypes are set,
    enumerations checked, links verified).
    """

    events: pd.DataFrame = None
    origins: pd.DataFrame = None
    picks: pd.DataFrame = None
    arrivals: pd.DataFrame = None
    amplitudes: pd.DataFrame = None
    focal_mechanisms: pd.DataFrame = None
    magnitudes: pd.DataFrame = None

    def __post_init__(self):
        frames = {f.name: getattr(self, f.name) for f in fields(self)}
        for name, df in _normalize(frames).items():
            setattr(self, name, df)

    @classmethod
    def _trusted(cls, frames: Mapping[str, pd.DataFrame]) -> EventTables:
        """Tables from frames that already follow the schemas (no checks)."""
        out = cls.__new__(cls)
        for name in TABLES:
            df = frames.get(name)
            setattr(out, name, empty_table(name) if df is None else df)
        return out

    def as_dict(self) -> dict[str, pd.DataFrame]:
        """The tables by name."""
        return {name: getattr(self, name) for name in TABLES}

    def copy(self) -> EventTables:
        """A new container holding the same DataFrames (not copied)."""
        return EventTables._trusted(self.as_dict())

    def __repr__(self) -> str:
        counts = ", ".join(f"{k}={len(v)}" for k, v in self.as_dict().items())
        return f"EventTables({counts})"


# ------------------------------------------------------------ normalization


def _column(kind: str, values, n: int, bad: dict | None = None, name: str = ""):
    """
    A column of ``kind`` from ``values`` (None: all missing). Out-of-range
    times raise, or with a ``bad`` dict become NaT, their mask stored under
    ``name``.
    """
    if kind == "str":
        if values is None:
            return pd.array([""] * n, dtype="str")
        # A binding's text output (pyarrow) is wrapped without a copy.
        s = pd.Series(_arrow_str(values), copy=False)
        if s.dtype != "str" or s.hasnans:
            s = s.astype(object).where(s.notna(), "").astype("str")
        return s.array
    if kind == "float":
        if values is None:
            return np.full(n, np.nan)
        return pd.to_numeric(pd.Series(values, copy=False), errors="raise").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
    if kind == "time":
        if values is None:
            return np.full(n, np.datetime64("NaT", "ns"))
        if bad is None:
            return to_datetime64(values)
        ns, out_of_range = checked_ns(values)
        if out_of_range.any():
            bad[name] = out_of_range
        return ns.view("datetime64[ns]")
    if kind == "bool":
        if values is None:
            return np.zeros(n, dtype=bool)
        return pd.Series(values, copy=False).fillna(False).to_numpy(dtype=bool)
    if kind == "optional_bool":
        if values is None:
            return pd.array([pd.NA] * n, dtype="boolean")
        return pd.array(pd.Series(values, copy=False).astype(object), dtype="boolean")
    convert = _comment_tuple if kind == "comments" else _object_tuple
    if values is None:
        return np.fromiter((() for _ in range(n)), dtype=object, count=n)
    return np.fromiter((convert(v) for v in values), dtype=object, count=n)


def _arrow_str(values):
    """A pyarrow string array as a pandas ``str`` array (no copy), else as is."""
    if hasattr(values, "__arrow_c_array__") and not isinstance(
        values, pd.Series | pd.Index | pd.api.extensions.ExtensionArray | np.ndarray
    ):
        import pyarrow as pa

        if pa.types.is_string(values.type) or pa.types.is_large_string(values.type):
            return pd.array(values, dtype="str")
    return values


def _object_tuple(value) -> tuple:
    if value is None or (isinstance(value, float) and value != value):
        return ()
    return tuple(value) if isinstance(value, list | tuple) else (value,)


def _comment_tuple(value) -> tuple:
    if isinstance(value, str):
        return (value,) if value else ()
    if value is None or (isinstance(value, float) and value != value):
        return ()
    return tuple(str(v) for v in value)


def conform(df: pd.DataFrame | None, name: str, *, _bad: dict | None = None):
    """
    ``df`` with exactly the columns of table ``name``, in schema order and
    with schema dtypes; missing columns are filled with missing values and
    extra columns dropped. Enumerated text columns must hold allowed values;
    times outside the ``datetime64[ns]`` range raise ``ValueError``.
    """
    schema = SCHEMAS[name]
    if df is None:
        return empty_table(name)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} must be a DataFrame, not {type(df).__name__}")
    n = len(df)
    cols = {}
    for col, kind in schema.items():
        values = df[col] if col in df.columns else None
        if values is not None and isinstance(values, pd.Series):
            values = values.reset_index(drop=True)
        try:
            cols[col] = _column(kind, values, n, _bad, col)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{name}.{col}: {e}") from e
        allowed = ENUMS.get(col)
        if allowed is not None and values is not None and n:
            bad = sorted(
                set(pd.unique(np.asarray(cols[col], dtype=object)))
                - set(allowed)
                - {""}
            )
            if bad:
                raise ValueError(
                    f"{name}.{col} has values {bad} not in {list(allowed)}"
                )
    return pd.DataFrame(cols)


def _fill_ids(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if "resource_id" not in df.columns:
        return df
    missing = df["resource_id"].to_numpy(dtype=object) == ""
    if missing.any():
        df = df.copy()
        ids = df["resource_id"].to_numpy(dtype=object)
        ids[missing] = _objects.new_ids(name.rstrip("s"), int(missing.sum()))
        df["resource_id"] = pd.array(ids, dtype="str")
    return df


def _derive_from_summary(frames: dict) -> dict:
    """
    Origins and magnitudes from an obsplus ``events_to_df`` style events
    table (``time``, ``latitude``, ``longitude``, ``depth``, ``magnitude``
    columns) when no origins (magnitudes) table is given.
    """
    ev = frames.get("events")
    if ev is None or "event_id" not in ev.columns:
        return frames
    frames = dict(frames)
    ids = ev["event_id"].astype(str).reset_index(drop=True)
    if frames.get("origins") is None and {"time", "latitude", "longitude"} <= set(
        ev.columns
    ):
        origin_ids = "smi:local/aseis/origin/" + ids
        rename = {"vertical_uncertainty": "depth_uncertainty"}
        cols = [c for c in ev.columns if c in SCHEMAS["origins"] or c in rename]
        origins = ev[cols].rename(columns=rename).reset_index(drop=True)
        origins = origins.drop(columns=["resource_id", "preferred"], errors="ignore")
        origins["event_id"] = ids
        origins["resource_id"] = origin_ids
        frames["origins"] = origins
        ev = ev.copy()
        ev["preferred_origin_id"] = origin_ids.to_numpy()
    if (
        frames.get("magnitudes") is None
        and "magnitude" in ev.columns
        and ev["magnitude"].notna().any()
    ):
        has = ev["magnitude"].notna().to_numpy()
        mags = pd.DataFrame(
            {
                "event_id": ids[has].to_numpy(),
                "resource_id": ("smi:local/aseis/magnitude/" + ids[has]).to_numpy(),
                "mag": ev["magnitude"].to_numpy()[has],
                "magnitude_type": (
                    ev["magnitude_type"].to_numpy()[has]
                    if "magnitude_type" in ev
                    else ""
                ),
            }
        )
        frames["magnitudes"] = mags
        ev = ev.copy()
        pref = np.full(len(ev), "", dtype=object)
        pref[has] = mags["resource_id"].to_numpy()
        ev["preferred_magnitude_id"] = pref
    frames["events"] = ev
    return frames


def _normalize(frames: Mapping[str, pd.DataFrame | None]) -> dict[str, pd.DataFrame]:
    frames = _derive_from_summary(dict(frames))
    out, bad = {}, {}
    for name in TABLES:
        bad[name] = {}
        out[name] = _fill_ids(conform(frames.get(name), name, _bad=bad[name]), name)
    arrivals = out["arrivals"]
    # Arrivals take the event of their origin when they do not name one.
    if len(arrivals) and (arrivals["event_id"] == "").any():
        out["arrivals"] = _fill_arrival_events(arrivals, [out["origins"]])
    out = _skip_out_of_range(out, bad)
    _check_links(out)
    out["events"] = _add_missing_events(out)
    for name, column in PREFERRED.items():
        out[name] = _set_preferred(out[name], out["events"], column)
    return out


def _keys(df: pd.DataFrame, *columns: str) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays([df[c].to_numpy(dtype=object) for c in columns])


def _pairs(df: pd.DataFrame, a: str, b: str) -> np.ndarray:
    """
    The (a, b) values of each row as one string key, joined by NUL (which
    XML, and so QuakeML ids, cannot contain): strings, unlike tuples, are not
    tracked by the garbage collector, whose passes over large catalogs made
    tuple keys slow.
    """
    return (df[a].astype("str") + "\x00" + df[b].astype("str")).to_numpy(dtype=object)


def _in(values, allowed) -> np.ndarray:
    """
    Whether each of ``values`` (a Series, array or list of keys) is in
    ``allowed``: a set lookup, many times faster than ``Series.isin`` with
    Python values on Arrow strings.
    """
    if isinstance(values, pd.Series):
        values = values.to_numpy(dtype=object)
    allowed = allowed if isinstance(allowed, set | frozenset) else set(allowed)
    return np.fromiter((v in allowed for v in values), bool, len(values))


def _fill_arrival_events(arrivals: pd.DataFrame, origin_frames: list) -> pd.DataFrame:
    """
    Arrivals with a blank ``event_id`` take their origin's event, looked up
    in the origin frames in order. An origin id that several events use is
    ambiguous and raises ``ValueError`` naming them.
    """
    ids = arrivals["event_id"].to_numpy(dtype=object).copy()
    blank = ids == ""
    wanted = arrivals["origin_id"].to_numpy(dtype=object)[blank]
    found = np.full(len(wanted), "", dtype=object)
    for origins in origin_frames:
        pairs = origins[["resource_id", "event_id"]].drop_duplicates()
        # Only the origins still looked for; ids other events repeat are fine.
        pairs = pairs[_in(pairs["resource_id"], wanted[found == ""])]
        shared = pairs[pairs["resource_id"].duplicated(keep=False)]
        if len(shared):
            raise ValueError(
                "arrivals without an event_id name origins that several events "
                f"share; give their event_id. Events: "
                f"{sorted(set(shared['event_id']))[:5]}"
            )
        index = pd.Index(pairs["resource_id"].to_numpy(dtype=object))
        pos = index.get_indexer(wanted)
        take = (found == "") & (pos >= 0)
        found[take] = pairs["event_id"].to_numpy(dtype=object)[pos[take]]
    ids[blank] = found
    arrivals = arrivals.copy()
    arrivals["event_id"] = pd.array(ids, dtype="str")
    return arrivals


#: Time columns without which an event cannot be used: an event with one
#: of these outside the ``datetime64[ns]`` range is left out of the tables.
ESSENTIAL_TIMES = {"origins": "time", "picks": "time"}


def _skip_out_of_range(frames: dict, bad: dict) -> dict:
    """
    Tables without the events whose origin or pick times lie outside the
    ``datetime64[ns]`` range (one :class:`EventSkippedWarning`); other
    out-of-range times are already NaT (one :class:`TimeOutOfRangeWarning`).
    ``bad`` maps table names to {column: mask of out-of-range rows}.
    """
    skipped, blanked, columns = [], [], []
    for name, masks in bad.items():
        ids = frames[name]["event_id"].to_numpy(dtype=object)
        for column, mask in masks.items():
            if ESSENTIAL_TIMES.get(name) == column:
                skipped.extend(ids[mask].tolist())
            elif mask.any():
                blanked.extend(ids[mask].tolist())
                columns.append(f"{name}.{column}")
    if blanked:
        aw.warn_events(
            aw.TimeOutOfRangeWarning,
            f"have times ({', '.join(columns)}) outside 1677-09-21 to "
            "2262-04-11 (datetime64[ns]), stored as missing",
            blanked,
        )
    if not skipped:
        return frames
    aw.warn_events(
        aw.EventSkippedWarning,
        "have origin or pick times outside 1677-09-21 to 2262-04-11 "
        "(datetime64[ns]) and are left out of the tables",
        skipped,
    )
    gone = set(skipped)
    return {
        name: df[~_in(df["event_id"], gone)].reset_index(drop=True)
        for name, df in frames.items()
    }


#: Tables whose resource ids other rows refer to; an id must name one row
#: per event.
_REFERENCED = ("origins", "picks", "focal_mechanisms", "magnitudes")


def _check_links(out: dict) -> None:
    """
    Every row names an event; event ids are unique; within an event the ids
    of referenced objects (origins, picks, focal mechanisms, magnitudes) are
    unique; an arrival's origin is an origin of its own event. Ids may
    repeat across events (``cat + cat.copy()``, picks shared by events).
    """
    for name in TABLES:
        if (out[name]["event_id"] == "").any():
            raise ValueError(f"{name} has rows without an event_id")
    events = out["events"]["event_id"]
    if events.duplicated().any():
        dup = events[events.duplicated()].iloc[:5].tolist()
        raise ValueError(f"events has repeated event ids, e.g. {dup}")
    for name in _REFERENCED:
        _check_unique_ids(name, out[name])
    if len(out["arrivals"]):
        _check_arrival_origins(
            out["arrivals"], set(_pairs(out["origins"], "event_id", "resource_id"))
        )


def _check_unique_ids(name: str, df: pd.DataFrame, existing: set = frozenset()):
    """No (event, resource id) repeats in ``df`` or names one of ``existing``."""
    keys = _pairs(df, "event_id", "resource_id")
    dup = pd.Series(keys).duplicated().to_numpy()
    if existing:
        dup = dup | _in(keys, existing)
    if dup.any():
        events = pd.unique(df.loc[dup, "event_id"])[:5].tolist()
        ids = pd.unique(df.loc[dup, "resource_id"])[:5].tolist()
        raise ValueError(
            f"{name} repeats a resource id within an event, so references "
            f"to it are ambiguous: events {events}, ids {ids}"
        )


def _check_arrival_origins(arrivals: pd.DataFrame, origin_keys: set) -> None:
    unknown = ~_in(_pairs(arrivals, "event_id", "origin_id"), origin_keys)
    if unknown.any():
        rows = arrivals[unknown]
        raise ValueError(
            "arrivals reference origins that are not origins of their event: "
            f"origins {pd.unique(rows['origin_id'])[:5].tolist()} in events "
            f"{pd.unique(rows['event_id'])[:5].tolist()}"
        )


def _check_new_links(tables: EventTables, new: dict) -> None:
    """:func:`_check_links` of valid ``tables`` with ``new`` rows appended."""
    for name in _REFERENCED:
        if name in new and len(new[name]):
            old = getattr(tables, name)
            _check_unique_ids(
                name, new[name], set(_pairs(old, "event_id", "resource_id"))
            )
    arrivals = new.get("arrivals")
    if arrivals is not None and len(arrivals):
        known = set(_pairs(tables.origins, "event_id", "resource_id"))
        if "origins" in new:
            known.update(_pairs(new["origins"], "event_id", "resource_id"))
        _check_arrival_origins(arrivals, known)


def _add_missing_events(out: dict) -> pd.DataFrame:
    events = out["events"]
    known = set(events["event_id"])
    extra = []
    for name in TABLES[1:]:
        for e in pd.unique(out[name]["event_id"].to_numpy(dtype=object)):
            if e not in known:
                known.add(e)
                extra.append(e)
    if not extra:
        return events
    return pd.concat(
        [events, conform(pd.DataFrame({"event_id": extra}), "events")],
        ignore_index=True,
    )


def _set_preferred(df: pd.DataFrame, events: pd.DataFrame, column: str) -> pd.DataFrame:
    # An event's preferred id selects only that event's own rows.
    chosen = events[events[column] != ""]
    own = _pairs(chosen, "event_id", column)
    flags = _in(_pairs(df, "event_id", "resource_id"), own)
    if not np.array_equal(flags, df["preferred"].to_numpy()):
        df = df.copy()
        df["preferred"] = flags
    return df


# --------------------------------------------------------------- conversion


def object_kind(obj) -> str:
    """``"obspy"``, ``"pydantic"`` or ``"tables"``: the kind of an input."""
    if isinstance(obj, _ev.Catalog | _ev.Event):
        return "obspy"
    if isinstance(obj, sc.Catalog | sc.Event):
        return "pydantic"
    if isinstance(obj, EventTables | Mapping):
        return "tables"
    raise TypeError(
        "expected an ObsPy or obsplus pydantic Catalog or Event, EventTables, or a "
        f"mapping of DataFrames, not {type(obj).__name__}"
    )


def _events_of(obj) -> list:
    """The events of a catalog (``.events``), or ``[obj]`` for one event."""
    return list(obj.events) if isinstance(obj, _ev.Catalog | sc.Catalog) else [obj]


def to_tables(obj) -> EventTables:
    """
    Event tables of ``obj``: :class:`EventTables` (returned as is), a mapping
    of table names to DataFrames (normalized; e.g. ``{"events":
    obsplus.events_to_df(cat), "picks": obsplus.picks_to_df(cat)}``, where
    an ``events_to_df``-style events table also gives the origins and
    magnitudes), an obsplus pydantic Catalog or Event, or an ObsPy Catalog
    or Event (read directly, without obsplus extractors).

    Events that repeat an event id get unique ids in the tables (``x#2``,
    see :func:`aseis.core._objects.event_keys`); other ids may repeat across
    events. Objects without an id get a new one. An event whose origin or
    pick times lie outside 1677-09-21 to 2262-04-11 is left out (one
    ``EventSkippedWarning``); other times out of that range become NaT (one
    ``TimeOutOfRangeWarning``).
    """
    kind = object_kind(obj)
    if kind == "tables":
        # (_trusted(_normalize(...)), not EventTables(**obj): warnings then
        # skip only aseis frames, not the generated __init__.)
        if isinstance(obj, EventTables):
            return obj
        unknown = sorted(set(obj) - set(TABLES))
        if unknown:
            raise TypeError(f"unknown tables {unknown}; known: {list(TABLES)}")
        return EventTables._trusted(_normalize(dict(obj)))
    with _objects.paused_gc():  # many lists over a large heap of objects
        columns = _objects.read_events(_events_of(obj))
        bad = {n: cols.pop(_objects.OUT_OF_RANGE, {}) for n, cols in columns.items()}
        frames = {n: _fill_ids(_frame(cols, n), n) for n, cols in columns.items()}
    frames = _skip_out_of_range(frames, bad)
    _check_links(frames)
    return EventTables._trusted(frames)


def _frame(columns: dict, name: str) -> pd.DataFrame:
    """A table from reader columns (already of the right kinds)."""
    schema = SCHEMAS[name]
    n = len(columns["event_id"])
    out = {}
    for col, kind in schema.items():
        v = columns[col]
        if kind == "str":
            out[col] = pd.array(v, dtype="str") if n else pd.array([], dtype="str")
        elif kind == "optional_bool":
            out[col] = pd.array(v, dtype="boolean")
        else:
            out[col] = v
    return pd.DataFrame(out)


def from_tables(tables, output: str | None = None):
    """
    ``tables`` (anything :func:`to_tables` accepts) as ``output``:
    ``"pydantic"`` (default), ``"obspy"`` or ``"tables"``. Only what the
    tables hold is built (see the module docstring); to keep everything of
    a catalog, pass the catalog to :func:`output_results` instead.
    """
    output = check_output(output)
    tables = to_tables(tables)
    if output == "tables":
        return tables
    return _objects.build_catalog(tables, output)


def check_output(
    output: str | None = None, *, source=None, inplace: bool = False
) -> str:
    """
    The output type (``None`` gives :data:`DEFAULT_OUTPUT`), validated
    before any work. ``inplace=True`` needs an output of the input's own
    kind (and an :class:`EventTables` input for ``"tables"``).
    """
    output = DEFAULT_OUTPUT if output is None else output
    if output not in OUTPUTS:
        raise ValueError(f"output must be one of {list(OUTPUTS)}, not {output!r}")
    if inplace:
        kind = object_kind(source)
        if kind != output or (kind == "tables" and not isinstance(source, EventTables)):
            raise ValueError(
                f"inplace=True modifies the input, so output must be {kind!r} for a "
                f"{type(source).__name__} input (and EventTables for 'tables'), "
                f"not {output!r}"
            )
    return output


# ----------------------------------------------------------------- results


def new_ids(program: str, kind: str, n: int) -> list[str]:
    """``n`` new resource ids ``smi:local/aseis/<program>/<kind>/<uuid>``."""
    return _objects.new_ids(f"{program}/{kind}", n)


def new_rows(table: str, program: str, **columns) -> pd.DataFrame:
    """
    New rows of ``table`` made by ``program``: the given columns (arrays or
    scalars), new resource ids where none are given, ``method_id``
    ``smi:local/aseis/method/<program>`` (tables with a method),
    ``preferred`` True (origins, focal mechanisms and magnitudes, which
    become their events' preferred ones when attached), author
    ``aseis/<program>``, the aseis version and the current creation time;
    everything else missing.

    A ``comments`` or ``objects`` column (e.g. ``moment_tensor``) takes one
    cell per row as a list, array or Series (a cell is a text or tuple of
    texts, or a tuple of objects); a tuple, text or single object is one
    cell for every row.

    Rows of ``"events"`` add comments to existing events and take only
    ``event_id`` and ``comments``.
    """
    schema = SCHEMAS[table]
    allowed = _EVENT_RESULT_COLUMNS if table == "events" else set(schema)
    unknown = sorted(set(columns) - allowed)
    if unknown:
        raise ValueError(f"new {table} rows take no columns {unknown}")
    per_row = {k: _per_row(schema[k], v) for k, v in columns.items()}
    lengths = {len(v) for k, v in columns.items() if per_row[k]}
    if len(lengths) > 1:
        raise ValueError(
            f"columns of new {table} have different lengths {sorted(lengths)}"
        )
    n = lengths.pop() if lengths else 1
    data = {k: (_arrow_str(v) if per_row[k] else [v] * n) for k, v in columns.items()}
    if table == "events":
        return pd.DataFrame(data)
    if "resource_id" in schema and "resource_id" not in data:
        data["resource_id"] = new_ids(program, table.rstrip("s"), n)
    if "method_id" in schema and "method_id" not in data:
        data["method_id"] = [f"smi:local/aseis/method/{program}"] * n
    if table in PREFERRED and "preferred" not in data:
        data["preferred"] = [True] * n
    data.setdefault("author", [f"aseis/{program}"] * n)
    data.setdefault("version", [aseis.__version__] * n)
    data.setdefault(
        "creation_time",
        np.full(n, np.datetime64(_dt.datetime.now(_dt.UTC).replace(tzinfo=None), "ns")),
    )
    return conform(pd.DataFrame(data), table)


def _per_row(kind: str, value) -> bool:
    """Whether ``value`` holds one value per row (else one for every row)."""
    if kind in ("comments", "objects"):
        # Cells are tuples (or texts, or models): only these hold rows.
        return isinstance(value, list | np.ndarray | pd.Series | pd.Index)
    return np.ndim(value) == 1


#: The columns of events results, which add comments to existing events.
_EVENT_RESULT_COLUMNS = {"event_id", "comments"}


def _normalize_results(results: Mapping[str, pd.DataFrame], tables) -> dict:
    """
    Result rows in schema form with resource ids filled in (once, so every
    output path sees the same ids); ``preferred`` is True where not given;
    arrivals without an event take their origin's (a new origin first).
    """
    unknown = sorted(set(results) - set(TABLES))
    if unknown:
        raise ValueError(f"results for unknown tables {unknown}; known: {list(TABLES)}")
    out = {}
    for name, df in results.items():
        if name == "events":
            extra = sorted(set(df.columns) - _EVENT_RESULT_COLUMNS)
            if extra:
                raise ValueError(
                    "events results add comments to existing events and take only "
                    f"event_id and comments, not {extra}"
                )
            out[name] = conform(df, name)
            continue
        if name in PREFERRED and "preferred" not in df.columns:
            df = df.assign(preferred=True)
        out[name] = _fill_ids(conform(df, name), name)
    arrivals = out.get("arrivals")
    if arrivals is not None and (arrivals["event_id"] == "").any():
        origins = [out["origins"]] if "origins" in out else []
        out["arrivals"] = _fill_arrival_events(arrivals, [*origins, tables.origins])
    return out


def attach(
    tables: EventTables, results: Mapping[str, pd.DataFrame], *, inplace: bool = False
) -> EventTables:
    """
    ``tables`` with the rows of ``results`` (a mapping of table names to
    new rows, e.g. from :func:`new_rows`) appended. In origins, focal
    mechanisms and magnitudes the last new row of each event with
    ``preferred`` True (every row when the column is not given) becomes the
    event's preferred one; rows with ``preferred=False`` keep the old
    preference. Rows of ``"events"`` append their comments to their
    events' comments. Unchanged tables are shared, not copied; ``inplace``
    updates ``tables`` itself.
    """
    return _attach(tables, _normalize_results(results, tables), inplace)


def _attach(tables: EventTables, new: dict, inplace: bool) -> EventTables:
    """:func:`attach` of results already through :func:`_normalize_results`."""
    known = pd.Index(tables.events["event_id"])
    known_set = set(known)
    for name, df in new.items():
        unknown_events = ~_in(df["event_id"], known_set)
        if unknown_events.any():
            bad = df.loc[unknown_events, "event_id"].unique()[:5].tolist()
            raise ValueError(f"{name} results for unknown events {bad}")
    frames = tables.as_dict()
    events = frames["events"]
    notes = new.get("events")
    if notes is not None and len(notes):
        events = events.copy()
        comments = events["comments"].to_numpy(dtype=object).copy()
        pos = known.get_indexer(notes["event_id"])
        for p, texts in zip(pos, notes["comments"].tolist(), strict=True):
            comments[p] = comments[p] + texts
        events["comments"] = comments
    for name, df in new.items():
        if name == "events" or not len(df):
            continue
        frames[name] = pd.concat([frames[name], df], ignore_index=True)
        if name not in PREFERRED:
            continue
        flagged = df[df["preferred"].to_numpy()].drop_duplicates(
            "event_id", keep="last"
        )
        if len(flagged):
            column = PREFERRED[name]
            if events is frames["events"]:
                events = events.copy()
            pos = known.get_indexer(flagged["event_id"])
            values = events[column].to_numpy(dtype=object).copy()
            values[pos] = flagged["resource_id"].to_numpy(dtype=object)
            events[column] = pd.array(values, dtype="str")
    frames["events"] = events
    _check_new_links(tables, new)
    for name, column in PREFERRED.items():
        if name in new or events is not tables.events:
            frames[name] = _set_preferred(frames[name], events, column)
    target = tables if inplace else EventTables.__new__(EventTables)
    for name in TABLES:
        setattr(target, name, frames[name])
    return target


def output_results(
    source,
    tables: EventTables,
    results: Mapping[str, pd.DataFrame],
    *,
    output: str | None = None,
    inplace: bool = False,
):
    """
    The result of a catalog API: ``tables`` (from ``source``) with
    ``results`` attached, as ``output`` (see :func:`check_output`).

    For an object output the new objects are attached to the input's own
    events, so nothing of the input is lost: to shallow copies of the
    events that change (the other events, and every object they share, are
    not copied), or to the input itself with ``inplace``. An input of the
    other object kind is converted first with obsplus
    (``schema.Catalog.model_validate`` from ObsPy, ``to_obspy`` from
    pydantic). Only a tables input is built from the tables. A single input
    Event gives an Event, of either object kind.
    """
    output = check_output(output, source=source, inplace=inplace)
    kind = object_kind(source)
    # The collector's passes over a large catalog would take most of the time.
    with _objects.paused_gc():
        results = _normalize_results(results, tables)
        if output == "tables":
            return _attach(source if inplace else tables, results, inplace)
        combined = _attach(tables, results, False)
        if kind == "tables":
            return from_tables(combined, output)
        if kind != output:
            source, inplace = _convert(source, output), True  # a new object
        return _attach_objects(source, combined, results, output, inplace)


def _convert(source, output: str):
    """An ObsPy input as pydantic objects, or a pydantic one as ObsPy objects."""
    if output == "obspy":
        return source.to_obspy()
    cls = sc.Event if isinstance(source, _ev.Event) else sc.Catalog
    return cls.model_validate(source)


def _attach_objects(source, combined: EventTables, results, output: str, inplace: bool):
    new = {name: df for name, df in results.items() if len(df)}
    if "arrivals" in new:
        origins = new.get("origins", combined.origins.iloc[:0])
        known = _pairs(origins, "event_id", "resource_id")
        orphans = ~_in(_pairs(new["arrivals"], "event_id", "origin_id"), known)
        if orphans.any():
            raise ValueError(
                "new arrivals must belong to new origins (an origin's arrivals "
                "are its own); arrivals of other origins: "
                f"{new['arrivals'].loc[orphans, 'resource_id'].iloc[:5].tolist()}"
            )
    k = _objects.kit(output)
    children = _objects.build_children(
        EventTables._trusted({n: df for n, df in new.items() if n != "events"}), k
    )
    notes = {}
    if "events" in new:
        for eid, texts in zip(
            new["events"]["event_id"], new["events"]["comments"], strict=True
        ):
            notes.setdefault(eid, []).extend(texts)
    affected = set(notes).union(*(set(by_event) for by_event in children.values()))
    ev = combined.events
    rows = ev[_in(ev["event_id"], affected)]
    preferred = {
        name: dict(
            zip(
                rows["event_id"].to_numpy(dtype=object),
                rows[column].to_numpy(dtype=object),
                strict=True,
            )
        )
        for name, column in PREFERRED.items()
    }
    single = not isinstance(source, _ev.Catalog | sc.Catalog)
    events = _events_of(source)
    out_events = []
    for event, key in zip(events, _objects.event_keys(events), strict=True):
        if key not in affected:
            out_events.append(event)
            continue
        added = {
            n: by_event[key] for n, by_event in children.items() if key in by_event
        }
        updates = {n: list(getattr(event, n)) + v for n, v in added.items()}
        if key in notes:
            updates["comments"] = _comments(event, key, notes[key], k)
        for name, column in PREFERRED.items():
            if name in added and preferred[name][key]:
                updates[column] = k.rid(preferred[name][key])
        out_events.append(_update(event, updates, added, output, inplace))
    if single:
        return out_events[0]
    if inplace:
        return source
    if output == "obspy":
        cat = _ev.Catalog.__new__(_ev.Catalog)
        cat.__dict__.update(source.__dict__)
        cat.__dict__["events"] = out_events
        return cat
    return source.model_copy(update={"events": out_events})


def _comments(event, key: str, texts: list, k) -> list:
    """
    The event's comments followed by new ones of ``texts``, with ids under
    the event's id in the tables (``key``).
    """
    old = list(event.comments)
    return old + [
        k.new("Comment", resource_id=k.rid(f"{key}/comment/{len(old) + i}"), text=t)
        for i, t in enumerate(texts)
    ]


def _update(event, updates: dict, added: dict, output: str, inplace: bool):
    if output == "pydantic":
        if inplace:
            event.__dict__.update(updates)
            event.__pydantic_fields_set__.update(updates)
            return event
        # model_copy(update=...) without its per-call overhead: a shallow copy.
        return _objects._model(
            type(event),
            {**event.__dict__, **updates},
            event.__pydantic_fields_set__ | updates.keys(),
        )
    target = event if inplace else _ev.Event.__new__(type(event))
    if not inplace:
        target.__dict__.update(event.__dict__)
        # The copy gets its own id object, bound to it; the source keeps its.
        if event.resource_id is not None:
            rid = _ev.ResourceIdentifier(event.resource_id.id)
            target.__dict__["resource_id"] = rid
            rid.set_referred_object(target, warn=False)
    for k, v in updates.items():
        if k.endswith("_id"):
            setattr(target, k, v)
        else:
            target.__dict__[k] = v
    _bind_references(target, updates, added)
    return target


#: Reference attributes of ObsPy objects and the event list they name.
_REFERENCE_TARGETS = {
    "pick_id": "picks",
    "amplitude_id": "amplitudes",
    "origin_id": "origins",
    "triggering_origin_id": "origins",
    "derived_origin_id": "origins",
    "magnitude_id": "magnitudes",
    "moment_magnitude_id": "magnitudes",
    "station_magnitude_id": "station_magnitudes",
}

_PLANS: dict = {}


def _plan(cls) -> tuple:
    """
    (reference attributes, nested attributes that may hold references,
    containers) of an ObsPy event class, worked out once per class.
    """
    plan = _PLANS.get(cls)
    if plan is None:
        _PLANS[cls] = ((), (), ())  # (a guard against recursive types)
        refs = tuple(n for n, _ in cls._properties if n in _REFERENCE_TARGETS)
        nested = tuple(
            n
            for n, t in cls._properties
            if isinstance(t, type) and hasattr(t, "_properties") and any(_plan(t))
        )
        plan = _PLANS[cls] = (refs, nested, tuple(cls._containers))
    return plan


def _walk_references(obj, bind) -> None:
    """``bind(rid, event list)`` for every reference within ``obj``."""
    refs, nested, containers = _plan(type(obj))
    d = obj.__dict__
    for name in refs:
        bind(d.get(name), _REFERENCE_TARGETS[name])
    for name in nested:
        value = d.get(name)
        if value is not None:
            _walk_references(value, bind)
    for name in containers:
        for value in d.get(name) or ():
            if hasattr(value, "_properties"):
                _walk_references(value, bind)


def _bind_references(event, updates: dict, added: dict) -> None:
    """
    Bind every reference within the new ObsPy objects (arrivals' picks, a
    moment tensor's origin, ...) and the new preferred ids to the objects
    of ``event`` they name, so that they never resolve to an object of
    another catalog with the same id.
    """
    lookup = {}

    def bind(rid, attr):
        if rid is None:
            return
        table = lookup.get(attr)
        if table is None:
            table = lookup[attr] = {
                o.resource_id.id: o for o in getattr(event, attr) if o.resource_id
            }
        obj = table.get(rid.id)
        if obj is not None:
            rid.set_referred_object(obj, warn=False)

    for objs in added.values():
        for obj in objs:
            _walk_references(obj, bind)
    for name, column in PREFERRED.items():
        if column in updates:
            bind(updates[column], name)


# ----------------------------------------------------------------- helpers


def _id_string(resource_id) -> str:
    """The id string of a str, an ObsPy or a pydantic resource identifier."""
    if isinstance(resource_id, str):
        return resource_id
    rid = getattr(resource_id, "id", None)
    return str(resource_id) if rid is None else str(rid)


def stream_id(resource_id) -> int:
    """
    Random stream of an event: its resource id string (a str, or the id of
    an ObsPy or pydantic ``ResourceIdentifier``) encoded as UTF-8, hashed
    with BLAKE2b at ``digest_size=8`` (a different hash from the default
    64-byte digest, not a prefix of it), read as a little-endian signed
    64-bit integer::

        int.from_bytes(
            hashlib.blake2b(id_str.encode("utf-8"), digest_size=8).digest(),
            "little", signed=True,
        )

    It does not depend on the event's position or on the rest of the
    catalog, nor on the object kind holding the id.
    """
    data = _id_string(resource_id).encode("utf-8")
    digest = hashlib.blake2b(data, digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=True)


def stream_ids(event_ids) -> np.ndarray:
    """:func:`stream_id` of each event id (int64 array)."""
    ids = pd.Series(np.asarray(event_ids, dtype=object))
    codes, uniques = pd.factorize(ids)
    values = np.array([stream_id(u) for u in uniques], dtype=np.int64)
    return values[codes] if len(codes) else np.zeros(0, dtype=np.int64)


__all__ = [
    "DEFAULT_OUTPUT",
    "ESSENTIAL_TIMES",
    "OUTPUTS",
    "EventTables",
    "attach",
    "check_output",
    "conform",
    "from_tables",
    "new_ids",
    "new_rows",
    "object_kind",
    "output_results",
    "stream_id",
    "stream_ids",
    "to_tables",
]
