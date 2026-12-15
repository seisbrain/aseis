"""
CSV and Parquet tables: station tables, differential times and 1D velocity
models.

The kind readers (:func:`aseis.io.read_stations`,
:func:`aseis.io.read_differential_times`,
:func:`aseis.io.read_velocity_model`) convert a table to the kind's shared
type; the functions here read and write the tables themselves, losslessly:

- CSV is UTF-8 with a header line, comma separated, ``\\n`` line endings,
  no index column; a missing number is an empty field. :func:`read_csv`
  returns every column as text (pandas ``str``) exactly as in the file, so
  codes such as location ``"00"`` and network ``"NA"`` stay text (pandas'
  own ``read_csv`` makes them ``0`` and NaN); the kind readers convert the
  numeric columns.
- Parquet keeps the column types (:func:`read_parquet` returns them as
  stored).

The columns of each kind:

- stations: ``network``, ``station``, ``latitude``, ``longitude``,
  ``elevation`` (m), optionally ``location``, ``channel`` and ``depth``
  (m, burial depth): a channel table
  (:func:`aseis.core.stations.channel_table`).
- differential times: ``event_id_1``, ``event_id_2``, ``network``,
  ``station``, ``phase``, ``dt`` (s), ``weight``, optionally ``cc`` and
  ``kind`` (:func:`aseis.core.relative.check_differential_times`).
- 1D velocity models: ``depth`` (km, top of each layer), ``vp``, ``vs``
  (km/s), one row per layer (:meth:`aseis.core.VelocityModel.to_dataframe`);
  the model's ``name`` is not stored.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

from aseis.core.relative import DT_COLUMNS, check_differential_times
from aseis.core.stations import channel_table
from aseis.core.velocity import VelocityModel
from aseis.io._format import Format
from aseis.io._source import PREFIX, Source, open_source, write_bytes, write_text

__all__ = ["read_csv", "read_parquet", "write_csv", "write_parquet"]

#: Columns a table of each kind must have, and its numeric columns.
REQUIRED = {
    "stations": ("network", "station", "latitude", "longitude", "elevation"),
    "differential_times": tuple(DT_COLUMNS),
    "velocity_model": ("depth", "vp", "vs"),
}
_NUMERIC = {
    "stations": ("latitude", "longitude", "elevation", "depth"),
    "differential_times": ("dt", "weight", "cc"),
    "velocity_model": ("depth", "vp", "vs"),
}


def _csv(src: Source) -> pd.DataFrame:
    try:
        return pd.read_csv(io.StringIO(src.text()), dtype="str", na_filter=False)
    except ValueError as e:  # (pandas' ParserError and EmptyDataError included)
        raise ValueError(f"{src.name}: not a CSV table: {e}") from e


def read_csv(source=None, *, text: str | None = None) -> pd.DataFrame:
    """
    A CSV table (see the module docstring) from ``source`` (a path, bytes
    or a file object, compressed or not) or ``text=``, every column as text
    (pandas ``str``), exactly as written. ``ValueError`` if it is not a CSV
    table.
    """
    return _csv(open_source(source, text=text))


def write_csv(table: pd.DataFrame, path) -> None:
    """
    Write a DataFrame as CSV (see the module docstring) to ``path`` (a
    path, written atomically and compressed by a ``.gz``, ``.bz2``, ``.xz``
    or ``.zst`` suffix, or a binary file object). Numbers are written with
    every digit (``repr``), so they read back exactly.
    """
    if not isinstance(table, pd.DataFrame):
        raise TypeError(f"table must be a DataFrame, not {type(table).__name__}")
    write_text(path, table.to_csv(index=False, lineterminator="\n"))


def _parquet(src: Source) -> pd.DataFrame:
    import pyarrow as pa

    data = src.path if src.path is not None else io.BytesIO(src.data())
    try:
        return pd.read_parquet(data)
    except (pa.ArrowException, OSError, ValueError) as e:
        raise ValueError(f"{src.name}: not a Parquet table: {e}") from e


def read_parquet(source=None) -> pd.DataFrame:
    """A Parquet table from ``source`` (a path, bytes or a file object),
    its columns as stored. ``ValueError`` if it is not one."""
    return _parquet(open_source(source))


def write_parquet(table: pd.DataFrame, path) -> None:
    """Write a DataFrame as Parquet (without its index) to ``path`` (a
    path, written atomically, or a binary file object)."""
    if not isinstance(table, pd.DataFrame):
        raise TypeError(f"table must be a DataFrame, not {type(table).__name__}")
    buf = io.BytesIO()
    table.to_parquet(buf, index=False)
    write_bytes(path, buf.getvalue())


# ------------------------------------------------------------------- kinds


def _numbers(df: pd.DataFrame, kind: str, name: str) -> pd.DataFrame:
    """The numeric columns of a CSV table as float64 (empty fields NaN)."""
    df = df.copy()
    for col in _NUMERIC[kind]:
        if col in df.columns and df[col].dtype == "str":
            values = df[col].str.strip()
            try:
                df[col] = pd.to_numeric(values.where(values != "", np.nan)).astype(
                    "float64"
                )
            except (TypeError, ValueError) as e:
                raise ValueError(f"{name}: column {col!r}: {e}") from e
    return df


def to_kind(df: pd.DataFrame, kind: str, name: str):
    """A table read from ``name`` as the shared type of ``kind``."""
    missing = [c for c in REQUIRED[kind] if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: a {kind} table needs columns {missing}")
    df = _numbers(df, kind, name)
    try:
        if kind == "stations":
            return channel_table(df)
        if kind == "differential_times":
            return check_differential_times(df)
        return VelocityModel.from_dataframe(df)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name}: {e}") from e


def from_kind(data, kind: str) -> pd.DataFrame:
    """The table of ``data`` of ``kind`` (the inverse of :func:`to_kind`)."""
    if kind == "stations":
        return channel_table(data)
    if kind == "differential_times":
        return check_differential_times(data)
    if not isinstance(data, VelocityModel):
        raise TypeError(
            "a 1D velocity model is written from an aseis.core.VelocityModel, "
            f"not {type(data).__name__} (write 3D models as netcdf or zarr)"
        )
    return data.to_dataframe()


def _sniff_csv(src: Source, kind: str | None) -> bool:
    """A comma on the first line, no NUL bytes, and the start of the content
    (cut at its last full line) parses as a CSV table with the kind's
    columns."""
    head = src.prefix()
    if b"," not in head.split(b"\n", 1)[0] or b"\x00" in head:
        return False
    if len(head) == PREFIX and b"\n" in head:
        head = head[: head.rfind(b"\n") + 1]
    try:
        df = _csv(Source(src.name, data=head))
    except ValueError:
        return False
    return kind not in REQUIRED or set(REQUIRED[kind]) <= set(df.columns)


def _read_csv(src: Source, kind: str):
    return to_kind(_csv(src), kind, src.name)


def _write_csv(data, dest, kind: str) -> None:
    write_csv(from_kind(data, kind), dest)


def _read_parquet(src: Source, kind: str):
    return to_kind(_parquet(src), kind, src.name)


def _write_parquet(data, dest, kind: str) -> None:
    write_parquet(from_kind(data, kind), dest)


_KINDS = ("stations", "differential_times", "velocity_model")

FORMATS = (
    Format(
        name="csv",
        module="aseis.io.table",
        description="CSV table (UTF-8, header line, comma separated)",
        reads=_KINDS,
        writes=_KINDS,
        read=_read_csv,
        write=_write_csv,
        sniff=_sniff_csv,
        extensions=(".csv",),
    ),
    Format(
        name="parquet",
        module="aseis.io.table",
        description="Apache Parquet table",
        reads=_KINDS,
        writes=_KINDS,
        read=_read_parquet,
        write=_write_parquet,
        sniff=lambda src, kind: src.prefix().startswith(b"PAR1"),
        extensions=(".parquet", ".pq"),
    ),
)
