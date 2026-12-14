"""Double-difference relocation with a locally built HypoDD (Waldhauser).

The run files are built here from the shared event tables
(:mod:`aseis.core`), independently of the aseis.hypodd port, so that
the original programs check the port's reading of the catalog as well as
its algorithms. Only the defaults (:data:`aseis.hypodd.DEFAULTS`) are
shared, so that both programs get the same parameters.
"""

from __future__ import annotations

import datetime as dt_
import os
import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd

from aseis.core import tables as T
from aseis.core.programs import ProgramError, run_program
from aseis.core.relative import check_differential_times, event_numbers, station_codes
from aseis.core.select import phase_picks, preferred_origins, relative_seconds
from aseis.core.stations import StationsLike, station_table
from aseis.core.velocity import VelocityModel
from aseis.core.workdir import working_directory
from aseis.hypodd import DEFAULTS

#: MAXEVE0 of the aseis HypoDD build: the most events its SVD solver takes.
MAX_SVD_EVENTS = 215

__all__ = ["MAX_SVD_EVENTS", "relocate"]

_EPOCH = dt_.datetime(1970, 1, 1)
_NS = 1_000_000_000


def _write(workdir, name: str, text: str) -> None:
    with open(os.path.join(workdir, name), "w") as fh:
        fh.write(text)


def _civil(ns: int, decimals: int) -> tuple[int, int, int, int, int, float]:
    """Year, month, day, hour, minute and seconds of ``ns`` (ns since 1970)
    with the seconds rounded to ``decimals`` and carried."""
    unit = 10 ** (9 - decimals)
    ticks = (int(ns) + unit // 2) // unit
    whole, frac = divmod(ticks, 10**decimals)
    t = _EPOCH + dt_.timedelta(seconds=whole)
    return t.year, t.month, t.day, t.hour, t.minute, t.second + frac / 10**decimals


def _value(v) -> float:
    """A value to write: unknown as 0."""
    return float(v) if np.isfinite(v) else 0.0


def _events(tables: T.EventTables, numbers: dict[str, int], datum: float):
    """The events with a complete reference origin: a DataFrame indexed by
    event id with number, time (int64 ns), latitude, longitude, depth (km
    below the datum), magnitude, errors (km) and rms (s)."""
    origins = preferred_origins(tables)
    ev = pd.DataFrame(
        {
            "number": [numbers[e] for e in origins.index],
            "time": origins["time"].to_numpy(dtype="datetime64[ns]").astype(np.int64),
            "latitude": origins["latitude"].to_numpy(dtype=np.float64),
            "longitude": origins["longitude"].to_numpy(dtype=np.float64),
            "depth": origins["depth"].to_numpy(dtype=np.float64) / 1000.0 - datum,
            "eh": origins["horizontal_uncertainty"].to_numpy(dtype=np.float64) / 1e3,
            "ez": origins["depth_uncertainty"].to_numpy(dtype=np.float64) / 1e3,
            "rms": origins["standard_error"].to_numpy(dtype=np.float64),
        },
        index=pd.Index(origins.index, name="event_id"),
    )
    complete = ~np.isnat(
        origins["time"].to_numpy(dtype="datetime64[ns]")
    ) & np.isfinite(ev[["latitude", "longitude", "depth"]].to_numpy()).all(axis=1)
    ev = ev[complete]
    # The preferred magnitude, else the last.
    mags = tables.magnitudes
    mag = {}
    for row in mags.itertuples(index=False):
        if row.event_id not in mag or row.preferred or not mag[row.event_id][1]:
            mag[row.event_id] = (row.mag, bool(row.preferred))
    ev["magnitude"] = [mag.get(e, (np.nan,))[0] for e in ev.index]
    return ev.sort_values("number"), origins.loc[ev.index]


def _event_line(e) -> str:
    y, mo, d, h, mi, s = _civil(e.time, 2)
    hs = round(s * 100)
    return (
        f"{y:04}{mo:02}{d:02}  {h:2}{mi:02}{hs:04} {e.latitude:9.4f} "
        f"{e.longitude:10.4f} {e.depth:10.3f} {_value(e.magnitude):6.2f} "
        f"{_value(e.eh):7.2f} {_value(e.ez):7.2f} {_value(e.rms):6.2f} {e.number:10}"
    )


def _phase_header(e) -> str:
    y, mo, d, h, mi, s = _civil(e.time, 3)
    return (
        f"# {y:4} {mo:2} {d:2} {h:2} {mi:2} {s:6.3f} {e.latitude:10.6f} "
        f"{e.longitude:11.6f} {e.depth:9.3f} {_value(e.magnitude):5.2f} "
        f"{_value(e.eh):6.2f} {_value(e.ez):6.2f} {_value(e.rms):6.2f} {e.number:10}"
    )


def _phase_file(tables, events, origins, codes) -> tuple[str, int]:
    """phase.dat of the first P and S pick per event, station and phase at
    the known stations, weighted by the time_weight of its arrival (1
    without one); and the number of picks written."""
    picks = phase_picks(tables, ("P", "S"))
    known = [
        (n, s) in codes for n, s in zip(picks["network"], picks["station"], strict=True)
    ]
    picks = picks[
        picks["event_id"].isin(events.index).to_numpy()
        & ~picks["time"].isna().to_numpy()
        & np.asarray(known, dtype=bool)
    ]
    picks = picks.drop_duplicates(["event_id", "network", "station", "phase"])
    travel = relative_seconds(picks, origins)
    weight = picks["time_weight"].to_numpy(dtype=np.float64)
    weight = np.where(np.isfinite(weight), weight, 1.0)
    lines = {e: [] for e in events.index}
    for row, tt, w in zip(picks.itertuples(index=False), travel, weight, strict=True):
        code = codes[(row.network, row.station)]
        lines[row.event_id].append(f"{code:<7} {tt:10.4f} {w:8.4f}   {row.phase}")
    text = []
    for e in events.itertuples():
        text.append(_phase_header(e))
        text.extend(lines[e.Index])
    return "".join(f"{line}\n" for line in text), len(picks)


def _dt_file(table, numbers, events, codes, kind: str) -> tuple[str, int]:
    """dt.ct or dt.cc of a differential time table (rows of unknown events
    or stations dropped with a warning); and the rows written."""
    table = check_differential_times(table)
    has_tt = kind == "ct" and {"travel_time_1", "travel_time_2"} <= set(table.columns)
    keep = (
        table["event_id_1"].isin(events.index)
        & table["event_id_2"].isin(events.index)
        & pd.Series(
            [
                (n, s) in codes
                for n, s in zip(table["network"], table["station"], strict=True)
            ],
            index=table.index,
        )
    ).to_numpy()
    if not keep.all():
        warnings.warn(
            f"{int((~keep).sum())} differential time(s) of unknown events or "
            "stations dropped",
            stacklevel=3,
        )
    table = table[keep]
    out = []
    for (e1, e2), group in table.groupby(["event_id_1", "event_id_2"], sort=False):
        head = f"# {numbers[e1]:9} {numbers[e2]:9}"
        out.append(head if kind == "ct" else f"{head} {0.0:12.6f}")
        for row in group.itertuples(index=False):
            code = codes[(row.network, row.station)]
            if kind == "cc":
                out.append(f"{code:<7} {row.dt:12.6f} {row.weight:7.4f} {row.phase}")
                continue
            tt1, tt2 = (
                (row.travel_time_1, row.travel_time_2) if has_tt else (row.dt, 0.0)
            )
            out.append(f"{code:<7} {tt1:7.3f} {tt2:7.3f} {row.weight:6.4f} {row.phase}")
    return "".join(f"{line}\n" for line in out), len(table)


def _hypodd_inp(files: dict, model: VelocityModel, data: str, opt: dict) -> str:
    """hypoDD.inp in the version 2 format."""
    iterations = opt["iterations"]
    if iterations is None:
        iterations = DEFAULTS[f"iterations_{data}"]
    iterations = np.asarray(iterations, dtype=np.float64)
    top = model.depth - model.depth[0]
    lines = ["hypoDD_2"]
    lines += [files.get(k) or "-" for k in ("cc", "ct", "event", "station")]
    lines += ["hypoDD.loc", "hypoDD.reloc", "hypoDD.sta", "hypoDD.res", "hypoDD.src"]
    idat = {"cc": 1, "ct": 2, "both": 3}[data]
    lines += [
        f"{idat} 3 {opt['max_distance']}",
        f"{opt['min_obs_cc']} {opt['min_obs_ct']} -9 -9 -9",
        f"2 {1 if opt['solver'] == 'svd' else 2} "
        f"{1 if opt['remove_airquakes'] else 0} {len(iterations)}",
        *(
            " ".join(
                str(int(v)) if k == 0 else repr(float(v)) for k, v in enumerate(it)
            )
            for it in iterations
        ),
        "1",
        " ".join(repr(float(v)) for v in top) + " -9",
        " ".join(repr(float(v)) for v in model.vp) + " -9",
        " ".join(repr(float(v)) for v in model.vp / model.vs) + " -9",
        "0",
    ]
    return "".join(f"{line}\n" for line in lines)


def _read_reloc(path) -> pd.DataFrame:
    """hypoDD.reloc (ID LAT LON DEPTH X Y Z EX EY EZ YR MO DY HR MI SC MAG
    NCCP NCCS NCTP NCTS RCC RCT CID): number, latitude, longitude, depth
    (km below the datum), errors (m), time (int64 ns), rms (s; NaN for
    none) and cluster."""
    rows = []
    with open(path) as fh:
        for line in fh:
            f = line.split()
            if not f:
                continue
            y, mo, d, h, mi = (int(v) for v in f[10:15])
            whole = (dt_.datetime(y, mo, d, h, mi) - _EPOCH) // dt_.timedelta(seconds=1)
            rcc, rct = float(f[21]), float(f[22])
            rows.append(
                {
                    "number": int(f[0]),
                    "latitude": float(f[1]),
                    "longitude": float(f[2]),
                    "depth": float(f[3]),
                    "x_error": float(f[7]),
                    "y_error": float(f[8]),
                    "z_error": float(f[9]),
                    "time": whole * _NS + round(float(f[15]) * _NS),
                    "n_cc_p": int(f[17]),
                    "n_cc_s": int(f[18]),
                    "n_ct_p": int(f[19]),
                    "n_ct_s": int(f[20]),
                    "rms_cc": rcc if rcc >= 0 else np.nan,
                    "rms_ct": rct if rct >= 0 else np.nan,
                    "cluster": int(f[23]),
                }
            )
    return pd.DataFrame(rows)


def _origins(reloc: pd.DataFrame, by_number: dict, datum: float, errors: bool):
    """New origins rows (:func:`aseis.core.tables.new_rows`) of the
    relocated events (errors, 1.96 sigma, at 95% only from SVD)."""
    n = len(reloc)

    def error(name):
        return reloc[name].to_numpy(np.float64) if errors else np.full(n, np.nan)

    ex, ey, ez = error("x_error"), error("y_error"), error("z_error")
    h = np.fmax(ex, ey)
    at_95 = np.where(np.isfinite(h), 95.0, np.nan)
    comments = [
        (
            f"HypoDD cluster {r.cluster}; {r.n_cc_p} P and {r.n_cc_s} S "
            f"cross-correlation, {r.n_ct_p} P and {r.n_ct_s} S catalog "
            "differential times (reference run)",
        )
        for r in reloc.itertuples(index=False)
    ]
    return T.new_rows(
        "origins",
        "hypodd",
        event_id=np.array([by_number[i] for i in reloc["number"]], dtype=object),
        time=reloc["time"].to_numpy(np.int64).view("datetime64[ns]"),
        latitude=reloc["latitude"].to_numpy(np.float64),
        longitude=reloc["longitude"].to_numpy(np.float64),
        depth=(reloc["depth"].to_numpy(np.float64) + datum) * 1000.0,
        depth_type="from location",
        horizontal_uncertainty=h,
        min_horizontal_uncertainty=np.fmin(ex, ey),
        max_horizontal_uncertainty=h,
        azimuth_max_horizontal_uncertainty=np.where(
            np.isfinite(h), np.where(ex >= ey, 90.0, 0.0), np.nan
        ),
        preferred_description=np.where(
            np.isfinite(h), "uncertainty ellipse", None
        ).astype(object),
        confidence_level=at_95,
        depth_uncertainty=ez,
        depth_confidence_level=at_95,
        comments=comments,
    )


def relocate(
    catalog,
    stations: StationsLike,
    velocity_model: VelocityModel,
    *,
    catalog_dt: pd.DataFrame | None = None,
    cross_dt: pd.DataFrame | None = None,
    use_catalog: bool | None = None,
    min_weight: float | None = None,
    max_distance: float | None = None,
    max_separation: float | None = None,
    max_neighbors: int | None = None,
    min_links: int | None = None,
    min_observations: int | None = None,
    max_observations: int | None = None,
    min_obs_cc: int | None = None,
    min_obs_ct: int | None = None,
    solver: str | None = None,
    iterations: Sequence[Sequence[float]] | None = None,
    remove_airquakes: bool | None = None,
    workdir: str | os.PathLike | None = None,
    timeout: float | None = None,
):
    """
    Relocate a catalog with HypoDD.

    The catalog (an ObsPy or obsplus pydantic Catalog) is read from its
    shared event tables (:func:`aseis.core.tables.to_tables`) as
    :func:`aseis.hypodd.relocate` reads it, but by code of its own: the
    events with a complete reference origin (preferred, else last), each
    station at its first channel, and the first P and S pick per event,
    station and phase (:func:`aseis.core.select.phase_picks`), weighted by
    the time_weight of its arrival, else 1. The top of the velocity model
    is the datum of depths and station elevations. The parameters mean
    the same, with the same defaults (:data:`aseis.hypodd.DEFAULTS`).
    Catalog differential times are made by ph2dt from the picks, unless
    ``catalog_dt`` gives them or ``use_catalog`` is False; waveform
    cross-correlation differential times can be added with ``cross_dt``.
    Events are numbered by :func:`aseis.core.relative.event_numbers`.

    HypoDD is not bundled in aseis wheels because its license does not allow
    redistribution of modified code; build it locally with
    ``ASEIS_HYPODD=ON pip install aseis --no-binary aseis`` (see README).

    Parameters
    ----------
    catalog
        Events with reference origins and, for catalog data, P and S picks.
    stations
        Inventory or DataFrame with the station coordinates.
    velocity_model
        Layered model (constant velocity layers, depths of layer tops).
    catalog_dt, cross_dt
        Optional catalog and cross-correlation differential times
        (:mod:`aseis.core.relative` tables). Catalog rows take their
        travel_time_1 and travel_time_2 columns when given, else dt and 0.
    use_catalog, min_weight, max_distance, max_separation, max_neighbors,
    min_links, min_observations, max_observations, min_obs_cc, min_obs_ct,
    iterations, remove_airquakes
        As in :func:`aseis.hypodd.relocate`; ``max_distance`` sets ph2dt's
        MAXDIST and hypoDD's DIST, by default 500 and 150 km.
    solver
        "svd" or "lsqr"; by default as :func:`aseis.hypodd.relocate`
        chooses. SVD takes at most :data:`MAX_SVD_EVENTS` events.
    workdir
        Directory in which to keep the run files; a temporary one is used
        and deleted when None.
    timeout
        Seconds after which each program run is aborted.

    Returns
    -------
    The catalog (:func:`aseis.core.tables.output_results`, of the input's
    kind) in which every relocated event has a new preferred origin; the
    other events are unchanged.
    """
    use_catalog = DEFAULTS.value("use_catalog", use_catalog)
    if not use_catalog and cross_dt is None:
        raise ValueError("give cross_dt or use catalog picks")
    ph2dt_opt = {
        k: DEFAULTS["ph2dt"][k] if v is None else v
        for k, v in {
            "min_weight": min_weight,
            "max_distance": max_distance,
            "max_separation": max_separation,
            "max_neighbors": max_neighbors,
            "min_links": min_links,
            "min_observations": min_observations,
            "max_observations": max_observations,
        }.items()
    }
    opt = {
        "max_distance": DEFAULTS.value("max_distance", max_distance),
        "min_obs_cc": DEFAULTS.value("min_obs_cc", min_obs_cc),
        "min_obs_ct": DEFAULTS.value("min_obs_ct", min_obs_ct),
        "remove_airquakes": DEFAULTS.value("remove_airquakes", remove_airquakes),
        "iterations": iterations,
    }
    datum = float(velocity_model.depth[0])
    tables = T.to_tables(catalog)
    numbers = event_numbers(catalog)
    events, origins = _events(tables, numbers, datum)
    n = len(events)
    if solver is None:
        solver = "svd" if n <= DEFAULTS["auto_svd_events"] else "lsqr"
    if solver not in ("svd", "lsqr"):
        raise ValueError("solver must be 'svd' or 'lsqr'")
    if solver == "svd" and n > MAX_SVD_EVENTS:
        raise ValueError(
            f"the HypoDD build's SVD takes at most {MAX_SVD_EVENTS} events"
        )
    opt["solver"] = solver
    stas = station_table(stations)
    keys = list(zip(stas["network"], stas["station"], strict=True))
    codes = station_codes(keys, 7)
    elevation = stas["elevation"].to_numpy(dtype=np.float64) + datum * 1000.0
    with working_directory(workdir) as wd:
        _write(
            wd,
            "station.dat",
            "".join(
                f"{codes[k]:<7} {lat:12.6f} {lon:12.6f} {_value(z):9.1f}\n"
                for k, lat, lon, z in zip(
                    keys, stas["latitude"], stas["longitude"], elevation, strict=True
                )
            ),
        )
        _write(
            wd, "event.dat", "".join(f"{_event_line(e)}\n" for e in events.itertuples())
        )
        files = {"event": "event.dat", "station": "station.dat"}
        if use_catalog and catalog_dt is None:
            text, _ = _phase_file(tables, events, origins, codes)
            _write(wd, "phase.dat", text)
            _write(
                wd,
                "ph2dt.inp",
                "* ph2dt.inp\n* station file:\nstation.dat\n* phase file:\n"
                "phase.dat\n* MINWGHT MAXDIST MAXSEP MAXNGH MINLNK MINOBS MAXOBS\n"
                + " ".join(str(v) for v in ph2dt_opt.values())
                + "\n",
            )
            run_program("ph2dt", ["ph2dt.inp"], cwd=wd, timeout=timeout)
            path = os.path.join(wd, "dt.ct")
            if os.path.exists(path) and os.path.getsize(path):
                files["ct"] = "dt.ct"
        elif use_catalog:
            text, rows = _dt_file(catalog_dt, numbers, events, codes, "ct")
            _write(wd, "dt.ct", text)
            if rows:
                files["ct"] = "dt.ct"
        if cross_dt is not None:
            text, rows = _dt_file(cross_dt, numbers, events, codes, "cc")
            _write(wd, "dt.cc", text)
            if rows:
                files["cc"] = "dt.cc"
        if "ct" not in files and "cc" not in files:
            raise ValueError("no differential time data to relocate with")
        data = (
            "both"
            if "ct" in files and "cc" in files
            else next(k for k in ("ct", "cc") if k in files)
        )
        if "ct" not in files:
            opt["min_obs_ct"] = 0
        _write(wd, "hypoDD.inp", _hypodd_inp(files, velocity_model, data, opt))
        proc = run_program("hypoDD", ["hypoDD.inp"], cwd=wd, timeout=timeout)
        out = os.path.join(wd, "hypoDD.reloc")
        if not os.path.exists(out):
            raise ProgramError("hypoDD", proc.returncode, proc.stdout, proc.stderr)
        reloc = _read_reloc(out)
    by_number = {v: k for k, v in numbers.items()}
    reloc = reloc[reloc["number"].isin(list(by_number))] if len(reloc) else reloc
    results = {}
    if len(reloc):
        results["origins"] = _origins(reloc, by_number, datum, solver == "svd")
    return T.output_results(catalog, tables, results)
