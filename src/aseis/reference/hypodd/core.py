"""Double-difference relocation with a locally built HypoDD (Waldhauser)."""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
import pandas as pd
from obspy import Catalog

from aseis._aseis import hypodd as _files
from aseis.core.programs import ProgramError, run_program
from aseis.core.relative import event_numbers
from aseis.core.stations import StationsLike
from aseis.core.velocity import VelocityModel
from aseis.core.workdir import working_directory
from aseis.hypodd import DEFAULTS, io
from aseis.hypodd._catalog import (
    DataDroppedWarning,
    Inputs,
    add_origins,
    catalog_picks,
    collect,
    differential_time_columns,
    event_frame,
    model_columns,
    pick_frame,
    warn,
)
from aseis.hypodd.core import _reference_uncertainty, check_keywords

#: MAXEVE0 of the aseis HypoDD build: the most events its SVD solver takes.
MAX_SVD_EVENTS = 215

__all__ = ["MAX_SVD_EVENTS", "relocate"]


def _write(workdir, name: str, text: str) -> None:
    with open(os.path.join(workdir, name), "w") as fh:
        fh.write(text)


def relocate(
    catalog: Catalog,
    stations: StationsLike,
    velocity_model: VelocityModel,
    *,
    catalog_dt: pd.DataFrame | None = None,
    cross_dt: pd.DataFrame | None = None,
    use_catalog: bool | None = None,
    reference_uncertainty: float | None = None,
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
    **renamed,
) -> Catalog:
    """
    Relocate a catalog with HypoDD.

    The catalog is read as :func:`aseis.hypodd.relocate` reads it (the top
    of the velocity model is the datum of depths and station elevations),
    and the parameters mean the same, with the same defaults
    (:data:`aseis.hypodd.DEFAULTS`). Catalog differential times are made
    by ph2dt from the picks of the catalog, unless ``catalog_dt`` gives
    them or ``use_catalog`` is False; waveform cross-correlation
    differential times can be added with ``cross_dt``.

    HypoDD is not bundled in aseis wheels because its license does not allow
    redistribution of modified code; build it locally with
    ``ASEIS_HYPODD=ON pip install aseis --no-binary aseis`` (see README).

    Parameters
    ----------
    catalog
        Events with reference (preferred) origins and, for catalog data,
        P and S picks.
    stations
        Inventory or DataFrame with the station coordinates.
    velocity_model
        Layered model (constant velocity layers, depths of layer tops).
    catalog_dt, cross_dt
        Optional catalog and cross-correlation differential times, with
        columns event_id_1, event_id_2 (event resource ids), network,
        station, phase, dt (travel time 1 minus 2, s) and weight.
    use_catalog, reference_uncertainty, min_weight, max_distance,
    max_separation, max_neighbors, min_links, min_observations,
    max_observations, min_obs_cc, min_obs_ct, iterations, remove_airquakes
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
    A copy of the catalog in which every relocated event has a new
    preferred origin; the other events are unchanged.
    """
    check_keywords("relocate", renamed)
    if use_catalog is None:
        use_catalog = DEFAULTS["use_catalog"]
    if not use_catalog and cross_dt is None:
        raise ValueError("give cross_dt or use catalog picks")
    reference_uncertainty = _reference_uncertainty(reference_uncertainty)
    catalog = catalog.copy()
    events = event_frame(catalog)
    inputs = collect(events, stations, velocity_model)
    n = len(inputs.event_ids)
    if solver is None:
        solver = "svd" if n <= DEFAULTS["auto_svd_events"] else "lsqr"
    if solver not in ("svd", "lsqr"):
        raise ValueError("solver must be 'svd' or 'lsqr'")
    if solver == "svd" and n > MAX_SVD_EVENTS:
        raise ValueError(
            f"the HypoDD build's SVD takes at most {MAX_SVD_EVENTS} events"
        )
    # Event numbers as aseis.core.relative.event_numbers gives them (catalog
    # position from 1, keyed as the differential time tables name events).
    numbers = event_numbers(catalog)
    inputs.events["id"] = np.array(
        [numbers[e] for e in inputs.event_ids], dtype=np.int64
    )
    ids = inputs.events["id"]
    unknown, dropped = [], 0
    with working_directory(workdir) as wd:
        _write(wd, "station.dat", _files.format_stations(inputs.codes, inputs.stations))
        _write(wd, "event.dat", _files.format_events(inputs.events))
        have_ct = have_cc = False
        if use_catalog and catalog_dt is None:
            picks, _, at_unknown = catalog_picks(
                pick_frame(catalog, None), inputs, reference_uncertainty
            )
            warn(
                DataDroppedWarning,
                "pick(s) at stations without coordinates dropped",
                at_unknown,
                count=len(at_unknown),
            )
            _write(
                wd, "phase.dat", _files.format_phase(inputs.events, picks, inputs.codes)
            )
            _write(
                wd,
                "ph2dt.inp",
                _files.format_ph2dt_inp(
                    "station.dat",
                    "phase.dat",
                    min_weight=min_weight,
                    max_distance=max_distance,
                    max_separation=max_separation,
                    max_neighbors=max_neighbors,
                    min_links=min_links,
                    min_observations=min_observations,
                    max_observations=max_observations,
                ),
            )
            run_program("ph2dt", ["ph2dt.inp"], cwd=wd, timeout=timeout)
            have_ct = os.path.exists(os.path.join(wd, "dt.ct")) and bool(
                os.path.getsize(os.path.join(wd, "dt.ct"))
            )
        elif use_catalog:
            ct, u, d = differential_time_columns(catalog_dt, inputs, "ct")
            unknown, dropped = unknown + u, dropped + d
            _write(wd, "dt.ct", _files.format_dt_ct(ct, ids, inputs.codes))
            have_ct = len(ct["weight"]) > 0
        if cross_dt is not None:
            cc, u, d = differential_time_columns(cross_dt, inputs, "cc")
            unknown, dropped = unknown + u, dropped + d
            _write(wd, "dt.cc", _files.format_dt_cc(cc, ids, inputs.codes))
            have_cc = len(cc["weight"]) > 0
        warn(
            DataDroppedWarning,
            "differential time(s) of unknown (or skipped) events or stations dropped",
            unknown,
            count=dropped,
        )
        if not (have_ct or have_cc):
            raise ValueError("no differential time data to relocate with")
        data = {(True, False): "ct", (False, True): "cc", (True, True): "both"}[
            (have_ct, have_cc)
        ]
        top, vp, vs = model_columns(velocity_model)
        files = {
            "dt_cc": "dt.cc" if have_cc else None,
            "dt_ct": "dt.ct" if have_ct else None,
            "events": "event.dat",
            "stations": "station.dat",
            "loc": "hypoDD.loc",
            "reloc": "hypoDD.reloc",
            "sta": "hypoDD.sta",
            "res": "hypoDD.res",
            "src": "hypoDD.src",
        }
        _write(
            wd,
            "hypoDD.inp",
            _files.format_hypodd_inp(
                files,
                top,
                vp,
                vs,
                data=data,
                max_distance=max_distance,
                min_obs_cc=min_obs_cc,
                min_obs_ct=min_obs_ct if have_ct else 0,
                solver=solver,
                iterations=None
                if iterations is None
                else np.asarray(iterations, dtype=np.float64),
                remove_airquakes=remove_airquakes,
            ),
        )
        proc = run_program("hypoDD", ["hypoDD.inp"], cwd=wd, timeout=timeout)
        out = os.path.join(wd, "hypoDD.reloc")
        if not os.path.exists(out):
            raise ProgramError("hypoDD", proc.returncode, proc.stdout, proc.stderr)
        reloc = io.read_reloc(out)
    by_number = {v: k for k, v in numbers.items()}
    add_origins(catalog, _origin_frame(by_number, inputs, reloc, solver == "svd"))
    return catalog


def _origin_frame(
    by_number: dict[int, str], inputs: Inputs, reloc: pd.DataFrame, errors: bool
) -> pd.DataFrame:
    """The relocated events of hypoDD.reloc (event ids by event number) as
    a :func:`aseis.hypodd.relocate_df` table (errors only from SVD)."""
    reloc = reloc[reloc["id"].isin(list(by_number))]
    ex = reloc["x_error"].to_numpy(np.float64) if errors else np.nan
    ey = reloc["y_error"].to_numpy(np.float64) if errors else np.nan
    ez = reloc["z_error"].to_numpy(np.float64) if errors else np.nan
    ex, ey, ez = (np.broadcast_to(v, len(reloc)) for v in (ex, ey, ez))

    def rms(name):
        v = reloc[name].to_numpy(np.float64)
        return np.where(v >= 0, v, np.nan)

    return pd.DataFrame(
        {
            "event_id": np.array(
                [by_number[i] for i in reloc["id"]], dtype=object
            ).astype(str),
            "time": pd.to_datetime(
                np.round(reloc["time"].to_numpy() * 1e9).astype(np.int64), unit="ns"
            ),
            "latitude": reloc["latitude"].to_numpy(),
            "longitude": reloc["longitude"].to_numpy(),
            "depth": (reloc["depth"].to_numpy() + inputs.datum) * 1000.0,
            "horizontal_uncertainty": np.fmax(ex, ey),
            "min_horizontal_uncertainty": np.fmin(ex, ey),
            "max_horizontal_uncertainty": np.fmax(ex, ey),
            "azimuth_max_horizontal_uncertainty": np.where(ex >= ey, 90.0, 0.0),
            "vertical_uncertainty": ez,
            "time_uncertainty": np.nan,
            "relocated": True,
            "status": 0,
            "reason": "",
            "cluster": reloc["cluster"].to_numpy(),
            **{
                k: reloc[k].to_numpy() for k in ("n_cc_p", "n_cc_s", "n_ct_p", "n_ct_s")
            },
            "rms_cc": rms("rms_cc"),
            "rms_ct": rms("rms_ct"),
        }
    )
