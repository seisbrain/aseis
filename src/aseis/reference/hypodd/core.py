"""Double-difference relocation with HypoDD (Waldhauser)."""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
from obspy import Catalog, UTCDateTime
from obspy.core.event import OriginUncertainty, QuantityError

from aseis.core.events import attach_origin, make_origin, pick_table, reference_origin
from aseis.core.programs import ProgramError, run_program
from aseis.core.relative import check_differential_times, event_numbers, station_codes
from aseis.core.stations import StationLookup, StationsLike, station_table
from aseis.core.velocity import VelocityModel
from aseis.core.workdir import working_directory

PROGRAM = "hypodd"

#: Default MAXEVE0 of the aseis HypoDD build: the most events the SVD solver
#: accepts.
MAX_SVD_EVENTS = 215

RELOC_COLUMNS = [
    "id",
    "latitude",
    "longitude",
    "depth",
    "x",
    "y",
    "z",
    "ex",
    "ey",
    "ez",
    "year",
    "month",
    "day",
    "hour",
    "minute",
    "second",
    "magnitude",
    "n_cc_p",
    "n_cc_s",
    "n_ct_p",
    "n_ct_s",
    "rms_cc",
    "rms_ct",
    "cluster",
]

#: Iteration sets (NITER WTCCP WTCCS WRCC WDCC WTCTP WTCTS WRCT WDCT DAMP)
#: used when only catalog, only cross-correlation, or both data are given.
#: Adapted from the HypoDD examples.
ITERATIONS_CT = (
    (4, -9, -9, -9, -9, 1.0, 0.5, -9, -9, 70),
    (4, -9, -9, -9, -9, 1.0, 0.5, 6, -9, 70),
    (4, -9, -9, -9, -9, 1.0, 0.5, 4, -9, 70),
)
ITERATIONS_CC = (
    (4, 1.0, 0.5, -9, -9, -9, -9, -9, -9, 70),
    (4, 1.0, 0.5, 6, -9, -9, -9, -9, -9, 70),
    (4, 1.0, 0.5, 4, -9, -9, -9, -9, -9, 70),
)
ITERATIONS_CTCC = (
    (4, 0.01, 0.005, -9, -9, 1.0, 0.5, -9, -9, 70),
    (4, 0.01, 0.005, -9, -9, 1.0, 0.5, 6, -9, 70),
    (4, 1.0, 0.5, 6, -9, 0.01, 0.005, 6, -9, 70),
    (4, 1.0, 0.5, 4, -9, 0.01, 0.005, 4, -9, 70),
)


def read_reloc(path) -> pd.DataFrame:
    """Read a hypoDD.reloc file."""
    return pd.read_csv(path, sep=r"\s+", header=None, names=RELOC_COLUMNS)


def _event_line(origin, magnitude, number) -> str:
    t = origin.time
    hund = round(t.second * 100 + t.microsecond / 1e4)
    depth = (origin.depth or 0) / 1000
    return (
        f"{t.year:04d}{t.month:02d}{t.day:02d}  "
        f"{t.hour:02d}{t.minute:02d}{hund:04d}  "
        f"{origin.latitude:.6f} {origin.longitude:.6f} {depth:.3f} "
        f"{magnitude:.2f} 0.0 0.0 0.0 {number}"
    )


def _magnitude(event) -> float:
    mag = event.preferred_magnitude() or (
        event.magnitudes[0] if event.magnitudes else None
    )
    return mag.mag if mag is not None and mag.mag is not None else 0.0


def pick_weight(uncertainty: float, reference: float) -> float:
    """HypoDD a-priori weight of a pick: 1 up to ``reference`` s, then falling."""
    if uncertainty is None or not np.isfinite(uncertainty) or uncertainty <= 0:
        return 1.0
    return float(min(1.0, (reference / uncertainty) ** 2))


def write_inputs(
    workdir,
    catalog: Catalog,
    stations: StationsLike,
    differential_times: pd.DataFrame | None,
    use_catalog: bool,
    reference_uncertainty: float,
) -> tuple[dict[str, int], bool, bool]:
    """
    Write station.dat, event.dat and, as requested, phase.dat (for ph2dt)
    and dt.cc. Returns the event numbers by event id (as
    :func:`aseis.core.relative.event_numbers` gives them: ``x#2`` for a
    second event with id ``x``, a content id for an event without one) and
    whether catalog and cross-correlation data were written. Event ``i``
    (from 0) of the catalog is number ``i + 1``.
    """
    numbers = event_numbers(catalog)
    stas = station_table(stations)
    codes = station_codes(zip(stas["network"], stas["station"], strict=True), 7)
    with open(os.path.join(workdir, "station.dat"), "w") as fh:
        for row in stas.drop_duplicates(["network", "station"]).itertuples(index=False):
            code = codes[(row.network, row.station)]
            fh.write(f"{code} {row.latitude:.6f} {row.longitude:.6f}\n")

    origins = {}
    with open(os.path.join(workdir, "event.dat"), "w") as fh:
        for event, number in zip(catalog, numbers.values(), strict=True):
            origin = reference_origin(event)
            if origin is None or origin.latitude is None or origin.time is None:
                continue
            origins[number] = origin
            fh.write(_event_line(origin, _magnitude(event), number) + "\n")

    have_ct = False
    if use_catalog:
        picks = pick_table(catalog)
        lookup = StationLookup(stations)
        lines = []
        for index, (event, number) in enumerate(
            zip(catalog, numbers.values(), strict=True)
        ):
            if number not in origins:
                continue
            origin = origins[number]
            t = origin.time
            sec = t.second + t.microsecond / 1e6
            lines.append(
                f"# {t.year} {t.month} {t.day} {t.hour} {t.minute} {sec:.3f} "
                f"{origin.latitude:.6f} {origin.longitude:.6f} "
                f"{(origin.depth or 0) / 1000:.3f} {_magnitude(event):.2f} "
                f"0.0 0.0 0.0 {number}"
            )
            seen = set()
            for row in picks[picks["event_index"] == index].itertuples(index=False):
                key = (row.network, row.station)
                if key not in codes or (key, row.phase) in seen:
                    continue
                if (
                    lookup.get(row.network, row.station, row.location, row.channel)
                    is None
                ):
                    continue
                seen.add((key, row.phase))
                weight = pick_weight(row.uncertainty, reference_uncertainty)
                lines.append(
                    f"{codes[key]} {row.time - t:.4f} {weight:.3f} {row.phase}"
                )
                have_ct = True
        with open(os.path.join(workdir, "phase.dat"), "w") as fh:
            fh.write("\n".join(lines) + "\n")

    have_cc = False
    with open(os.path.join(workdir, "dt.cc"), "w") as fh:
        if differential_times is not None:
            dt = check_differential_times(differential_times)
            known = [
                (n, s) in codes
                for n, s in zip(dt["network"], dt["station"], strict=True)
            ]
            if not all(known):
                warnings.warn(
                    f"{len(known) - sum(known)} differential time(s) at stations "
                    "without coordinates are dropped.",
                    stacklevel=3,
                )
            dt = dt[known]
            dt = dt[dt["event_id_1"].isin(numbers) & dt["event_id_2"].isin(numbers)]
            for (e1, e2), group in dt.groupby(["event_id_1", "event_id_2"], sort=False):
                fh.write(f"# {numbers[e1]} {numbers[e2]} 0.0\n")
                for row in group.itertuples(index=False):
                    fh.write(
                        f"{codes[(row.network, row.station)]} {row.dt:.5f} "
                        f"{row.weight:.4f} {row.phase}\n"
                    )
                    have_cc = True
    return numbers, have_ct, have_cc


def ph2dt_input(
    *,
    min_weight: float,
    max_distance: float,
    max_separation: float,
    max_neighbors: int,
    min_links: int,
    min_observations: int,
    max_observations: int,
) -> str:
    """Return the ph2dt control file."""
    return (
        "* ph2dt.inp written by aseis\n"
        "station.dat\n"
        "phase.dat\n"
        "* MINWGHT MAXDIST MAXSEP MAXNGH MINLNK MINOBS MAXOBS\n"
        f"{min_weight} {max_distance} {max_separation} {max_neighbors} "
        f"{min_links} {min_observations} {max_observations}\n"
    )


def hypodd_input(
    model: VelocityModel,
    *,
    have_cc: bool,
    have_ct: bool,
    max_distance: float,
    min_obs_cc: int,
    min_obs_ct: int,
    solver: str,
    iterations: Sequence[Sequence[float]],
    remove_airquakes: bool,
) -> str:
    """Return a hypoDD.inp (version 2 format) control file."""
    idat = {(True, False): 1, (False, True): 2, (True, True): 3}[(have_cc, have_ct)]
    isolv = {"svd": 1, "lsqr": 2}[solver]
    tops = model.depth - model.depth[0]
    lines = [
        "hypoDD_2",
        "dt.cc",
        "dt.ct" if have_ct else "",
        "event.dat",
        "station.dat",
        "hypoDD.loc",
        "hypoDD.reloc",
        "hypoDD.sta",
        "hypoDD.res",
        "hypoDD.src",
        f"{idat} 3 {max_distance}",
        f"{min_obs_cc} {min_obs_ct} -999 -999 -999",
        f"2 {isolv} {1 if remove_airquakes else 0} {len(iterations)}",
        *(" ".join(str(v) for v in it) for it in iterations),
        "1",
        " ".join(f"{d:.4f}" for d in tops) + " -9",
        " ".join(f"{v:.4f}" for v in model.vp) + " -9",
        " ".join(f"{r:.4f}" for r in model.vp_vs) + " -9",
        "0",
    ]
    # Empty file names would be skipped as blank; HypoDD treats a name of
    # length < 2 as "not given".
    return "\n".join(line if line else "-" for line in lines) + "\n"


def relocate(
    catalog: Catalog,
    stations: StationsLike,
    velocity_model: VelocityModel,
    *,
    differential_times: pd.DataFrame | None = None,
    use_catalog: bool = True,
    max_distance: float = 200.0,
    max_separation: float = 10.0,
    max_neighbors: int = 10,
    min_links: int = 8,
    min_observations: int = 8,
    max_observations: int = 50,
    min_obs_cc: int = 0,
    min_obs_ct: int = 8,
    reference_uncertainty: float = 0.05,
    solver: str | None = None,
    iterations: Sequence[Sequence[float]] | None = None,
    remove_airquakes: bool = True,
    workdir: str | os.PathLike | None = None,
    timeout: float | None = None,
) -> Catalog:
    """
    Relocate a catalog with HypoDD.

    Catalog differential times are made by ph2dt from the picks of the
    catalog (unless ``use_catalog`` is False); waveform cross-correlation
    differential times can be added with ``differential_times``.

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
    differential_times
        Optional cross-correlation differential times, with columns
        event_id_1, event_id_2 (event resource ids), network, station,
        phase, dt (travel time 1 minus 2, s) and weight.
    use_catalog
        Make catalog differential times from picks with ph2dt.
    max_distance, max_separation, max_neighbors, min_links,
    min_observations, max_observations
        ph2dt MAXDIST, MAXSEP, MAXNGH, MINLNK, MINOBS and MAXOBS. The
        station distance also sets the hypoDD MAXDIST.
    min_obs_cc, min_obs_ct
        hypoDD OBSCC and OBSCT: the observations per pair needed to link
        events into clusters.
    reference_uncertainty
        Pick uncertainty (s) up to which picks get full a-priori weight.
    solver
        "svd" or "lsqr"; by default SVD up to 215 events and LSQR above.
    iterations
        Iteration sets ``(NITER, WTCCP, WTCCS, WRCC, WDCC, WTCTP, WTCTS,
        WRCT, WDCT, DAMP)``; defaults depend on the data used.
    remove_airquakes
        Remove events relocated above the surface (IAQ).
    workdir
        Directory in which to keep the run files; a temporary one is used
        and deleted when None.
    timeout
        Seconds after which each program run is aborted.

    Returns
    -------
    A copy of the catalog in which every relocated event has a new
    preferred origin; events HypoDD could not relocate are unchanged.
    """
    if differential_times is None and not use_catalog:
        raise ValueError("give differential_times or use catalog picks")
    if solver is None:
        solver = "svd" if len(catalog) <= MAX_SVD_EVENTS else "lsqr"
    if solver not in ("svd", "lsqr"):
        raise ValueError("solver must be 'svd' or 'lsqr'")
    catalog = catalog.copy()
    with working_directory(workdir) as wd:
        _, have_ct, have_cc = write_inputs(
            wd,
            catalog,
            stations,
            differential_times,
            use_catalog,
            reference_uncertainty,
        )
        if have_ct:
            with open(os.path.join(wd, "ph2dt.inp"), "w") as fh:
                fh.write(
                    ph2dt_input(
                        min_weight=0,
                        max_distance=max_distance,
                        max_separation=max_separation,
                        max_neighbors=max_neighbors,
                        min_links=min_links,
                        min_observations=min_observations,
                        max_observations=max_observations,
                    )
                )
            run_program("ph2dt", ["ph2dt.inp"], cwd=wd, timeout=timeout)
        if not (have_ct or have_cc):
            raise ValueError("no differential time data to relocate with")
        if iterations is None:
            iterations = {
                (True, False): ITERATIONS_CC,
                (False, True): ITERATIONS_CT,
                (True, True): ITERATIONS_CTCC,
            }[(have_cc, have_ct)]
        with open(os.path.join(wd, "hypoDD.inp"), "w") as fh:
            fh.write(
                hypodd_input(
                    velocity_model,
                    have_cc=have_cc,
                    have_ct=have_ct,
                    max_distance=max_distance,
                    min_obs_cc=min_obs_cc,
                    min_obs_ct=min_obs_ct if have_ct else 0,
                    solver=solver,
                    iterations=iterations,
                    remove_airquakes=remove_airquakes,
                )
            )
        proc = run_program("hypoDD", ["hypoDD.inp"], cwd=wd, timeout=timeout)
        out = os.path.join(wd, "hypoDD.reloc")
        if not os.path.exists(out):
            raise ProgramError("hypoDD", proc.returncode, proc.stdout, proc.stderr)
        result = (
            read_reloc(out)
            if os.path.getsize(out)
            else pd.DataFrame(columns=RELOC_COLUMNS)
        )
    _add_origins(catalog, result, solver)
    return catalog


def _add_origins(catalog: Catalog, result: pd.DataFrame, solver: str) -> None:
    for row in result.itertuples(index=False):
        if not 1 <= row.id <= len(catalog):
            continue
        time = UTCDateTime(
            int(row.year), int(row.month), int(row.day), int(row.hour), int(row.minute)
        ) + float(row.second)
        origin = make_origin(
            PROGRAM,
            time=time,
            latitude=float(row.latitude),
            longitude=float(row.longitude),
            depth_km=float(row.depth),
            comments=[
                f"HypoDD cluster {row.cluster}; {row.n_cc_p} P and {row.n_cc_s} S "
                f"cross-correlation, {row.n_ct_p} P and {row.n_ct_s} S catalog "
                f"differential times; rms cc {row.rms_cc:.3f} s, rms ct "
                f"{row.rms_ct:.3f} s"
            ],
            depth_type="from location",
        )
        if solver == "svd":
            # SVD errors are relative location errors (m) along east, north
            # and depth.
            origin.origin_uncertainty = OriginUncertainty(
                min_horizontal_uncertainty=float(min(row.ex, row.ey)),
                max_horizontal_uncertainty=float(max(row.ex, row.ey)),
                azimuth_max_horizontal_uncertainty=90.0 if row.ex >= row.ey else 0.0,
                preferred_description="uncertainty ellipse",
            )
            origin.depth_errors = QuantityError(uncertainty=float(row.ez))
        attach_origin(catalog[row.id - 1], origin)
