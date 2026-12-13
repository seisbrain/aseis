"""Relative relocation of earthquake clusters with GrowClust."""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Mapping

import pandas as pd
from obspy import Catalog, UTCDateTime
from obspy.core.event import OriginUncertainty, QuantityError

from aseis.core.events import attach_origin, make_origin, reference_origin
from aseis.core.programs import ProgramError, run_program
from aseis.core.relative import (
    check_differential_times,
    event_numbers,
    growclust_rxcor,
    max_station_distance,
    station_codes,
)
from aseis.core.stations import StationsLike, station_table
from aseis.core.velocity import VelocityModel
from aseis.core.workdir import working_directory

PROGRAM = "growclust"

#: Limits compiled into growclust (vendor/growclust/SRC).
MAX_DEPTH_NODES = 201
MAX_DISTANCE_NODES = 501
MAX_BOOTSTRAP = 100

CATALOG_COLUMNS = [
    "year",
    "month",
    "day",
    "hour",
    "minute",
    "second",
    "evid",
    "latitude",
    "longitude",
    "depth",
    "magnitude",
    "qid",
    "cluster",
    "n_branch",
    "n_pairs",
    "n_diff_p",
    "n_diff_s",
    "rms_p",
    "rms_s",
    "eh",
    "ez",
    "et",
    "latitude_cat",
    "longitude_cat",
    "depth_cat",
]


def read_catalog(path) -> pd.DataFrame:
    """Read a GrowClust relocated catalog (out.growclust_cat) file."""
    df = pd.read_csv(path, sep=r"\s+", header=None, names=CATALOG_COLUMNS)
    return df


def _magnitude(event) -> float:
    mag = event.preferred_magnitude() or (
        event.magnitudes[0] if event.magnitudes else None
    )
    return mag.mag if mag is not None and mag.mag is not None else 0.0


def write_inputs(
    workdir,
    catalog: Catalog,
    stations: StationsLike,
    differential_times: pd.DataFrame,
    velocity_model: VelocityModel,
) -> tuple[dict[str, int], float, float]:
    """
    Write the event list, station list, cross-correlation data and velocity
    model. Returns the event numbers by event id (as
    :func:`aseis.core.relative.event_numbers` gives them), and the maximum
    event depth and station distance (km) used to size the travel-time
    tables.
    """
    numbers = event_numbers(catalog)
    dt = check_differential_times(differential_times, reads_cc=True)
    stas = station_table(stations)
    used = set(zip(dt["network"], dt["station"], strict=True))
    stas = stas[
        [(n, s) in used for n, s in zip(stas["network"], stas["station"], strict=True)]
    ]
    missing = used - set(zip(stas["network"], stas["station"], strict=True))
    if missing:
        warnings.warn(
            f"No coordinates for {len(missing)} station(s); their differential "
            f"times are dropped: {sorted(missing)[:10]}",
            stacklevel=3,
        )
        keep = [
            (n, s) not in missing
            for n, s in zip(dt["network"], dt["station"], strict=True)
        ]
        dt = dt[keep]
    codes = station_codes(zip(stas["network"], stas["station"], strict=True), 5)

    depths = []
    with open(os.path.join(workdir, "evlist.txt"), "w") as fh:
        for event, number in zip(catalog, numbers.values(), strict=True):
            origin = reference_origin(event)
            if origin is None or origin.latitude is None or origin.time is None:
                continue
            t = origin.time
            depth = (origin.depth or 0.0) / 1000.0
            depths.append(depth)
            sec = t.second + t.microsecond / 1e6
            fh.write(
                f"{t.year} {t.month} {t.day} {t.hour} {t.minute} {sec:.4f} "
                f"{origin.latitude:.6f} {origin.longitude:.6f} {depth:.4f} "
                f"{_magnitude(event):.2f} 0.0 0.0 0.0 "
                f"{number}\n"
            )
    coords = {}
    with open(os.path.join(workdir, "stlist.txt"), "w") as fh:
        for row in stas.itertuples(index=False):
            code = codes[(row.network, row.station)]
            coords[code] = (row.latitude, row.longitude)
            fh.write(
                f"{code} {row.latitude:.6f} {row.longitude:.6f} {row.elevation:.1f}\n"
            )

    dt = dt[dt["event_id_1"].isin(numbers) & dt["event_id_2"].isin(numbers)]
    # GrowClust's rxcor (which min_cc selects on) is the correlation
    # coefficient: cc, or 1.0 where unknown (growclust_rxcor), never weight.
    dt = dt.assign(rxcor=growclust_rxcor(dt))
    with open(os.path.join(workdir, "xcordata.txt"), "w") as fh:
        for (e1, e2), group in dt.groupby(["event_id_1", "event_id_2"], sort=False):
            fh.write(f"# {numbers[e1]} {numbers[e2]} 0.0\n")
            for row in group.itertuples(index=False):
                fh.write(
                    f"{codes[(row.network, row.station)]} {row.dt:.5f} "
                    f"{row.rxcor:.4f} {row.phase}\n"
                )

    bottom = max(
        max(depths, default=10.0) * 2 + 20.0, float(velocity_model.depth[-1]) + 10.0
    )
    depth, vp = velocity_model.nodes(bottom, "P")
    _, vs = velocity_model.nodes(bottom, "S")
    with open(os.path.join(workdir, "vzmodel.txt"), "w") as fh:
        for d, p, s in zip(depth - velocity_model.depth[0], vp, vs, strict=True):
            fh.write(f"{d:.4f} {p:.4f} {s:.4f}\n")
    return numbers, max(depths, default=10.0), max_station_distance(catalog, coords)


def control_file(
    max_depth: float,
    max_distance: float,
    *,
    min_cc: float,
    max_station_distance_km: float,
    max_rms: float,
    min_pair_cc: float,
    min_cc_keep: float,
    min_good: int,
    p_only: bool,
    n_bootstrap: int,
    vp_vs: float,
    min_ray_parameter: float,
) -> str:
    """Return the GrowClust control (.inp) file."""
    dep1 = math.ceil(max_depth * 1.5 + 10.0)
    ddep = max(0.5, math.ceil(dep1 / (MAX_DEPTH_NODES - 1) * 10) / 10)
    del1 = math.ceil(max_distance + 20.0)
    ddel = max(1.0, math.ceil(del1 / (MAX_DISTANCE_NODES - 1) * 10) / 10)
    lines = [
        "* aseis GrowClust run",
        "1",
        "evlist.txt",
        "2",
        "stlist.txt",
        "1 12",
        "xcordata.txt",
        "vzmodel.txt",
        "vzfine.txt",
        "tt.pg",
        "tt.sg",
        f"{vp_vs} {min_ray_parameter}",
        f"0.0 {dep1} {ddep}",
        f"0.0 {del1} {ddel}",
        f"{min_cc} {max_station_distance_km} {max_rms}",
        f"{min_pair_cc} {min_cc_keep} {min_good} {1 if p_only else 0}",
        f"{n_bootstrap} 1",
        "out.growclust_cat",
        "out.growclust_clust",
        "out.growclust_log",
        "out.growclust_boot",
    ]
    return "\n".join(lines) + "\n"


def relocate(
    catalog: Catalog,
    stations: StationsLike,
    differential_times: pd.DataFrame,
    velocity_model: VelocityModel,
    *,
    min_cc: float = 0.6,
    max_station_distance_km: float = 80.0,
    max_rms: float = 0.2,
    min_pair_cc: float = 0.0,
    min_cc_keep: float = 0.0,
    min_good: int = 0,
    p_only: bool = False,
    n_bootstrap: int = 0,
    min_ray_parameter: float = 0.0,
    params: Mapping[str, float | int] | None = None,
    workdir: str | os.PathLike | None = None,
    timeout: float | None = None,
) -> Catalog:
    """
    Relocate a catalog with GrowClust (Trugman & Shearer, 2017).

    Parameters
    ----------
    catalog
        Events with reference (preferred) origins, the starting locations.
    stations
        Inventory or DataFrame with the station coordinates. Station
        elevations are used: event depths are taken relative to the mean
        station elevation during relocation, so the top of the velocity model
        is placed at that datum.
    differential_times
        Table with columns event_id_1, event_id_2 (event ids as
        :func:`aseis.core.relative.event_numbers` names them), network,
        station, phase (P/S), dt (travel time 1 minus travel time 2, s),
        weight, and optionally cc, the cross-correlation coefficient that
        GrowClust reads as rxcor (1.0 where missing or NaN). See
        :func:`aseis.core.relative.catalog_differential_times`.
    velocity_model
        Layered model used to compute travel-time tables.
    min_cc, max_station_distance_km, max_rms
        rmin, delmax and rmsmax of GrowClust: the correlation and station
        distance used for event-pair similarity, and the maximum RMS
        residual allowed for a cluster merge.
    min_pair_cc, min_cc_keep, min_good, p_only
        Data cutoffs (rpsavgmin, rmincut, ngoodmin, iponly).
    n_bootstrap
        Number of bootstrap resamples (at most 100) for location errors.
    min_ray_parameter
        Minimum P ray parameter (s/km) for the travel-time tables, to avoid
        predicting head waves (rayparam_min; negative selects 1/7.5).
    params
        Overrides of the GrowClust algorithm parameters compiled as defaults
        in grow_params.f90, e.g. ``{"distmax": 5.0, "hshiftmax": 1.0}``.
        Accepted names: distmax, distmax2, nclustshiftmin, hshiftmax,
        vshiftmax, rmedmax, boxwid, nit, irelonorm, tdifmax, iseed,
        samp_type.
    workdir
        Directory in which to keep the run files; a temporary one is used
        and deleted when None.
    timeout
        Seconds after which the run is aborted.

    Returns
    -------
    A copy of the catalog in which every relocated event (part of a
    cluster) has a new preferred origin. Cluster membership and residuals
    are stored in origin comments. Unrelocated events are unchanged.
    """
    if not 0 <= n_bootstrap <= MAX_BOOTSTRAP:
        raise ValueError(f"n_bootstrap must be between 0 and {MAX_BOOTSTRAP}")
    catalog = catalog.copy()
    with working_directory(workdir) as wd:
        _, max_depth, max_distance = write_inputs(
            wd, catalog, stations, differential_times, velocity_model
        )
        vp_vs = float(velocity_model.vp_vs.mean())
        with open(os.path.join(wd, "growclust.inp"), "w") as fh:
            fh.write(
                control_file(
                    max_depth,
                    max_distance,
                    min_cc=min_cc,
                    max_station_distance_km=max_station_distance_km,
                    max_rms=max_rms,
                    min_pair_cc=min_pair_cc,
                    min_cc_keep=min_cc_keep,
                    min_good=min_good,
                    p_only=p_only,
                    n_bootstrap=n_bootstrap,
                    vp_vs=vp_vs,
                    min_ray_parameter=min_ray_parameter,
                )
            )
        args = ["growclust.inp"]
        if params:
            with open(os.path.join(wd, "params.nml"), "w") as fh:
                fh.write("&growclust_params\n")
                for key, value in params.items():
                    fh.write(f"  {key} = {value}\n")
                fh.write("/\n")
            args.append("params.nml")
        proc = run_program("growclust", args, cwd=wd, timeout=timeout)
        out = os.path.join(wd, "out.growclust_cat")
        if not os.path.exists(out) or os.path.getsize(out) == 0:
            raise ProgramError("growclust", proc.returncode, proc.stdout, proc.stderr)
        result = read_catalog(out)
    _add_origins(catalog, result, n_bootstrap)
    return catalog


def _add_origins(catalog: Catalog, result: pd.DataFrame, n_bootstrap: int) -> None:
    for row in result.itertuples(index=False):
        if not 1 <= row.evid <= len(catalog):
            continue
        if row.n_branch <= 1:
            continue  # not relocated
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
                f"GrowClust cluster {row.cluster} with {row.n_branch} events; "
                f"{row.n_pairs} pairs, {row.n_diff_p} P and {row.n_diff_s} S "
                f"differential times; rms P {row.rms_p:.3f} s, rms S {row.rms_s:.3f} s"
            ],
            depth_type="from location",
        )
        if n_bootstrap > 0 and row.eh >= 0:
            origin.origin_uncertainty = OriginUncertainty(
                horizontal_uncertainty=float(row.eh) * 1000.0,
                preferred_description="horizontal uncertainty",
            )
            origin.depth_errors = QuantityError(uncertainty=float(row.ez) * 1000.0)
            origin.time_errors = QuantityError(uncertainty=float(row.et))
        attach_origin(catalog[row.evid - 1], origin)
