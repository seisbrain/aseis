"""Focal mechanisms from P polarities (and S/P ratios) with HASH."""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field

import pandas as pd
from obspy import Catalog
from obspy.core.event import (
    Comment,
    FocalMechanism,
    NodalPlane,
    NodalPlanes,
    ResourceIdentifier,
)
from obspy.geodetics import degrees2kilometers, gps2dist_azimuth
from obspy.imaging.beachball import aux_plane

from aseis.core.events import creation_info, new_id, pick_table, reference_origin
from aseis.core.programs import ProgramError, run_program
from aseis.core.stations import StationLookup, StationsLike
from aseis.core.velocity import VelocityModel
from aseis.core.workdir import working_directory

PROGRAM = "hash"

#: Limits compiled into hash_aseis (see vendor/hash/*.inc).
MAX_VELOCITY_MODELS = 10
MAX_TABLE_DEPTH_KM = 100.0
MAX_TRIALS = 500
MAX_OBSERVATIONS = 1000
MIN_GRID_ANGLE = 2.0


@dataclass
class Observation:
    """One polarity or S/P ratio observation written to HASH."""

    azimuth: float
    takeoff: float  # HASH convention: degrees from the upward vertical
    azimuth_sigma: float
    takeoff_sigma: float
    distance_km: float
    polarity: int  # +1, -1, or 0 for an S/P ratio
    quality: int  # 0 impulsive, 1 emergent
    log_sp: float = 0.0
    pick_id: str | None = None


@dataclass
class HashEvent:
    """The HASH input of one event."""

    index: int
    latitude: float
    longitude: float
    depth_km: float
    horizontal_error_km: float
    depth_error_km: float
    observations: list[Observation] = field(default_factory=list)


@dataclass
class Mechanism:
    """One HASH solution."""

    index: int
    solution: int
    n_solutions: int
    strike: float
    dip: float
    rake: float
    fault_plane_uncertainty: float
    aux_plane_uncertainty: float
    n_polarities: int
    n_sp_ratios: int
    misfit: float
    sp_misfit: float
    station_distribution_ratio: float
    probability: float
    azimuthal_gap: float
    takeoff_gap: float
    n_acceptable: int
    quality: str


def _velocity_file(path, model: VelocityModel) -> None:
    bottom = max(200.0, float(model.depth[-1]) + 100.0)
    depth, vel = model.nodes(bottom, "P")
    depth = depth - model.depth[0]
    with open(path, "w") as fh:
        for d, v in zip(depth, vel, strict=True):
            fh.write(f"{d:.4f} {v:.4f}\n")


def _sp_lookup(sp_ratios: pd.DataFrame | None) -> dict:
    if sp_ratios is None:
        return {}
    required = {"event_id", "network", "station", "sp_ratio"}
    missing = required - set(sp_ratios.columns)
    if missing:
        raise ValueError(f"sp_ratios is missing columns {sorted(missing)}")
    out: dict = {}
    for row in sp_ratios.itertuples(index=False):
        if row.sp_ratio is not None and row.sp_ratio > 0:
            out.setdefault(str(row.event_id), []).append(
                (row.network, row.station, float(row.sp_ratio))
            )
    return out


def build_events(
    catalog: Catalog,
    stations: StationsLike | None,
    use_tables: bool,
    *,
    sp_ratios: pd.DataFrame | None,
    azimuth_uncertainty: float,
    takeoff_uncertainty: float,
    depth_uncertainty: float,
) -> list[HashEvent]:
    """Collect the polarity (and S/P) observations of each event."""
    lookup = StationLookup(stations) if stations is not None else None
    picks = pick_table(catalog, phases=("P",))
    sp_by_event = _sp_lookup(sp_ratios)
    events = []
    for index, event in enumerate(catalog):
        origin = reference_origin(event)
        if origin is None or origin.latitude is None or origin.depth is None:
            continue
        depth_err = depth_uncertainty
        if origin.depth_errors and origin.depth_errors.uncertainty:
            depth_err = origin.depth_errors.uncertainty / 1000.0
        h_err = 0.0
        if (
            origin.origin_uncertainty
            and origin.origin_uncertainty.horizontal_uncertainty
        ):
            h_err = origin.origin_uncertainty.horizontal_uncertainty / 1000.0
        hev = HashEvent(
            index,
            origin.latitude,
            origin.longitude,
            origin.depth / 1000.0,
            h_err,
            depth_err,
        )
        arrivals = {str(a.pick_id): a for a in origin.arrivals if a.pick_id}
        geometry: dict[tuple[str, str], tuple[float, float, float]] = {}

        def ray(
            network,
            station,
            location="",
            channel="",
            pick_id=None,
            _o=origin,
            _arr=arrivals,
            _geo=geometry,
        ):
            """Return (azimuth, takeoff_hash, takeoff_sigma, distance) or None."""
            if use_tables:
                coords = lookup.get(network, station, location, channel)
                if coords is None:
                    return None
                dist_m, az, _ = gps2dist_azimuth(
                    _o.latitude, _o.longitude, coords.latitude, coords.longitude
                )
                return az, 0.0, 0.0, dist_m / 1000.0
            arr = _arr.get(pick_id) if pick_id else None
            if arr is None:
                return _geo.get((network, station))
            if arr.takeoff_angle is None or arr.azimuth is None:
                return None
            sigma = takeoff_uncertainty
            if arr.takeoff_angle_errors and arr.takeoff_angle_errors.uncertainty:
                sigma = arr.takeoff_angle_errors.uncertainty
            dist = degrees2kilometers(arr.distance) if arr.distance is not None else 0.0
            out = (arr.azimuth, 180.0 - arr.takeoff_angle, sigma, dist)
            _geo[(network, station)] = out
            return out

        for row in picks[picks["event_index"] == index].itertuples(index=False):
            pol = {"positive": 1, "negative": -1}.get(row.polarity)
            if pol is None:
                continue
            geo = ray(row.network, row.station, row.location, row.channel, row.pick_id)
            if geo is None:
                continue
            az, the, sthe, dist = geo
            hev.observations.append(
                Observation(
                    az,
                    the,
                    azimuth_uncertainty,
                    sthe,
                    dist,
                    pol,
                    0 if row.onset == "impulsive" else 1,
                    0.0,
                    row.pick_id,
                )
            )
        for network, station, ratio in sp_by_event.get(str(event.resource_id), []):
            geo = ray(network, station)
            if geo is None:
                continue
            az, the, sthe, dist = geo
            hev.observations.append(
                Observation(
                    az, the, azimuth_uncertainty, sthe, dist, 0, 0, math.log10(ratio)
                )
            )
        events.append(hev)
    return events


def write_input(path, events: Sequence[HashEvent]) -> None:
    """Write the aseis HASH driver input file."""
    with open(path, "w") as fh:
        for ev in events:
            fh.write(
                f"{ev.index + 1} {len(ev.observations)} {ev.latitude:.6f} "
                f"{ev.longitude:.6f} {ev.depth_km:.4f} {ev.horizontal_error_km:.4f} "
                f"{ev.depth_error_km:.4f}\n"
            )
            for ob in ev.observations:
                fh.write(
                    f"{ob.azimuth:.3f} {ob.takeoff:.3f} {ob.azimuth_sigma:.3f} "
                    f"{ob.takeoff_sigma:.3f} {ob.distance_km:.4f} {ob.polarity} "
                    f"{ob.quality} {ob.log_sp:.5f}\n"
                )


def read_output(path) -> tuple[list[Mechanism], pd.DataFrame, pd.DataFrame]:
    """Read the aseis HASH driver output: mechanisms, acceptable planes, rays."""
    mechs, planes, obs = [], [], []
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "MECH":
                v = parts[1:]
                mechs.append(
                    Mechanism(
                        index=int(v[0]) - 1,
                        solution=int(v[1]),
                        n_solutions=int(v[2]),
                        strike=float(v[3]),
                        dip=float(v[4]),
                        rake=float(v[5]),
                        fault_plane_uncertainty=float(v[6]),
                        aux_plane_uncertainty=float(v[7]),
                        n_polarities=int(v[8]),
                        n_sp_ratios=int(v[9]),
                        misfit=float(v[10]),
                        sp_misfit=float(v[11]),
                        station_distribution_ratio=float(v[12]),
                        probability=float(v[13]),
                        azimuthal_gap=float(v[14]),
                        takeoff_gap=float(v[15]),
                        n_acceptable=int(v[16]),
                        quality=v[17] if len(v) > 17 else "",
                    )
                )
            elif parts[0] == "PLANE":
                planes.append((int(parts[1]) - 1, *map(float, parts[2:5])))
            elif parts[0] == "OBS":
                obs.append(
                    (
                        int(parts[1]) - 1,
                        int(parts[2]) - 1,
                        float(parts[3]),
                        float(parts[4]),
                    )
                )
    planes_df = pd.DataFrame(planes, columns=["event_index", "strike", "dip", "rake"])
    obs_df = pd.DataFrame(
        obs, columns=["event_index", "observation", "azimuth", "takeoff_hash"]
    )
    return mechs, planes_df, obs_df


def focal_mechanisms(
    catalog: Catalog,
    stations: StationsLike | None = None,
    velocity_models: VelocityModel | Sequence[VelocityModel] | None = None,
    *,
    sp_ratios: pd.DataFrame | None = None,
    min_polarities: int = 8,
    max_azimuthal_gap: int = 90,
    max_takeoff_gap: int = 60,
    grid_angle: float = 5.0,
    trials: int = 30,
    max_acceptable: int = 500,
    bad_fraction: float = 0.1,
    max_distance: float = 120.0,
    cutoff_angle: float = 45.0,
    multiple_probability: float = 0.1,
    sp_noise: float = 0.3,
    azimuth_uncertainty: float = 5.0,
    takeoff_uncertainty: float = 10.0,
    depth_uncertainty: float = 1.0,
    workdir: str | os.PathLike | None = None,
    timeout: float | None = None,
) -> Catalog:
    """
    Compute focal mechanisms of a catalog with HASH (Hardebeck & Shearer).

    The P picks' polarities and onsets (impulsive picks are given more
    weight) of each event's preferred origin are used. Rays come from one of
    two sources:

    * ``velocity_models`` given: HASH computes takeoff angles in these 1D
      models (up to 10, cycled through the trials) while perturbing the
      source depth by its uncertainty, and azimuths and distances come from
      ``stations``. This is HASH's own approach (hash_driver2). Takeoff angle
      tables cover depths to 100 km and distances to 300 km.
    * otherwise: the azimuth, takeoff angle and distance of the origin's
      arrivals are used (as written by Hypoinverse or NonLinLoc), perturbed
      by ``azimuth_uncertainty`` and the arrival's takeoff angle uncertainty
      (``takeoff_uncertainty`` when missing) (hash_driver1).

    Parameters
    ----------
    sp_ratios
        Optional S/P amplitude ratios (linear, corrected for site effects)
        with columns event_id (resource id), network, station, sp_ratio. When
        given, mechanisms are found from polarities and ratios together
        (hash_driver3) and only impulsive polarities are used.
    min_polarities, max_azimuthal_gap, max_takeoff_gap
        Events with fewer observations or larger gaps (degrees) get no
        mechanism.
    grid_angle
        Grid spacing of the focal mechanism search (at least 2 degrees).
    trials
        Number of trials with perturbed rays (at most 500).
    max_acceptable
        Number of acceptable mechanisms kept per event.
    bad_fraction
        Assumed fraction of wrong polarities.
    max_distance
        Maximum source-station distance in km.
    cutoff_angle
        Angle (degrees) defining a "close" mechanism for the probability.
    multiple_probability
        Probability threshold for reporting multiple solutions.
    sp_noise
        Assumed noise of log10 S/P ratios.
    depth_uncertainty
        Source depth uncertainty (km) when the origin has none.

    Returns
    -------
    A copy of the catalog with HASH focal mechanisms added; the most likely
    solution of each event becomes its preferred focal mechanism. Quality
    (A-D), probability and plane uncertainties are stored in comments.
    """
    if grid_angle < MIN_GRID_ANGLE:
        raise ValueError(f"grid_angle must be at least {MIN_GRID_ANGLE}")
    if not 1 <= trials <= MAX_TRIALS:
        raise ValueError(f"trials must be between 1 and {MAX_TRIALS}")
    models: list[VelocityModel] = []
    if velocity_models is not None:
        models = (
            [velocity_models]
            if isinstance(velocity_models, VelocityModel)
            else list(velocity_models)
        )
        if not 1 <= len(models) <= MAX_VELOCITY_MODELS:
            raise ValueError(f"give 1 to {MAX_VELOCITY_MODELS} velocity models")
        if stations is None:
            raise ValueError("stations are needed when velocity_models are given")
    catalog = catalog.copy()
    events = build_events(
        catalog,
        stations,
        bool(models),
        sp_ratios=sp_ratios,
        azimuth_uncertainty=azimuth_uncertainty,
        takeoff_uncertainty=takeoff_uncertainty,
        depth_uncertainty=depth_uncertainty,
    )
    if models:
        deep = [ev for ev in events if ev.depth_km > MAX_TABLE_DEPTH_KM]
        if deep:
            warnings.warn(
                f"{len(deep)} event(s) deeper than {MAX_TABLE_DEPTH_KM} km are "
                "skipped (beyond the HASH takeoff angle tables).",
                stacklevel=2,
            )
        events = [ev for ev in events if ev.depth_km <= MAX_TABLE_DEPTH_KM]
    for ev in events:
        if len(ev.observations) > MAX_OBSERVATIONS:
            raise ValueError(
                f"event {ev.index} has more than {MAX_OBSERVATIONS} observations"
            )
    if not events:
        return catalog
    use_amp = sp_ratios is not None
    with working_directory(workdir) as wd:
        write_input(os.path.join(wd, "hash.inp"), events)
        control = [
            "hash.inp",
            "hash.out",
            f"{min_polarities} {max_azimuthal_gap} {max_takeoff_gap} {grid_angle} "
            f"{trials} {max_acceptable} {bad_fraction} {max_distance} "
            f"{cutoff_angle} {multiple_probability}",
            f"{int(use_amp)} {sp_noise}",
            f"{1 if models else 0}",
        ]
        if models:
            control.append(str(len(models)))
            for k, model in enumerate(models):
                name = f"vz{k + 1}.txt"
                _velocity_file(os.path.join(wd, name), model)
                control.append(name)
        proc = run_program(
            "hash_aseis", cwd=wd, stdin="\n".join(control) + "\n", timeout=timeout
        )
        out = os.path.join(wd, "hash.out")
        if not os.path.exists(out):
            raise ProgramError("hash_aseis", proc.returncode, proc.stdout, proc.stderr)
        mechs, _, _ = read_output(out)
    _add_mechanisms(catalog, mechs)
    return catalog


def _add_mechanisms(catalog: Catalog, mechs: list[Mechanism]) -> None:
    failed = []
    for mech in mechs:
        event = catalog[mech.index]
        if mech.quality in ("E", "F") or mech.strike >= 999:
            failed.append((mech.index, mech.quality))
            continue
        origin = reference_origin(event)
        s2, d2, r2 = aux_plane(mech.strike, mech.dip, mech.rake)
        text = (
            f"HASH quality {mech.quality}; probability {mech.probability:.2f}; "
            f"fault plane uncertainty {mech.fault_plane_uncertainty:.0f} deg; "
            f"auxiliary plane uncertainty {mech.aux_plane_uncertainty:.0f} deg; "
            f"takeoff gap {mech.takeoff_gap:.0f} deg; "
            f"acceptable mechanisms {mech.n_acceptable}; "
            f"solution {mech.solution} of {mech.n_solutions}"
        )
        if mech.n_sp_ratios:
            text += f"; S/P ratios {mech.n_sp_ratios}, misfit {mech.sp_misfit:.2f}"
        fm = FocalMechanism(
            resource_id=new_id(PROGRAM, "focal_mechanism"),
            triggering_origin_id=origin.resource_id if origin else None,
            nodal_planes=NodalPlanes(
                nodal_plane_1=NodalPlane(mech.strike, mech.dip, mech.rake),
                nodal_plane_2=NodalPlane(s2, d2, r2),
                preferred_plane=1,
            ),
            azimuthal_gap=mech.azimuthal_gap,
            station_polarity_count=mech.n_polarities,
            misfit=mech.misfit,
            station_distribution_ratio=mech.station_distribution_ratio,
            method_id=ResourceIdentifier("smi:local/aseis/method/hash"),
            creation_info=creation_info(PROGRAM),
            comments=[Comment(text=text)],
        )
        event.focal_mechanisms.append(fm)
        if mech.solution == 1:
            event.preferred_focal_mechanism_id = fm.resource_id
    if failed:
        warnings.warn(
            f"HASH found no mechanism for {len(failed)} event(s) (quality F: too "
            "few polarities, E: gaps too large): "
            + ", ".join(f"{i}:{q}" for i, q in failed[:20]),
            stacklevel=3,
        )
