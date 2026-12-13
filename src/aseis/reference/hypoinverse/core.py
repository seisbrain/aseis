"""Locate earthquakes with Hypoinverse (hyp2000)."""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Sequence

from obspy import Catalog
from obspy.core.event import OriginUncertainty, QuantityError
from obspy.geodetics import kilometers2degrees

from aseis.core.events import (
    attach_origin,
    make_arrival,
    make_origin,
    origin_quality,
    pick_table,
    reference_origin,
)
from aseis.core.programs import ProgramError, run_program
from aseis.core.stations import StationLookup, StationsLike
from aseis.core.velocity import VelocityModel
from aseis.core.workdir import working_directory
from aseis.reference.hypoinverse.formats import (
    PhaseLine,
    read_archive,
    station_line,
    summary_header,
    terminator_line,
    weight_code,
    write_crh,
)

PROGRAM = "hypoinverse"

_ONSET = {"impulsive": "I", "emergent": "E"}
_POLARITY = {"positive": "U", "negative": "D"}


def write_inputs(
    workdir,
    catalog: Catalog,
    stations: StationsLike,
    velocity_model: VelocityModel,
    *,
    weight_thresholds: Sequence[float],
    use_catalog_trial: bool,
    fix_depth: bool,
    trial_depth: float,
) -> dict:
    """
    Write the station, crust and phase files for a run into ``workdir``.

    Event numbers (the Hypoinverse event IDs) are catalog positions plus 1.
    Returns a mapping from (event number, network, station, location,
    channel, phase) to pick ids.
    """
    lookup = StationLookup(stations)
    picks = pick_table(catalog)
    write_crh(os.path.join(workdir, "aseis_p.crh"), velocity_model, "P")
    write_crh(os.path.join(workdir, "aseis_s.crh"), velocity_model, "S")

    station_lines = {}
    phase_text = []
    pick_ids = {}
    missing = set()
    for index, event in enumerate(catalog):
        event_number = index + 1
        ev_picks = picks[picks["event_index"] == index]
        lines: dict[tuple, PhaseLine] = {}
        for row in ev_picks.itertuples(index=False):
            key = (row.network, row.station, row.location, row.channel)
            coords = lookup.get(*key)
            if coords is None:
                missing.add(".".join(key))
                continue
            station_lines[key] = station_line(
                row.station,
                row.network,
                row.channel,
                row.location,
                coords.latitude,
                coords.longitude,
                coords.elevation,
            )
            pkey = (event_number, *key, row.phase)
            if pkey in pick_ids:
                warnings.warn(
                    f"Event {event_number}: more than one {row.phase} pick on "
                    f"{'.'.join(key)}; using the first.",
                    stacklevel=3,
                )
                continue
            pick_ids[pkey] = row.pick_id
            line = lines.setdefault(
                key, PhaseLine(row.station, row.network, row.channel, row.location)
            )
            code = weight_code(row.uncertainty, weight_thresholds)
            onset = _ONSET.get(row.onset, " ")
            if row.phase == "P":
                line.p_time, line.p_onset, line.p_weight = row.time, onset, code
                line.p_polarity = _POLARITY.get(row.polarity, " ")
            else:
                line.s_time, line.s_onset, line.s_weight = row.time, onset, code
        if not lines:
            continue
        # S times share the base minute of P on the same line; split lines
        # whose S is too late for the 5-column seconds field.
        out_lines = []
        for line in lines.values():
            if line.p_time is not None and line.s_time is not None:
                base_min = (
                    line.p_time - line.p_time.second - line.p_time.microsecond / 1e6
                )
                if line.s_time - base_min >= 999.99:
                    s_only = PhaseLine(
                        line.station,
                        line.network,
                        line.channel,
                        line.location,
                        s_time=line.s_time,
                        s_onset=line.s_onset,
                        s_weight=line.s_weight,
                    )
                    line.s_time = None
                    out_lines.append(s_only)
            out_lines.append(line)
        origin = reference_origin(event)
        first = min(
            t for ln in out_lines for t in (ln.p_time, ln.s_time) if t is not None
        )
        if use_catalog_trial and origin is not None and origin.latitude is not None:
            depth = (origin.depth or trial_depth * 1000.0) / 1000.0
            header = summary_header(
                origin.time or first,
                origin.latitude,
                origin.longitude,
                max(depth, 0.0),
                event_number,
            )
        else:
            header = summary_header(first, 0.0, 0.0, 0.0, event_number)
        phase_text.append(header)
        phase_text.extend(ln.format() for ln in out_lines)
        phase_text.append(terminator_line(event_number, "-" if fix_depth else " "))
    if missing:
        warnings.warn(
            f"No coordinates for {len(missing)} channel(s), their picks are "
            f"skipped: {sorted(missing)[:10]}",
            stacklevel=3,
        )
    with open(os.path.join(workdir, "aseis.sta"), "w") as fh:
        fh.write("\n".join(station_lines.values()) + "\n")
    with open(os.path.join(workdir, "aseis.phs"), "w") as fh:
        fh.write("\n".join(phase_text) + "\n")
    return pick_ids


def command_file(
    *,
    trial_depth: float,
    fix_depth: bool,
    use_catalog_trial: bool,
    min_stations: int,
    reading_error: float,
    commands: Sequence[str] = (),
) -> str:
    """Return the Hypoinverse command (.hyp) file for a location run."""
    terminator = 3 if use_catalog_trial else 1
    lines = [
        "200 T 1900 0",
        "LET 5 2 3 2 2",
        f"H71 1 {terminator} 3",
        "STA 'aseis.sta'",
        "CRH 1 'aseis_p.crh'",
        "CRH 2 'aseis_s.crh'",
        "SAL 1 2",
        f"ZTR {trial_depth:.2f} {'T' if fix_depth else 'F'}",
        f"MIN {min_stations}",
        f"ERR {reading_error:.3f}",
        "ERF T",
        "REP F F",
        "TOP F",
        "LST 0 0 0",
        "KPR 2",
        "COP 3",
        "CAR 1",
        "PHS 'aseis.phs'",
        "PRT 'aseis.prt'",
        "SUM 'aseis.sum'",
        "ARC 'aseis.arc'",
        *commands,
    ]
    return "\n".join(lines) + "\n"


def locate(
    catalog: Catalog,
    stations: StationsLike,
    velocity_model: VelocityModel,
    *,
    trial_depth: float = 5.0,
    fix_depth: bool = False,
    use_catalog_trial: bool = True,
    min_stations: int = 4,
    reading_error: float = 0.10,
    weight_thresholds: Sequence[float] = (0.05, 0.1, 0.2, 0.4),
    commands: Sequence[str] = (),
    workdir: str | os.PathLike | None = None,
    timeout: float | None = None,
) -> Catalog:
    """
    Locate the events of a catalog with Hypoinverse.

    Parameters
    ----------
    catalog
        Events with P and S picks. The preferred origin, if any, is used as
        the trial hypocenter (see ``use_catalog_trial``).
    stations
        Inventory or DataFrame with the coordinates of the picked channels.
    velocity_model
        Layered model. Its top is taken as the station datum: Hypoinverse
        homogeneous-layer (CRH) models place stations on the model surface,
        and S travel times use the model's S velocities.
    trial_depth
        Trial depth in km below the model top, used when the catalog has no
        origin (or ``use_catalog_trial`` is False), and the fixed depth with
        ``fix_depth``.
    fix_depth
        Hold the depth fixed (at the trial depth).
    use_catalog_trial
        Start from each event's preferred origin; otherwise Hypoinverse
        starts below the earliest station.
    min_stations
        Minimum number of stations for a location (MIN command).
    reading_error
        Assumed reading and timing error in s (ERR command).
    weight_thresholds
        Pick uncertainties (s) at or below which weight codes 0, 1, 2 and 3
        are assigned; larger uncertainties get code 4 (unused). Picks
        without uncertainty get full weight.
    commands
        Extra Hypoinverse commands (e.g. ``["DIS 4 50 1 3"]``) appended to the
        command file before locating.
    workdir
        Directory in which to keep the run files; a temporary one is used
        and deleted when None.
    timeout
        Seconds after which the run is aborted.

    Returns
    -------
    A copy of the catalog in which every located event has a new preferred
    origin with arrivals linked to the picks. Events Hypoinverse could not
    locate are unchanged.
    """
    catalog = catalog.copy()
    with working_directory(workdir) as wd:
        pick_ids = write_inputs(
            wd,
            catalog,
            stations,
            velocity_model,
            weight_thresholds=weight_thresholds,
            use_catalog_trial=use_catalog_trial,
            fix_depth=fix_depth,
            trial_depth=trial_depth,
        )
        with open(os.path.join(wd, "aseis.hyp"), "w") as fh:
            fh.write(
                command_file(
                    trial_depth=trial_depth,
                    fix_depth=fix_depth,
                    use_catalog_trial=use_catalog_trial,
                    min_stations=min_stations,
                    reading_error=reading_error,
                    commands=commands,
                )
            )
        proc = run_program(
            "hyp2000", cwd=wd, stdin="@aseis.hyp\nLOC\nSTO\n", timeout=timeout
        )
        arc = os.path.join(wd, "aseis.arc")
        if not os.path.exists(arc):
            raise ProgramError("hyp2000", proc.returncode, proc.stdout, proc.stderr)
        results = read_archive(arc)
    _add_origins(catalog, results, pick_ids)
    return catalog


def _add_origins(catalog: Catalog, results, pick_ids: dict) -> None:
    pick_stations = {
        str(p.resource_id): (p.waveform_id.network_code, p.waveform_id.station_code)
        for ev in catalog
        for p in ev.picks
        if p.waveform_id is not None
    }
    for res in results:
        if res.event_id is None or not 1 <= res.event_id <= len(catalog):
            continue
        event = catalog[res.event_id - 1]
        comments = [
            f"Hypoinverse model depth {res.depth_km:.2f} km, depth datum "
            f"{res.datum_m:.0f} m",
            "Hypoinverse principal errors (azimuth, dip, size km): "
            + "; ".join(f"{a:.0f} {d:.0f} {s:.2f}" for a, d, s in res.principal_errors),
        ]
        if res.fix_flag:
            comments.append(f"Hypoinverse remark: {res.fix_flag}")
        origin = make_origin(
            PROGRAM,
            time=res.time,
            latitude=res.latitude,
            longitude=res.longitude,
            depth_km=res.depth,
            comments=comments,
            depth_type="from location",
        )
        if not math.isnan(res.erz):
            origin.depth_errors = QuantityError(uncertainty=res.erz * 1000.0)
        if not math.isnan(res.erh):
            origin.origin_uncertainty = OriginUncertainty(
                horizontal_uncertainty=res.erh * 1000.0,
                preferred_description="horizontal uncertainty",
            )
        for ph in res.phases:
            key = (
                ph.network,
                ph.station,
                "" if ph.location == "--" else ph.location,
                ph.channel,
            )
            for phase, time, resid, weight in (
                ("P", ph.p_time, ph.p_residual, ph.p_weight),
                ("S", ph.s_time, ph.s_residual, ph.s_weight),
            ):
                pick_id = pick_ids.get((res.event_id, *key, phase))
                if time is None or pick_id is None:
                    continue
                origin.arrivals.append(
                    make_arrival(
                        PROGRAM,
                        pick_id,
                        phase,
                        time_residual=None if abs(resid) >= 9.99 else resid,
                        time_weight=weight,
                        distance=kilometers2degrees(ph.distance_km),
                        azimuth=ph.azimuth,
                        takeoff_angle=ph.takeoff,
                    )
                )
        origin.quality = origin_quality(
            origin,
            pick_stations,
            standard_error=res.rms,
            azimuthal_gap=res.gap,
            minimum_distance=kilometers2degrees(res.min_distance_km),
        )
        attach_origin(event, origin)
