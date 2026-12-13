"""Locate earthquakes with Hypoinverse (hyp2000)."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence

from obspy import Catalog, UTCDateTime

from aseis.core.programs import ProgramError, run_program
from aseis.core.stations import StationLookup, StationsLike
from aseis.core.velocity import VelocityModel
from aseis.core.workdir import working_directory
from aseis.hypoinverse import _catalog
from aseis.reference.hypoinverse.formats import (
    PhaseLine,
    read_archive,
    station_line,
    summary_header,
    terminator_line,
    write_crh,
)

_ONSET = {"impulsive": "I", "emergent": "E"}
_POLARITY = {"positive": "U", "negative": "D"}


def _given(x: float) -> float | None:
    return None if math.isnan(x) else x


def write_inputs(
    workdir,
    inputs: _catalog.Inputs,
    stations: StationsLike,
    velocity_model: VelocityModel,
    *,
    trials_on_terminator: bool,
    fix_depth: bool,
) -> dict:
    """
    Write the station, crust and phase files for a run into ``workdir``.

    Event numbers (the Hypoinverse event IDs) are catalog positions plus 1.
    Each event's trial (if any) is written to its archive header, or with
    ``trials_on_terminator`` (``H71`` terminator format 1) to its
    terminator. Returns a mapping from (event number, network, station,
    location, channel, phase) to pick ids.
    """
    lookup = StationLookup(stations)
    write_crh(os.path.join(workdir, "aseis_p.crh"), velocity_model, "P")
    write_crh(os.path.join(workdir, "aseis_s.crh"), velocity_model, "S")

    station_lines = {}
    for key in inputs.channels:
        coords = lookup.get(*key)
        net, sta, loc, cha = key
        station_lines[key] = station_line(
            sta, net, cha, loc, coords.latitude, coords.longitude, coords.elevation
        )
    phase_text = []
    pick_ids = {}
    for ev in inputs.events:
        if not ev.picks:
            continue
        event_number = ev.index + 1
        lines: dict[tuple, PhaseLine] = {}
        for p in ev.picks:
            pick_ids[(event_number, *p.channel, p.phase)] = p.pick_id
            net, sta, loc, cha = p.channel
            line = lines.setdefault(p.channel, PhaseLine(sta, net, cha, loc))
            onset = _ONSET.get(p.onset, " ")
            if p.phase == "P":
                line.p_time, line.p_onset, line.p_weight = p.time, onset, p.code
                line.p_polarity = _POLARITY.get(p.polarity, " ")
            else:
                line.s_time, line.s_onset, line.s_weight = p.time, onset, p.code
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
        first = min(p.time for p in ev.picks)
        time = first if math.isnan(ev.origin_time) else UTCDateTime(ev.origin_time)
        lat, lon = _given(ev.latitude), _given(ev.longitude)
        depth = _given(ev.model_depth)
        if trials_on_terminator:
            header = summary_header(time, 0.0, 0.0, 0.0, event_number)
            given = not math.isnan(ev.origin_time)
            terminator = terminator_line(
                event_number,
                "-" if fix_depth else " ",
                depth,
                time=time if given else None,
                latitude=lat if lat is not None and lon is not None else None,
                longitude=lon if lat is not None and lon is not None else None,
            )
        else:
            # A zero value in the header is Hypoinverse's "not given".
            header = summary_header(
                time, lat or 0.0, lon or 0.0, depth or 0.0, event_number
            )
            terminator = terminator_line(event_number, "-" if fix_depth else " ")
        phase_text.append(header)
        phase_text.extend(ln.format() for ln in out_lines)
        phase_text.append(terminator)
    with open(os.path.join(workdir, "aseis.sta"), "w") as fh:
        fh.write("\n".join(station_lines.values()) + "\n")
    with open(os.path.join(workdir, "aseis.phs"), "w") as fh:
        fh.write("\n".join(phase_text) + "\n")
    return pick_ids


def command_file(
    *,
    trial_depth: float,
    fix_depth: bool,
    trials_on_terminator: bool,
    min_stations: int,
    reading_error: float,
    commands: Sequence[str] = (),
) -> str:
    """Return the Hypoinverse command (.hyp) file for a location run."""
    terminator = 1 if trials_on_terminator else 3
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

    The catalog is read, and the results written, by the same code as
    :func:`aseis.hypoinverse.locate` (``aseis.hypoinverse._catalog``).

    Parameters
    ----------
    catalog
        Events with P and S picks. Picks on channels without coordinates or
        without a time, and second P or S picks of a channel, are left out
        with a warning.
    stations
        Inventory or DataFrame with the coordinates of the picked channels.
    velocity_model
        Layered model. Its top is taken as the station datum: Hypoinverse
        homogeneous-layer (CRH) models place stations on the model surface,
        and S travel times use the model's S velocities.
    trial_depth
        Trial depth in km below the model top (ZTR command), used for
        events without a catalog depth.
    fix_depth
        Hold each event's depth fixed at its trial depth: the catalog depth
        when used, else ``trial_depth``. The trials are then written to the
        terminators (``H71`` terminator format 1), as Hypoinverse ignores
        fix codes with trials from the archive headers (format 3).
    use_catalog_trial
        Start from each event's reference origin, as
        :func:`aseis.hypoinverse.locate` describes (the depth converted to
        a model depth with the depth datum at the origin's epicenter);
        otherwise Hypoinverse starts below the earliest station.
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
    locate are unchanged, listed in one ``LocationFailedWarning``.
    """
    inputs = _catalog.collect(
        catalog,
        stations,
        weight_thresholds=weight_thresholds,
        use_catalog_trial=use_catalog_trial,
    )
    if use_catalog_trial:
        _catalog.trial_model_depths(
            inputs,
            _catalog.layered_model(velocity_model, "P"),
            trial_depths=[trial_depth],
        )
    # Hypoinverse honours fix codes only with terminator trials, and takes
    # the header time as a trial origin time.
    trials_on_terminator = fix_depth or not use_catalog_trial
    with working_directory(workdir) as wd:
        pick_ids = write_inputs(
            wd,
            inputs,
            stations,
            velocity_model,
            trials_on_terminator=trials_on_terminator,
            fix_depth=fix_depth,
        )
        with open(os.path.join(wd, "aseis.hyp"), "w") as fh:
            fh.write(
                command_file(
                    trial_depth=trial_depth,
                    fix_depth=fix_depth,
                    trials_on_terminator=trials_on_terminator,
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
    solutions = {}
    for res in results:
        if res.event_id is not None and 1 <= res.event_id <= len(catalog):
            solutions[res.event_id - 1] = _solution(res, pick_ids)
    failed = {
        i: "not located by Hypoinverse"
        for i in range(len(catalog))
        if i not in solutions
    }
    catalog = catalog.copy()
    _catalog.attach(catalog, solutions, failed)
    return catalog


def _solution(res, pick_ids: dict) -> _catalog.Solution:
    """The solution of one archive event, its readings matched to picks."""
    arrivals = []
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
            arrivals.append(
                _catalog.Arrival(
                    pick_id,
                    phase,
                    # 9.99 s is the largest residual the archive can hold.
                    residual=math.nan if abs(resid) >= 9.99 else resid,
                    weight=weight,
                    distance=ph.distance_km,
                    azimuth=ph.azimuth,
                    takeoff=ph.takeoff,
                )
            )
    return _catalog.Solution(
        time=res.time,
        latitude=res.latitude,
        longitude=res.longitude,
        depth=res.depth,
        model_depth=res.depth_km,
        datum=res.datum_m,
        rms=res.rms,
        erh=res.erh,
        erz=res.erz,
        gap=res.gap,
        min_distance=res.min_distance_km,
        principal_errors=res.principal_errors,
        remark=res.fix_flag,
        quality="",
        arrivals=arrivals,
    )
