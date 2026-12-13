"""
Event collection, weight codes and origin building shared by
:mod:`aseis.hypoinverse` and the reference wrapper
:mod:`aseis.reference.hypoinverse`, so that both read a catalog and write
their results the same way.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from obspy import Catalog, UTCDateTime
from obspy.core.event import OriginUncertainty, QuantityError
from obspy.geodetics import kilometers2degrees

from aseis._aseis import hypoinverse as _hyp
from aseis.core.events import (
    attach_origin,
    make_arrival,
    make_origin,
    origin_quality,
    pick_table,
    reference_origin,
)
from aseis.core.stations import StationLookup, StationsLike
from aseis.core.velocity import VelocityModel

PROGRAM = "hypoinverse"

#: Items listed in one warning; the count covers all of them.
MAX_LISTED = 20

#: Meaning of the ``status`` codes of :func:`aseis.hypoinverse.locate_arrays`.
STATUS = {
    0: "located",
    1: "located, but with fewer weighted readings than min_stations",
    2: "not enough usable readings",
    3: "travel time could not be computed",
    4: "invalid pick or trial",
}

PHASE_CODES = {"P": 0, "S": 1}


class HypoinverseWarning(UserWarning):
    """Base class of the warnings of :mod:`aseis.hypoinverse`."""


class LocationFailedWarning(HypoinverseWarning):
    """Events that could not be located (left unchanged)."""


class MissingStationWarning(HypoinverseWarning):
    """Picks on channels without coordinates (left out)."""


class DuplicatePickWarning(HypoinverseWarning):
    """More than one P or S pick on a channel (the first is used)."""


class PickSkippedWarning(HypoinverseWarning):
    """
    Picks left out of a location: picks without a time, and picks more than
    6 minutes from the event's reference minute (as Hypoinverse skips them).
    """


def warn(category: type[HypoinverseWarning], what: str, items: Sequence[str]) -> None:
    """One warning of ``category`` about ``items``, listing at most MAX_LISTED."""
    if not items:
        return
    listed = ", ".join(items[:MAX_LISTED])
    more = f" and {len(items) - MAX_LISTED} more" if len(items) > MAX_LISTED else ""
    warnings.warn(f"{len(items)} {what}: {listed}{more}", category, stacklevel=4)


def weight_code(uncertainty: float | None, thresholds: Sequence[float]) -> int:
    """
    Hypoinverse weight code of a pick uncertainty (s): 0 at or below the
    first threshold, 1 at or below the second and so on, 4 (unused) above
    the last; a missing (None or NaN) uncertainty gets full weight (0).
    """
    if uncertainty is None or math.isnan(uncertainty):
        return 0
    for code, limit in enumerate(thresholds):
        if uncertainty <= limit:
            return code
    return 4


def layered_model(velocity_model: VelocityModel, wave: str = "P") -> _hyp.CrustModel:
    """
    The P or S velocities of a layered model as a Hypoinverse CRH model,
    with depths measured from the model top (where the stations are).
    """
    wave = wave.upper()
    if wave not in ("P", "S"):
        raise ValueError(f"wave must be 'P' or 'S', got {wave!r}")
    vel = velocity_model.vp if wave == "P" else velocity_model.vs
    top = velocity_model.depth - velocity_model.depth[0]
    return _hyp.CrustModel.layered(
        np.ascontiguousarray(vel, dtype=np.float64),
        np.ascontiguousarray(top, dtype=np.float64),
    )


@dataclass
class Pick:
    """One P or S pick used for a location."""

    pick_id: str
    channel: tuple[str, str, str, str]  # network, station, location, channel
    phase: str  # "P" or "S"
    time: UTCDateTime
    code: int  # Hypoinverse weight code
    onset: str | None
    polarity: str | None


@dataclass
class EventInput:
    """The picks and the trial of one event of the catalog."""

    index: int  # position in the catalog
    event_id: str
    picks: list[Pick] = field(default_factory=list)
    # Trial epicenter (degrees) and origin time (epoch s); NaN when not given.
    latitude: float = math.nan
    longitude: float = math.nan
    origin_time: float = math.nan
    # Catalog depth in km below sea level; NaN when not given.
    depth: float = math.nan
    # Model depth of the trial (km, see trial_model_depths); NaN when not given.
    model_depth: float = math.nan


@dataclass
class Inputs:
    """The events of a catalog with the stations of their picks."""

    events: list[EventInput]
    channels: list[tuple[str, str, str, str]]  # station rows
    latitude: list[float]
    longitude: list[float]
    elevation: list[float]  # m
    site: list[int]  # channels of one network, station and location share a site

    def arrays(self) -> dict[str, np.ndarray]:
        """Station and pick arrays for ``locate_arrays``."""
        rows = {key: i for i, key in enumerate(self.channels)}
        picks = [p for ev in self.events for p in ev.picks]
        return {
            "station_latitude": np.array(self.latitude, dtype=np.float64),
            "station_longitude": np.array(self.longitude, dtype=np.float64),
            "station_elevation": np.array(self.elevation, dtype=np.float64),
            "event_offsets": np.cumsum(
                [0] + [len(ev.picks) for ev in self.events], dtype=np.int64
            ),
            "pick_station": np.array([rows[p.channel] for p in picks], dtype=np.int64),
            "pick_phase": np.array(
                [PHASE_CODES[p.phase] for p in picks], dtype=np.int64
            ),
            "pick_time": np.array([p.time.timestamp for p in picks], dtype=np.float64),
            "pick_weight_code": np.array([p.code for p in picks], dtype=np.int64),
        }

    def trials(self) -> dict[str, np.ndarray]:
        """Trial arrays for ``locate_arrays`` (no fix codes)."""

        def column(name):
            return np.array([getattr(ev, name) for ev in self.events], dtype=np.float64)

        return {
            "trial_latitude": column("latitude"),
            "trial_longitude": column("longitude"),
            "trial_model_depth": column("model_depth"),
            "trial_origin_time": column("origin_time"),
            "trial_fix": np.zeros(len(self.events), dtype=np.int64),
        }


def _given(value) -> float:
    """A catalog coordinate, NaN when missing or exactly 0 (Hypoinverse's
    "not given")."""
    return math.nan if value is None or value == 0.0 else float(value)


def collect(
    catalog: Catalog,
    stations: StationsLike,
    *,
    weight_thresholds: Sequence[float],
    use_catalog_trial: bool,
) -> Inputs:
    """
    The picks and trials of every event of a catalog. Picks without station
    coordinates or a time, and second P or S picks of a channel, are left
    out with a warning. With ``use_catalog_trial`` the trial is the
    reference origin's epicenter (a latitude or longitude of exactly 0
    counts as not given), depth and time, the time defaulting to the
    earliest pick; otherwise nothing is given and Hypoinverse's own rule
    applies.
    """
    lookup = StationLookup(stations)
    inputs = Inputs([], [], [], [], [], [])
    rows: dict[tuple, int | None] = {}
    sites: dict[tuple, int] = {}
    missing: set[str] = set()
    duplicates: list[str] = []
    timeless: list[str] = []
    table = pick_table(catalog)
    # `pick_table` emits rows in event order, so each event's picks are a
    # contiguous slice (`searchsorted`); slicing plain column lists is faster
    # than grouping the frame.
    event_index = table["event_index"].to_numpy()
    assert np.all(event_index >= 0) and np.all(np.diff(event_index) >= 0), (
        "pick_table rows are not in event order"
    )
    col = {
        name: table[name].tolist()
        for name in (
            "pick_id",
            "network",
            "station",
            "location",
            "channel",
            "phase",
            "time",
            "onset",
            "polarity",
            "uncertainty",
        )
    }
    channels = zip(
        col["network"], col["station"], col["location"], col["channel"], strict=True
    )
    table_rows = list(
        zip(
            col["pick_id"],
            channels,
            col["phase"],
            col["time"],
            col["onset"],
            col["polarity"],
            col["uncertainty"],
            strict=True,
        )
    )
    bounds = np.searchsorted(event_index, np.arange(len(catalog) + 1))
    for index, event in enumerate(catalog):
        ev = EventInput(index, str(event.resource_id))
        seen = set()
        for pick_id, key, phase, time, onset, polarity, uncertainty in table_rows[
            bounds[index] : bounds[index + 1]
        ]:
            if key not in rows:
                coords = lookup.get(*key)
                if coords is None:
                    rows[key] = None
                else:
                    rows[key] = len(inputs.channels)
                    inputs.channels.append(key)
                    inputs.latitude.append(float(coords.latitude))
                    inputs.longitude.append(float(coords.longitude))
                    inputs.elevation.append(float(coords.elevation))
                    # Hypoinverse counts the channels of one site once for
                    # the depth datum.
                    inputs.site.append(sites.setdefault(key[:3], len(sites)))
            if rows[key] is None:
                missing.add(".".join(key))
                continue
            if time is None:
                timeless.append(pick_id)
                continue
            if (key, phase) in seen:
                duplicates.append(f"{ev.event_id} {phase} {'.'.join(key)}")
                continue
            seen.add((key, phase))
            ev.picks.append(
                Pick(
                    pick_id,
                    key,
                    phase,
                    time,
                    weight_code(uncertainty, weight_thresholds),
                    onset,
                    polarity,
                )
            )
        origin = reference_origin(event)
        if use_catalog_trial:
            first = min((p.time.timestamp for p in ev.picks), default=math.nan)
            ev.origin_time = first
            if origin is not None:
                ev.latitude = _given(origin.latitude)
                ev.longitude = _given(origin.longitude)
                if origin.depth is not None:
                    ev.depth = origin.depth / 1000.0
                if origin.time is not None:
                    ev.origin_time = origin.time.timestamp
        inputs.events.append(ev)
    warn(
        MissingStationWarning,
        "channel(s) without coordinates, their picks are left out",
        sorted(missing),
    )
    warn(PickSkippedWarning, "pick(s) without a time left out", timeless)
    warn(
        DuplicatePickWarning,
        "duplicate pick(s) left out (the first P or S pick of a channel is used)",
        duplicates,
    )
    return inputs


def trial_model_depths(inputs: Inputs, p_model, **settings) -> None:
    """
    Set each event's trial model depth from its catalog depth (km below sea
    level) plus the depth datum the event would have at its trial epicenter
    (``aseis._aseis.hypoinverse.trial_datums``), so that a depth that came
    from a location converts back to the model depth it was found at. A
    depth at or above the model top counts as not given.
    """
    arrays = inputs.arrays()
    trials = inputs.trials()
    datum = _hyp.trial_datums(
        **arrays,
        p_model=p_model,
        trial_latitude=trials["trial_latitude"],
        trial_longitude=trials["trial_longitude"],
        trial_origin_time=trials["trial_origin_time"],
        station_site=np.array(inputs.site, dtype=np.int64),
        **settings,
    )
    for ev, d in zip(inputs.events, datum, strict=True):
        z = ev.depth + d / 1000.0
        ev.model_depth = z if z > p_model.min_depth else math.nan


@dataclass
class Arrival:
    """One reading of a solution."""

    pick_id: str
    phase: str
    residual: float  # s; NaN when not known
    weight: float
    distance: float  # km
    azimuth: float  # degrees clockwise from north
    takeoff: float  # degrees from the downward vertical


@dataclass
class Solution:
    """A Hypoinverse location of one event."""

    time: UTCDateTime
    latitude: float
    longitude: float
    depth: float  # km below sea level
    model_depth: float  # km
    datum: float  # m above sea level
    rms: float  # s
    erh: float  # km
    erz: float  # km
    gap: float  # degrees
    min_distance: float  # km
    principal_errors: list[tuple[float, float, float]]  # azimuth, dip, size km
    remark: str
    quality: str
    arrivals: list[Arrival]


def attach(
    catalog: Catalog, solutions: dict[int, Solution], failed: dict[int, str]
) -> None:
    """
    Add each solution (by catalog position) to its event as the new
    preferred origin, with arrivals linked to the picks; warn once about
    the ``failed`` events (position: reason), which are left unchanged.
    """
    pick_stations = {
        str(p.resource_id): (p.waveform_id.network_code, p.waveform_id.station_code)
        for ev in catalog
        for p in ev.picks
        if p.waveform_id is not None
    }
    for index, sol in solutions.items():
        comments = [
            f"Hypoinverse model depth {sol.model_depth:.2f} km, depth datum "
            f"{sol.datum:.0f} m",
            "Hypoinverse principal errors (azimuth, dip, size km): "
            + "; ".join(f"{a:.0f} {d:.0f} {s:.2f}" for a, d, s in sol.principal_errors),
        ]
        if sol.remark.strip():
            comments.append(f"Hypoinverse remark: {sol.remark}")
        if sol.quality.strip():
            comments.append(f"Hypoinverse quality: {sol.quality}")
        origin = make_origin(
            PROGRAM,
            time=sol.time,
            latitude=sol.latitude,
            longitude=sol.longitude,
            depth_km=sol.depth,
            comments=comments,
            depth_type="from location",
        )
        if math.isfinite(sol.erz):
            origin.depth_errors = QuantityError(uncertainty=sol.erz * 1000.0)
        if math.isfinite(sol.erh):
            origin.origin_uncertainty = OriginUncertainty(
                horizontal_uncertainty=sol.erh * 1000.0,
                preferred_description="horizontal uncertainty",
            )
        for a in sol.arrivals:
            origin.arrivals.append(
                make_arrival(
                    PROGRAM,
                    a.pick_id,
                    a.phase,
                    time_residual=a.residual,
                    time_weight=a.weight,
                    distance=kilometers2degrees(a.distance),
                    azimuth=a.azimuth,
                    takeoff_angle=a.takeoff,
                )
            )
        origin.quality = origin_quality(
            origin,
            pick_stations,
            standard_error=sol.rms,
            azimuthal_gap=sol.gap,
            minimum_distance=kilometers2degrees(sol.min_distance),
        )
        attach_origin(catalog[index], origin)
    warn(
        LocationFailedWarning,
        "event(s) not located, left unchanged",
        [
            f"{catalog[i].resource_id} ({reason})"
            for i, reason in sorted(failed.items())
        ],
    )
