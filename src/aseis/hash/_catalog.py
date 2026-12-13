"""
Event collection and focal mechanism building shared by :mod:`aseis.hash`
and the reference wrapper :mod:`aseis.reference.hash`, so both read a
catalog the same way.
"""

from __future__ import annotations

import hashlib
import math
import warnings
from collections import namedtuple
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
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

from aseis._aseis import common
from aseis.core.events import creation_info, new_id, pick_table, reference_origin
from aseis.core.stations import StationLookup, StationsLike
from aseis.core.velocity import VelocityModel

PROGRAM = "hash"

#: Event ids listed in one warning; the count covers all of them.
MAX_LISTED = 20


class HashWarning(UserWarning):
    """Base class of the warnings of :mod:`aseis.hash`."""


class EventSkippedWarning(HashWarning):
    """Events left out: no usable origin, or a source below the tables."""


class MechanismFailedWarning(HashWarning):
    """Events for which HASH found no mechanism (quality E or F)."""


class DepthClampedWarning(HashWarning):
    """Perturbed source depths below the takeoff tables, clamped to them."""


def warn(category: type[HashWarning], what: str, items: Sequence[str]) -> None:
    """One warning of ``category`` about ``items`` (event ids and details)."""
    if not items:
        return
    listed = ", ".join(items[:MAX_LISTED])
    more = f" and {len(items) - MAX_LISTED} more" if len(items) > MAX_LISTED else ""
    warnings.warn(
        f"{len(items)} event(s) {what}: {listed}{more}", category, stacklevel=3
    )


@dataclass
class Observation:
    """One polarity or S/P ratio observation of an event."""

    azimuth: float  # degrees clockwise from north
    takeoff: float  # degrees from the downward vertical; NaN with tables
    takeoff_sigma: float  # degrees
    distance: float  # epicentral, km
    polarity: int  # +1 up, -1 down, 0 for an S/P ratio
    impulsive: bool
    log_sp: float = 0.0  # log10 S/P ratio
    pick_id: str | None = None


@dataclass
class EventInput:
    """The observations of one event and its origin."""

    index: int  # position in the catalog
    event_id: str
    latitude: float
    longitude: float
    depth: float  # km below sea level
    horizontal_error: float  # km, 0 when unknown
    depth_error: float | None  # km, None when unknown
    observations: list[Observation] = field(default_factory=list)


def stream_id(resource_id) -> int:
    """
    Random stream of an event: the first 8 bytes of the BLAKE2b hash of its
    resource id, as a signed 64-bit integer. It does not depend on the
    event's position or on the rest of the catalog.
    """
    digest = hashlib.blake2b(str(resource_id).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=True)


def models(velocity_models) -> list[VelocityModel]:
    """The velocity models as a list (empty for None)."""
    if velocity_models is None:
        return []
    if isinstance(velocity_models, VelocityModel):
        return [velocity_models]
    out = list(velocity_models)
    if not out:
        raise ValueError("give at least one velocity model")
    return out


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


def _arrival_ray(arrival, takeoff_uncertainty):
    """(azimuth, takeoff, takeoff sigma, distance km) of an arrival, or None."""
    if arrival is None or arrival.azimuth is None or arrival.takeoff_angle is None:
        return None
    sigma = takeoff_uncertainty
    if arrival.takeoff_angle_errors and arrival.takeoff_angle_errors.uncertainty:
        sigma = arrival.takeoff_angle_errors.uncertainty
    distance = arrival.distance
    km = 0.0 if distance is None else degrees2kilometers(distance)
    return arrival.azimuth, arrival.takeoff_angle, sigma, km


#: The pick table columns collect_events reads.
PickRow = namedtuple(
    "PickRow",
    ["network", "station", "location", "channel", "pick_id", "polarity", "onset"],
)


def _picks_by_event(picks: pd.DataFrame) -> dict[int, list[PickRow]]:
    """
    The rows of ``picks`` grouped by event index, in table order, in one
    pass over plain column lists. A groupby with itertuples per event cost
    about 0.5 ms per event, measured by timing ``collect_events`` on a
    1000-event ``make_synthetic_dataset`` catalog.
    """
    columns = [picks[c].tolist() for c in ("event_index", *PickRow._fields)]
    by_event: dict[int, list[PickRow]] = {}
    for index, *values in zip(*columns, strict=True):
        by_event.setdefault(index, []).append(PickRow(*values))
    return by_event


def collect_events(
    catalog: Catalog,
    stations: StationsLike | None,
    use_tables: bool,
    *,
    sp_ratios: pd.DataFrame | None,
    takeoff_uncertainty: float,
) -> tuple[list[EventInput], list[str]]:
    """
    Collect the polarity (and S/P ratio) observations of each event.

    Each event's reference origin (preferred, else last) must have a
    latitude, longitude and depth; other events are returned in the second
    list (``"<event id> (<reason>)"``). P picks with a positive or negative
    polarity become observations; the others are not used. With
    ``use_tables`` the azimuth and distance of an observation come from the
    station coordinates; observations at unknown stations are left out.
    Otherwise they come from the origin's arrival for the pick (azimuth,
    takeoff angle, its uncertainty or ``takeoff_uncertainty``, and distance,
    0 when missing); a pick without a usable arrival takes the ray of
    another P arrival at the same station (any P pick, whatever its
    polarity), and is left out if there is none. S/P ratios take the
    station's ray the same way.
    """
    lookup = StationLookup(stations) if use_tables else None
    picks = pick_table(catalog, phases=("P",))
    by_event = _picks_by_event(picks)
    sp_by_event = _sp_lookup(sp_ratios)
    events, skipped = [], []
    for index, event in enumerate(catalog):
        event_id = str(event.resource_id)
        origin = reference_origin(event)
        if origin is None:
            skipped.append(f"{event_id} (no origin)")
            continue
        if None in (origin.latitude, origin.longitude, origin.depth):
            skipped.append(f"{event_id} (origin without latitude, longitude or depth)")
            continue
        depth_error = None
        if origin.depth_errors and origin.depth_errors.uncertainty:
            depth_error = origin.depth_errors.uncertainty / 1000.0
        h_error = 0.0
        unc = origin.origin_uncertainty
        if unc and unc.horizontal_uncertainty:
            h_error = unc.horizontal_uncertainty / 1000.0
        ev = EventInput(
            index,
            event_id,
            origin.latitude,
            origin.longitude,
            origin.depth / 1000.0,
            h_error,
            depth_error,
        )
        rows = by_event.get(index, [])
        if use_tables:

            def ray(network, station, location="", channel="", pick_id=None, _o=origin):
                coords = lookup.get(network, station, location, channel)
                if coords is None:
                    return None
                dist_m, az, _ = gps2dist_azimuth(
                    _o.latitude, _o.longitude, coords.latitude, coords.longitude
                )
                return az, math.nan, 0.0, dist_m / 1000.0

        else:
            arrivals = {str(a.pick_id): a for a in origin.arrivals if a.pick_id}
            by_pick, by_station = {}, {}
            for row in rows:
                r = _arrival_ray(arrivals.get(row.pick_id), takeoff_uncertainty)
                if r is not None:
                    by_pick[row.pick_id] = r
                    by_station.setdefault((row.network, row.station), r)

            def ray(
                network,
                station,
                location="",
                channel="",
                pick_id=None,
                _p=by_pick,
                _s=by_station,
            ):
                return _p.get(pick_id) or _s.get((network, station))

        for row in rows:
            pol = {"positive": 1, "negative": -1}.get(row.polarity)
            if pol is None:
                continue
            r = ray(row.network, row.station, row.location, row.channel, row.pick_id)
            if r is not None:
                ev.observations.append(
                    Observation(*r, pol, row.onset == "impulsive", 0.0, row.pick_id)
                )
        for network, station, ratio in sp_by_event.get(event_id, []):
            r = ray(network, station)
            if r is not None:
                ev.observations.append(Observation(*r, 0, True, math.log10(ratio)))
        events.append(ev)
    return events, skipped


@dataclass
class Solution:
    """One HASH solution of an event."""

    solution: int  # 1 for the preferred one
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


def _shallow(obj):
    """
    A copy of an ObsPy event or catalog sharing all attributes with
    ``obj`` (``copy.copy`` goes through ObsPy's attribute machinery and is
    about 800 times slower).
    """
    new = type(obj).__new__(type(obj))
    new.__dict__.update(obj.__dict__)
    return new


def add_mechanisms(
    catalog: Catalog, solutions: Sequence[tuple[int, Solution]], inplace: bool
) -> Catalog:
    """
    Add ``(catalog index, solution)`` pairs to the events as
    ``FocalMechanism`` objects; solution 1 becomes the preferred one.
    Quality, probability, plane uncertainties, takeoff gap and the number of
    acceptable mechanisms go into a comment.

    With ``inplace`` the events of ``catalog`` are changed and ``catalog``
    is returned. Otherwise a new catalog is returned in which each event
    that gets a mechanism is a shallow copy with its own list of focal
    mechanisms; every other object (picks, origins, unchanged events) is
    shared with ``catalog``, which is not changed.
    """
    if not inplace:
        catalog = _shallow(catalog)
        catalog.__dict__["events"] = events = list(catalog.events)
        for index in {index for index, _ in solutions}:
            event = events[index] = _shallow(events[index])
            event.__dict__["focal_mechanisms"] = list(event.focal_mechanisms)
    if not solutions:
        return catalog
    cols = [
        np.array([getattr(s, k) for _, s in solutions])
        for k in ("strike", "dip", "rake")
    ]
    aux = common.auxiliary_plane(*(np.asarray(c, dtype=np.float64) for c in cols))
    for k, (index, s) in enumerate(solutions):
        event = catalog[index]
        origin = reference_origin(event)
        text = (
            f"HASH quality {s.quality}; probability {s.probability:.2f}; "
            f"fault plane uncertainty {s.fault_plane_uncertainty:.0f} deg; "
            f"auxiliary plane uncertainty {s.aux_plane_uncertainty:.0f} deg; "
            f"takeoff gap {s.takeoff_gap:.0f} deg; "
            f"acceptable mechanisms {s.n_acceptable}; "
            f"solution {s.solution} of {s.n_solutions}"
        )
        if s.n_sp_ratios:
            text += f"; S/P ratios {s.n_sp_ratios}, misfit {s.sp_misfit:.2f}"
        fm = FocalMechanism(
            resource_id=new_id(PROGRAM, "focal_mechanism"),
            triggering_origin_id=origin.resource_id if origin else None,
            nodal_planes=NodalPlanes(
                nodal_plane_1=NodalPlane(float(s.strike), float(s.dip), float(s.rake)),
                nodal_plane_2=NodalPlane(*(float(a[k]) for a in aux)),
                preferred_plane=1,
            ),
            azimuthal_gap=float(s.azimuthal_gap),
            station_polarity_count=int(s.n_polarities),
            misfit=float(s.misfit),
            station_distribution_ratio=float(s.station_distribution_ratio),
            method_id=ResourceIdentifier("smi:local/aseis/method/hash"),
            creation_info=creation_info(PROGRAM),
            comments=[Comment(text=text)],
        )
        event.focal_mechanisms.append(fm)
        if s.solution == 1:
            event.preferred_focal_mechanism_id = fm.resource_id
    return catalog
