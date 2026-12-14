"""Synthetic datasets for testing and trying out the program interfaces."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from obspy import Catalog, Inventory, UTCDateTime
from obspy.core.event import (
    Event,
    Origin,
    Pick,
    QuantityError,
    ResourceIdentifier,
    WaveformStreamID,
)
from obspy.core.inventory import Channel, Network, Station
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees

from aseis.core._keys import id_string
from aseis.core.geo import wrap_longitude
from aseis.core.traveltime import first_arrival
from aseis.core.velocity import VelocityModel

#: A simple crustal model used by default.
DEFAULT_MODEL = VelocityModel.from_vp_vs_ratio(
    depth=[0.0, 4.0, 15.0, 30.0], vp=[5.0, 6.0, 6.6, 8.0], vp_vs=1.75, name="synth"
)


@dataclass
class SyntheticDataset:
    """A synthetic catalog with exact picks and the true event parameters."""

    catalog: Catalog
    inventory: Inventory
    model: VelocityModel
    truth: pd.DataFrame


def double_couple_tensor(strike: float, dip: float, rake: float) -> np.ndarray:
    """Moment tensor (north, east, down) of a unit double couple (Aki & Richards)."""
    s, d, r = (math.radians(x) for x in (strike, dip, rake))
    mxx = -(
        math.sin(d) * math.cos(r) * math.sin(2 * s)
        + math.sin(2 * d) * math.sin(r) * math.sin(s) ** 2
    )
    mxy = math.sin(d) * math.cos(r) * math.cos(2 * s) + 0.5 * math.sin(
        2 * d
    ) * math.sin(r) * math.sin(2 * s)
    mxz = -(
        math.cos(d) * math.cos(r) * math.cos(s)
        + math.cos(2 * d) * math.sin(r) * math.sin(s)
    )
    myy = (
        math.sin(d) * math.cos(r) * math.sin(2 * s)
        - math.sin(2 * d) * math.sin(r) * math.cos(s) ** 2
    )
    myz = -(
        math.cos(d) * math.cos(r) * math.sin(s)
        - math.cos(2 * d) * math.sin(r) * math.cos(s)
    )
    mzz = math.sin(2 * d) * math.sin(r)
    return np.array([[mxx, mxy, mxz], [mxy, myy, myz], [mxz, myz, mzz]])


def radiation(
    tensor: np.ndarray, azimuth: float, takeoff: float
) -> tuple[float, float]:
    """
    Return the P amplitude (signed, positive is compression) and S amplitude
    of a moment tensor for a ray with the given azimuth and QuakeML takeoff
    angle (degrees from the downward vertical).
    """
    i, a = math.radians(takeoff), math.radians(azimuth)
    ray = np.array([math.sin(i) * math.cos(a), math.sin(i) * math.sin(a), math.cos(i)])
    traction = tensor @ ray
    p_amp = float(ray @ traction)
    s_amp = float(np.linalg.norm(traction - p_amp * ray))
    return p_amp, s_amp


def make_synthetic_dataset(
    n_events: int = 6,
    n_stations: int = 16,
    model: VelocityModel | None = None,
    center: tuple[float, float] = (40.0, -120.0),
    station_radius_km: float = 40.0,
    event_radius_km: float = 8.0,
    depth_range_km: tuple[float, float] = (6.0, 14.0),
    mechanism: tuple[float, float, float] = (30.0, 60.0, 90.0),
    pick_noise: float = 0.0,
    seed: int = 42,
    start: UTCDateTime | None = None,
) -> SyntheticDataset:
    """
    Make events, stations and exact first-arrival picks in a layered model.

    Stations sit at sea level (elevation 0) on a jittered ring and an inner
    cluster. Every event has a P pick on HHZ (with the polarity of the given
    double-couple mechanism) and an S pick on HHE at each station. The
    catalog origins are the true locations shifted by a few km, as a
    starting catalog would be; ``truth`` has the exact parameters.
    """
    model = model or DEFAULT_MODEL
    rng = np.random.default_rng(seed)
    start = start or UTCDateTime(2024, 5, 1, 12, 0, 0)
    lat0, lon0 = center
    km_lat = 111.19
    km_lon = 111.19 * math.cos(math.radians(lat0))

    # Stations: an outer ring and a few closer ones.
    n_inner = max(n_stations // 4, 1)
    angles = np.linspace(0, 360, n_stations - n_inner, endpoint=False)
    radii = station_radius_km * rng.uniform(0.6, 1.0, len(angles))
    xs = list(radii * np.sin(np.radians(angles)))
    ys = list(radii * np.cos(np.radians(angles)))
    xs += list(rng.uniform(-0.3, 0.3, n_inner) * station_radius_km)
    ys += list(rng.uniform(-0.3, 0.3, n_inner) * station_radius_km)
    stations = []
    for k, (x, y) in enumerate(zip(xs, ys, strict=True)):
        lat = lat0 + y / km_lat
        lon = wrap_longitude(lon0 + x / km_lon)
        channels = [
            Channel(
                code, "", lat, lon, 0.0, 0.0, azimuth=az, dip=dip, sample_rate=100.0
            )
            for code, az, dip in (("HHZ", 0, -90), ("HHN", 0, 0), ("HHE", 90, 0))
        ]
        stations.append(Station(f"S{k:03d}", lat, lon, 0.0, channels=channels))
    inventory = Inventory(networks=[Network("XX", stations=stations)], source="aseis")

    tensor = double_couple_tensor(*mechanism)
    catalog, truth = Catalog(), []
    for e in range(n_events):
        r = event_radius_km * math.sqrt(rng.uniform())
        th = rng.uniform(0, 2 * math.pi)
        lat = lat0 + r * math.cos(th) / km_lat
        lon = wrap_longitude(lon0 + r * math.sin(th) / km_lon)
        depth = float(rng.uniform(*depth_range_km))
        time = start + 3600 * e + float(rng.uniform(0, 60))
        event = Event(resource_id=ResourceIdentifier(f"smi:local/synthetic/event/{e}"))
        for sta in stations:
            dist_m, az, _ = gps2dist_azimuth(lat, lon, sta.latitude, sta.longitude)
            for phase, cha in (("P", "HHZ"), ("S", "HHE")):
                tt, takeoff = first_arrival(model, depth, dist_m / 1000.0, phase)
                noise = float(rng.normal(0, pick_noise)) if pick_noise else 0.0
                p_amp, _ = radiation(tensor, az, takeoff)
                event.picks.append(
                    Pick(
                        time=time + tt + noise,
                        waveform_id=WaveformStreamID("XX", sta.code, "", cha),
                        phase_hint=phase,
                        onset="impulsive",
                        polarity=(
                            ("positive" if p_amp > 0 else "negative")
                            if phase == "P"
                            else None
                        ),
                        time_errors=QuantityError(uncertainty=0.02),
                        evaluation_mode="manual",
                    )
                )
        # A perturbed starting origin, as from a coarse catalog.
        shift = rng.normal(0, 2.0, 2)
        start_origin = Origin(
            time=time + float(rng.normal(0, 0.3)),
            latitude=lat + shift[0] / km_lat,
            longitude=wrap_longitude(lon + shift[1] / km_lon),
            depth=(depth + float(rng.normal(0, 2.0))) * 1000.0,
        )
        event.origins.append(start_origin)
        event.preferred_origin_id = start_origin.resource_id
        catalog.append(event)
        truth.append(
            dict(
                event_id=id_string(event.resource_id),
                time=time,
                latitude=lat,
                longitude=lon,
                depth_km=depth,
            )
        )
    return SyntheticDataset(catalog, inventory, model, pd.DataFrame(truth))


def epicentral_distance_km(lat1, lon1, lat2, lon2) -> float:
    """Great-circle distance in km between two points."""
    return gps2dist_azimuth(lat1, lon1, lat2, lon2)[0] / 1000.0


def assert_strings_moved(func, *args, **kwargs):
    """
    Call ``func(*args, **kwargs)`` (a binding returning a dict of columns,
    or one column) and assert that every text column of its result was
    moved, not copied: it is a pyarrow ``large_string`` array whose buffers
    were allocated by Rust (pyarrow's memory pool did not grow during the
    call, so pyarrow copied nothing), and ``pd.array(col, dtype="str")``
    wraps the same buffers. Numeric columns are checked as numpy moves
    (``owndata`` False, with a base). Returns the result.
    """
    import pyarrow as pa

    before = pa.total_allocated_bytes()
    result = func(*args, **kwargs)
    grown = pa.total_allocated_bytes() - before
    columns = result if isinstance(result, dict) else {"result": result}
    texts = 0
    for name, col in columns.items():
        if isinstance(col, pa.Array):
            assert col.type == pa.large_string(), f"{name}: {col.type}"
            wrapped = pd.array(col, dtype="str")._pa_array.chunk(0)
            same = [b.address for b in wrapped.buffers()[1:]]
            assert same == [b.address for b in col.buffers()[1:]], name
            texts += 1
        elif isinstance(col, np.ndarray) and col.size:
            assert col.flags.owndata is False and col.base is not None, name
    assert texts, "the result has no text column"
    assert grown == 0, f"pyarrow allocated {grown} bytes: a text column was copied"
    return result


__all__ = [
    "DEFAULT_MODEL",
    "SyntheticDataset",
    "assert_strings_moved",
    "double_couple_tensor",
    "epicentral_distance_km",
    "kilometers2degrees",
    "make_synthetic_dataset",
    "radiation",
]
