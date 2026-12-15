"""
Synthetic records of Brune sources with known moment, corner frequency
and t*, for the tests and the user guide of `aseis.source` (to move to
`aseis.testing`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr
from obspy import Inventory, Stream, Trace, UTCDateTime
from obspy.core.event import Catalog

from aseis._aseis import source as _src
from aseis.core import tables as T
from aseis.source import _catalog as C
from aseis.testing import make_synthetic_dataset


@dataclass
class SourceDataset:
    """A synthetic catalog, its stations, model and velocity records."""

    catalog: Catalog
    inventory: Inventory
    model: xr.Dataset
    stream: Stream
    #: One row per event: event_id, mw, m0 (N·m), fc (Hz), t_star (s).
    truth: pd.DataFrame


def _pulse(n, rate, t0, omega0, fc, t_star):
    """Ground velocity (m/s) of a causal Brune displacement pulse with
    spectrum ``omega0 / (1 + (f/fc)^2) · exp(-π f t*)`` (m·s), starting
    at ``t0`` s after the first sample."""
    f = np.fft.rfftfreq(n, 1.0 / rate)
    disp = omega0 / (1 + 1j * f / fc) ** 2 * np.exp(-np.pi * f * t_star)
    vel = 2j * np.pi * f * disp * np.exp(-2j * np.pi * f * t0)
    return np.fft.irfft(vel * rate, n)


def make_source_dataset(
    n_events: int = 2,
    n_stations: int = 8,
    *,
    mw=3.0,
    fc=5.0,
    t_star: float = 0.02,
    density: float = 2500.0,
    noise: float = 1e-3,
    sampling_rate: float = 100.0,
    seed: int = 7,
) -> SourceDataset:
    """
    Events with velocity records of Brune P and S pulses.

    The catalog and stations are `aseis.testing.make_synthetic_dataset`'s.
    Every station has HHZ, HHN and HHE traces (m/s) from 20 s before to
    60 s after each origin: a P pulse on HHZ at the P pick and an S pulse
    split equally between HHN and HHE at the S pick, scaled for 1/r
    spreading, the average radiation pattern (0.52, 0.62), a free surface
    factor 2 and ``density`` with the model's velocities at the catalog
    origin and below the station, plus white noise with standard deviation
    ``noise`` times the largest S velocity of the trace.
    """
    ds = make_synthetic_dataset(n_events=n_events, n_stations=n_stations, seed=seed)
    tables = T.to_tables(ds.catalog)
    refs = C.origins(tables)
    picks = C.station_picks(tables)
    n_ev = len(refs)
    mws = np.broadcast_to(np.asarray(mw, dtype=np.float64), (n_ev,))
    fcs = np.broadcast_to(np.asarray(fc, dtype=np.float64), (n_ev,))
    truth = pd.DataFrame(
        {
            "event_id": refs.index.to_numpy(dtype=object).astype(str),
            "mw": mws,
            "m0": _src.seismic_moment(np.ascontiguousarray(mws)),
            "fc": fcs,
            "t_star": t_star,
        }
    )
    rows = picks.assign(location="", channel="HHZ")
    geo = C.geometry(rows, refs, ds.inventory)
    rng = np.random.default_rng(seed)
    traces = []
    for k, pk in enumerate(rows.to_dict("records")):
        e = refs.index.get_loc(pk["event_id"])
        start = UTCDateTime(ns=int(geo.origin_ns[k])) - 20.0
        n = int(80 * sampling_rate)
        depth, elev = geo.depth[k : k + 1], -geo.elevation[k : k + 1]
        comps = {c: np.zeros(n) for c in "ZNE"}
        for phase, radiation, chans in (("P", 0.52, "Z"), ("S", 0.62, "NE")):
            when = pk["p_time"] if phase == "P" else pk["s_time"]
            v_src = C.velocity_si(ds.model, depth, phase)[0]
            v_sta = C.velocity_si(ds.model, elev, phase)[0]
            coeff = 4 * np.pi * density * v_src**2.5 * v_sta**0.5 / (2.0 * radiation)
            omega0 = truth.m0[e] / (coeff * geo.distance[k])
            t0 = (pd.Timestamp(when).value - start.ns) / C.NS
            pulse = _pulse(n, sampling_rate, t0, omega0, fcs[e], t_star)
            for c in chans:
                comps[c] += pulse / np.sqrt(len(chans))
        scale = noise * max(np.abs(comps["N"]).max(), np.abs(comps["Z"]).max())
        for c, x in comps.items():
            header = dict(
                network=pk["network"],
                station=pk["station"],
                channel=f"HH{c}",
                sampling_rate=sampling_rate,
                starttime=start,
            )
            traces.append(Trace(x + scale * rng.standard_normal(n), header=header))
    return SourceDataset(ds.catalog, ds.inventory, ds.model, Stream(traces), truth)
