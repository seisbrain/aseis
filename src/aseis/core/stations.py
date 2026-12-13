"""Station tables from ObsPy inventories or DataFrames."""

from __future__ import annotations

import pandas as pd
from obspy import Inventory

#: Columns of a channel table. Elevation and depth are in meters; depth is
#: the burial depth of the sensor below the surface, as in StationXML.
CHANNEL_COLUMNS = [
    "network",
    "station",
    "location",
    "channel",
    "latitude",
    "longitude",
    "elevation",
    "depth",
]

StationsLike = Inventory | pd.DataFrame


def channel_table(stations: StationsLike) -> pd.DataFrame:
    """
    Return one row per channel with coordinates.

    ``stations`` is an ObsPy Inventory or a DataFrame with network, station,
    latitude, longitude and elevation (m) columns, and optionally location,
    channel and depth. Inventory stations without channels contribute one
    row with empty location and channel codes.
    """
    if isinstance(stations, Inventory):
        rows = []
        for net in stations:
            for sta in net:
                if not sta.channels:
                    rows.append(
                        (
                            net.code,
                            sta.code,
                            "",
                            "",
                            sta.latitude,
                            sta.longitude,
                            sta.elevation,
                            0.0,
                        )
                    )
                for cha in sta.channels:
                    rows.append(
                        (
                            net.code,
                            sta.code,
                            cha.location_code,
                            cha.code,
                            cha.latitude,
                            cha.longitude,
                            cha.elevation,
                            cha.depth or 0.0,
                        )
                    )
        df = pd.DataFrame(rows, columns=CHANNEL_COLUMNS)
    elif isinstance(stations, pd.DataFrame):
        missing = {"network", "station", "latitude", "longitude", "elevation"} - set(
            stations.columns
        )
        if missing:
            raise ValueError(f"station DataFrame is missing columns {sorted(missing)}")
        df = stations.copy()
        for col, default in (("location", ""), ("channel", ""), ("depth", 0.0)):
            if col not in df.columns:
                df[col] = default
        df = df[CHANNEL_COLUMNS]
    else:
        raise TypeError("stations must be an obspy Inventory or a pandas DataFrame")
    for col in ("network", "station", "location", "channel"):
        df[col] = df[col].astype(object).where(df[col].notna(), "").astype(str)
    for col in ("latitude", "longitude", "elevation"):
        df[col] = pd.to_numeric(df[col])
    df["depth"] = pd.to_numeric(df["depth"]).fillna(0.0)
    return df.drop_duplicates(
        ["network", "station", "location", "channel"]
    ).reset_index(drop=True)


def first_channels(channels: pd.DataFrame) -> pd.DataFrame:
    """
    The first channel listed for each network and station of a channel
    table: the station-level coordinates wherever a channel is not found.
    """
    return channels.drop_duplicates(["network", "station"])


def station_table(stations: StationsLike) -> pd.DataFrame:
    """
    Return one row per network and station.

    The coordinates are those of the first channel listed for the station.
    """
    out = first_channels(channel_table(stations))
    return out[
        ["network", "station", "latitude", "longitude", "elevation"]
    ].reset_index(drop=True)


class StationLookup:
    """
    Find coordinates for a channel, falling back to station level (the rule
    of :func:`aseis.core.select.join_stations`, one channel at a time).
    """

    def __init__(self, stations: StationsLike):
        self.channels = channel_table(stations)
        self._by_channel = {
            (r.network, r.station, r.location, r.channel): r
            for r in self.channels.itertuples(index=False)
        }
        self._by_station = {
            (r.network, r.station): r
            for r in first_channels(self.channels).itertuples(index=False)
        }

    def get(self, network: str, station: str, location: str = "", channel: str = ""):
        """Return a row (namedtuple) for the channel, or None if unknown."""
        row = self._by_channel.get((network, station, location, channel))
        if row is None:
            row = self._by_station.get((network, station))
        return row
