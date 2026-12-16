"""
The tables, models and helpers shared by every task.

- `aseis.core.tables`: event tables (`EventTables`) and the conversions
  between them and ObsPy and obsplus pydantic catalogs (`to_tables()`,
  `to_obspy()`, `to_pydantic()`).
- `aseis.core.stations`: station and channel tables (`station_table()`,
  `channel_table()`) from inventories and tables.
- `aseis.core.select`: preferred origins, P/S picks, polarity codes,
  relative times, picks joined to stations.
- `aseis.core.velocity`: velocity models as xarray Datasets:
  `~~aseis.core.velocity.layered_model()` makes 1D models and
  `~~aseis.core.velocity.velocity_grid()` 3D ones.
- `aseis.core.traveltime`: first-arrival travel times and takeoff angles
  in 1D models.
- `aseis.core.grid`: evenly sampled grids as xarray DataArrays (read and
  write NonLinLoc grid files with `aseis.io.read_grid()` and
  `aseis.io.write_grid()`).
- `aseis.core.proj`: map projections (`Projection`).
- `aseis.core.geo`: longitude wrapping, spherical distances and WGS84
  geodesic distances and azimuths.
- `aseis.core.times`: ``datetime64[ns]`` conversions.
- `aseis.core.warnings`: the warning kinds every program shares.

Differential times are in `aseis.locate`
(`aseis.locate.catalog_differential_times()`).
"""

from aseis.core._events import pick_table
from aseis.core.stations import channel_table, station_table
from aseis.core.tables import (
    EventTables,
    output_results,
    to_obspy,
    to_pydantic,
    to_tables,
)

__all__ = [
    "EventTables",
    "channel_table",
    "output_results",
    "pick_table",
    "station_table",
    "to_obspy",
    "to_pydantic",
    "to_tables",
]
