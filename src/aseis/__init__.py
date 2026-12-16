"""
aseis: a complete earthquake seismology environment.

Process waveforms, pick and associate phases, locate and relocate
earthquakes, and compute focal mechanisms, source parameters and
magnitudes, on ObsPy objects, pandas tables or numpy arrays. The
namespaces, by task (with the alias the documentation imports them as):

- ``aseis.read``, ``aseis.Stream``, ``aseis.Trace``, ``aseis.read_inventory``
  and ``aseis.Inventory``: ObsPy's entry points.
- `aseis.waveform` (``wf``): processing, cross-correlation, alignment and
  velocity changes (dv/v).
- `aseis.inventory` (``ainv``): StationXML and instrument responses.
- `aseis.io` (``aio``): one reader and writer per kind of data.
- `aseis.pick` (``apick``): pickers, triggers and polarities;
  `aseis.pick.seisbench` (``asb``) runs SeisBench's models.
- `aseis.associate`: phase association with `aseis.associate.octo`
  (``octo``).
- `aseis.locate`: location and relocation with
  `aseis.locate.hypoinverse` (``hypo``), `aseis.locate.nonlinloc`
  (``nll``), `aseis.locate.growclust` (``grow``) and `aseis.locate.hypodd`
  (``hdd``), and the differential times they share.
- `aseis.source` (``asrc``): source parameters and magnitudes;
  `aseis.source.hash` (``ahash``) for focal mechanisms.
- `aseis.core`: event and station tables, velocity models, grids and
  projections shared by every task.
- `aseis.examples`: example datasets with known truth.
- `aseis.test`: test helpers, and `aseis.test.reference` to run the
  original programs as oracles.
"""

from importlib.metadata import version as _version

__version__ = _version("aseis")

_WAVEFORM = ("Stream", "Trace", "read")
_INVENTORY = ("Inventory", "read_inventory")


def __getattr__(name: str):
    # aseis.Trace, aseis.Stream, aseis.read, aseis.Inventory and
    # aseis.read_inventory, without importing ObsPy when aseis is imported.
    if name in _WAVEFORM:
        from aseis import waveform

        return getattr(waveform, name)
    if name in _INVENTORY:
        from aseis import inventory

        return getattr(inventory, name)
    raise AttributeError(f"module 'aseis' has no attribute {name!r}")


__all__ = [
    "Inventory",
    "Stream",
    "Trace",
    "__version__",
    "read",
    "read_inventory",
]
