"""
Earthquake location and relocation.

One subpackage per program, imported by name:

- `aseis.locate.hypoinverse` (``hypo``): absolute location in layered
  velocity models.
- `aseis.locate.nonlinloc` (``nll``): probabilistic, non-linear location on
  travel-time grids, in 1D or 3D models.
- `aseis.locate.growclust` (``grow``): relative relocation by hierarchical
  clustering of differential times.
- `aseis.locate.hypodd` (``hdd``): double-difference relative relocation.

The relocation programs share the differential time table:
`catalog_differential_times()` makes it from catalog picks and
`check_differential_times()` validates one, such as cross-correlation
times of `aseis.waveform.correlation_differential_times()`.

```python
import aseis.locate.growclust as grow
import aseis.locate.hypoinverse as hypo
from aseis import examples, locate

ex = examples.load()
located = hypo.locate(ex.catalog, ex.inventory, ex.model)
dt = locate.catalog_differential_times(located)
relocated = grow.relocate(located, ex.inventory, ex.model, differential_times=dt)
```
"""

from aseis.core._relative import catalog_differential_times, check_differential_times

__all__ = ["catalog_differential_times", "check_differential_times"]
