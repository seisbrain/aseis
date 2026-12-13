"""
HASH (Hardebeck & Shearer) focal mechanisms from P-wave polarities and,
optionally, S/P amplitude ratios, computed by the Rust rewrite. See
:func:`focal_mechanisms` for ObsPy catalogs and
:func:`focal_mechanisms_from_arrays` for plain arrays.
"""

from aseis.hash._catalog import (
    DepthClampedWarning,
    EventSkippedWarning,
    HashWarning,
    MechanismFailedWarning,
)
from aseis.hash.core import (
    DEFAULTS,
    FAILURES,
    TakeoffTable,
    focal_mechanisms,
    focal_mechanisms_from_arrays,
    takeoff_table,
)

__all__ = [
    "DEFAULTS",
    "FAILURES",
    "DepthClampedWarning",
    "EventSkippedWarning",
    "HashWarning",
    "MechanismFailedWarning",
    "TakeoffTable",
    "focal_mechanisms",
    "focal_mechanisms_from_arrays",
    "takeoff_table",
]
