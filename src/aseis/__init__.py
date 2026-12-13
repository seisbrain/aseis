"""
aseis: classic seismology programs, compiled and callable from Python.

The programs (HASH, Hypoinverse, NonLinLoc, GrowClust and, when built,
HypoDD) are installed in ``aseis/bin`` and driven by the subpackages of the
same names, which read ObsPy objects and return ObsPy catalogs.
"""

__version__ = "0.0.0"

from aseis.core.programs import (  # noqa: E402
    ProgramError,
    ProgramNotFoundError,
    available_programs,
    program_path,
)
from aseis.core.velocity import VelocityModel  # noqa: E402

__all__ = [
    "ProgramError",
    "ProgramNotFoundError",
    "VelocityModel",
    "__version__",
    "available_programs",
    "program_path",
]
