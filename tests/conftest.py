"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from aseis.core.programs import available_programs
from aseis.testing import make_synthetic_dataset


def requires_reference(*programs: str):
    """Skip a test unless the named original (reference) programs are built."""
    have = set(available_programs())
    missing = [p for p in programs if p not in have]
    return pytest.mark.skipif(
        bool(missing),
        reason=f"reference programs not built: {missing} "
        "(run scripts/build_reference.sh and set ASEIS_BIN_DIR)",
    )


@pytest.fixture(scope="session")
def synthetic():
    """A small synthetic dataset with known hypocenters and mechanisms."""
    return make_synthetic_dataset()
