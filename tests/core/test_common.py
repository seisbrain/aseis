"""Tests of the shared Rust geometry bindings and the zero-copy contract."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from aseis._aseis import common


def test_inputs_are_not_copied():
    a = np.arange(5.0)
    assert common._data_address(a) == a.ctypes.data


def test_outputs_are_moved_not_copied():
    n, s = common.sdr_to_vectors(np.array([30.0]), np.array([60.0]), np.array([90.0]))
    for arr in (n, s):
        assert arr.flags.owndata is False
        assert arr.base is not None
    np.testing.assert_allclose(np.einsum("ij,ij->i", n, s), 0.0, atol=1e-12)


def test_auxiliary_plane():
    s, d, r = common.auxiliary_plane(np.array([30.0]), np.array([60.0]), np.array([90.0]))
    np.testing.assert_allclose([s[0], d[0], r[0]], [210.0, 30.0, 90.0], atol=1e-9)


def test_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        common.auxiliary_plane(np.zeros(2), np.zeros(3), np.zeros(2))


def test_wrong_dtype():
    with pytest.raises(TypeError):
        common.auxiliary_plane(np.zeros(2, dtype=np.int64), np.zeros(2), np.zeros(2))


@given(arrays(np.float64, st.integers(0, 50)))
def test_fuzz_never_crashes(x):
    s, d, r = common.auxiliary_plane(x, x, x)
    assert len(s) == len(d) == len(r) == len(x)
