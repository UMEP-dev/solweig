"""Wall shade fraction against the reference ``cylindric_wedge``, low sun included.

The reference evaluates the formula at every sun altitude above the horizon.
Until b107 the package returned one below 3 degrees.
"""

from __future__ import annotations

import numpy as np
import pytest
from solweig.physics.cylindric_wedge import cylindric_wedge
from solweig.rustalgos import sky as rust_sky

from tests.reference_package import reference_module

_reference = reference_module("functions.SOLWEIGpython.cylindric_wedge")

ALTITUDES = [0.05, 0.5, 1.0, 2.0, 2.99, 3.0, 5.0, 20.0, 45.0, 70.0]


@pytest.fixture(scope="module")
def svfalfa():
    # svfalfa = arcsin(exp(log(1 - svf_buildings) / 2)), between 0 and pi/2.
    return np.random.default_rng(7).uniform(0.02, 1.5, (60, 60)).astype(np.float32)


@pytest.mark.parametrize("altitude", ALTITUDES)
def test_rust_matches_reference(svfalfa, altitude):
    zen = float(np.deg2rad(90.0 - altitude))
    expected = _reference.cylindric_wedge(zen, svfalfa.astype(np.float64), *svfalfa.shape)
    assert np.all(np.isfinite(expected))
    got = rust_sky.cylindric_wedge(zen, svfalfa)
    np.testing.assert_allclose(got, expected, rtol=0, atol=2e-4)


@pytest.mark.parametrize("altitude", ALTITUDES)
def test_python_matches_reference(svfalfa, altitude):
    zen = float(np.deg2rad(90.0 - altitude))
    expected = _reference.cylindric_wedge(zen, svfalfa.astype(np.float64), *svfalfa.shape)
    got = cylindric_wedge(zen, svfalfa, *svfalfa.shape)
    np.testing.assert_allclose(got, expected, rtol=0, atol=2e-4)
