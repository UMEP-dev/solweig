"""
Low Sun Angle Handling Tests

Tests for numerical stability at sun altitudes < 3° where tan(zenith) → infinity.

The wall shade fraction (cylindric_wedge) is evaluated at every sun altitude
above the horizon, as in the reference; it tends to one at the horizon. Until
b107 it returned one below 3°. The comparison with the reference function is in
tests/spec/test_wall_shade_fraction_parity.py.

The Rust perez_v3 returns a uniform distribution below MIN_SUN_ELEVATION_DEG.
"""

import warnings

import numpy as np
import pytest
from solweig.constants import MIN_SUN_ELEVATION_DEG  # noqa: F401 - used in test
from solweig.physics.cylindric_wedge import cylindric_wedge
from solweig.rustalgos import pipeline


class TestCylindricWedgeLowSun:
    """Tests for cylindric_wedge at low sun angles."""

    def test_shade_fraction_rises_to_one_at_the_horizon(self):
        """F_sh is computed below 3°, grows as the sun sinks, and tends to one."""
        rows, cols = 50, 50
        svfalfa = np.full((rows, cols), 0.5, dtype=np.float32)  # Typical value

        means = []
        for altitude in [5.0, 2.9, 2.0, 1.0, 0.1, 0.001]:
            zenith_rad = (90 - altitude) * (np.pi / 180)
            result = cylindric_wedge(zenith_rad, svfalfa, rows, cols)
            assert np.all(np.isfinite(result))
            assert result.max() <= 1.0
            means.append(float(result.mean()))

        assert means == sorted(means), f"F_sh should grow as the sun sinks: {means}"
        assert means[1] < 0.999, "F_sh at 2.9° is computed, not set to one"
        assert means[-1] > 0.9999

    def test_no_jump_at_three_degrees(self):
        """F_sh is continuous across the former 3° limit."""
        svfalfa = np.random.default_rng(1).uniform(0.05, 1.4, (40, 40)).astype(np.float32)
        below = cylindric_wedge(np.deg2rad(90 - 2.99), svfalfa, 40, 40)
        above = cylindric_wedge(np.deg2rad(90 - 3.01), svfalfa, 40, 40)
        np.testing.assert_allclose(below, above, atol=5e-3)

    def test_fully_shaded_at_and_below_the_horizon(self):
        """With the sun at or below the horizon the limit value one is returned."""
        svfalfa = np.full((10, 10), 0.5, dtype=np.float32)
        for altitude in [0.0, -1.0, -20.0]:
            result = cylindric_wedge(np.deg2rad(90 - altitude), svfalfa, 10, 10)
            assert np.allclose(result, 1.0)

    def test_normal_calculation_above_threshold(self):
        """Normal calculation should occur when sun altitude >= 3°."""
        rows, cols = 50, 50
        svfalfa = np.full((rows, cols), 0.5, dtype=np.float32)

        # Test at altitudes above threshold
        for altitude in [3.0, 5.0, 10.0, 45.0]:
            zenith_rad = (90 - altitude) * (np.pi / 180)
            result = cylindric_wedge(zenith_rad, svfalfa, rows, cols)

            # Should have values between 0 and 1, not all 1s
            assert result.min() >= 0.0
            assert result.max() <= 1.0
            # At reasonable sun angles with uniform svfalfa, shouldn't be all ones
            if altitude >= 10:
                assert result.mean() < 0.99, f"At altitude {altitude}°, should have some sunlit walls"

    def test_no_overflow_warnings_at_edge(self):
        """No overflow warnings should occur at the 3° boundary."""
        rows, cols = 100, 100
        svfalfa = np.random.uniform(0.1, 1.0, (rows, cols)).astype(np.float32)

        # Test at and near the threshold
        for altitude in [0.001, 0.1, 1.0, 2.9, 3.0, 3.1]:
            zenith_rad = (90 - altitude) * (np.pi / 180)

            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                result = cylindric_wedge(zenith_rad, svfalfa, rows, cols)

                # Filter for overflow warnings
                overflow_warnings = [x for x in w if "overflow" in str(x.message).lower()]
                assert len(overflow_warnings) == 0, f"Overflow at altitude {altitude}°: {overflow_warnings}"

            # Result should be valid (no NaN or Inf)
            assert np.all(np.isfinite(result)), f"Non-finite values at altitude {altitude}°"


class TestPerezLowSun:
    """Tests for Rust perez_v3 at low sun angles.

    The Rust port includes guards that return a uniform distribution when
    sun altitude < 3° or diffuse radiation < 10 W/m². These guards prevent
    NaN/Inf from tan(zenith) → infinity near the horizon.
    """

    def test_returns_uniform_distribution_below_threshold(self):
        """Rust Perez should return uniform sky distribution when altitude < 3°."""
        jday = 182

        for altitude in [0.5, 1.0, 2.0, 2.9]:
            zenith = 90 - altitude
            rs_lv = np.asarray(pipeline.perez_v3_py(zenith, 180.0, 100.0, 500.0, jday, 1))
            std_dev = np.std(rs_lv[:, 2])
            assert std_dev < 1e-6, f"At altitude {altitude}°, distribution should be uniform (std={std_dev:.8f})"

    def test_normal_calculation_above_threshold(self):
        """Normal Perez calculation should occur when altitude >= 3°."""
        zenith = 90 - 30  # 30° altitude
        rs_lv = np.asarray(pipeline.perez_v3_py(zenith, 180.0, 200.0, 600.0, 182, 1))
        std_dev = np.std(rs_lv[:, 2])
        assert std_dev > 1e-6, (
            f"At 30° altitude with radiation, should have anisotropic distribution (std={std_dev:.8f})"
        )

    def test_no_nan_or_inf_at_boundary(self):
        """No NaN or Inf values at the 3° boundary."""
        for altitude in [2.9, 3.0, 3.1]:
            zenith = 90 - altitude
            rs_lv = np.asarray(pipeline.perez_v3_py(zenith, 180.0, 100.0, 300.0, 182, 1))
            assert np.all(np.isfinite(rs_lv)), f"Non-finite values at altitude {altitude}°"

    def test_returns_uniform_for_very_low_diffuse(self):
        """Rust Perez should return uniform when diffuse radiation < 10 W/m²."""
        zenith = 90 - 45  # 45° altitude
        rs_lv = np.asarray(pipeline.perez_v3_py(zenith, 180.0, 5.0, 800.0, 182, 1))
        std_dev = np.std(rs_lv[:, 2])
        assert std_dev < 1e-6, f"With radD=5, distribution should be uniform (std={std_dev:.8f})"


class TestConstantConsistency:
    """MIN_SUN_ELEVATION_DEG sizes the tile shadow buffer and limits the Perez model."""

    def test_constant_value(self):
        assert MIN_SUN_ELEVATION_DEG == 3.0


class TestCylindricWedgeRust:
    """Tests that Rust cylindric_wedge matches Python reference implementation."""

    def test_matches_python_reference(self):
        """Rust output matches Python for a range of sun angles."""
        from solweig.rustalgos import sky as rust_sky

        rows, cols = 50, 50
        rng = np.random.default_rng(42)
        svfalfa = rng.uniform(0.1, 1.0, (rows, cols)).astype(np.float32)

        for altitude in [0.1, 1.0, 2.0, 2.9, 5.0, 15.0, 30.0, 45.0, 60.0, 85.0]:
            zen_rad = (90 - altitude) * (np.pi / 180)
            py_result = cylindric_wedge(zen_rad, svfalfa, rows, cols)
            rs_result = rust_sky.cylindric_wedge(float(zen_rad), svfalfa)

            np.testing.assert_allclose(
                rs_result,
                py_result,
                rtol=2e-5,
                atol=1e-5,
                err_msg=f"Rust/Python mismatch at altitude {altitude}°",
            )

    def test_fully_shaded_at_and_below_the_horizon(self):
        """Rust returns one, and no NaN, with the sun at or below the horizon."""
        from solweig.rustalgos import sky as rust_sky

        svfalfa = np.full((10, 10), 0.5, dtype=np.float32)

        for altitude in [0.0, -1.0, -20.0]:
            zen_rad = (90 - altitude) * (np.pi / 180)
            rs_result = rust_sky.cylindric_wedge(float(zen_rad), svfalfa)

            assert np.allclose(rs_result, 1.0), f"Rust should return all 1.0 at altitude {altitude}°"

    def test_no_jump_at_three_degrees(self):
        """Rust F_sh is continuous across the former 3° limit and matches Python on both sides."""
        from solweig.rustalgos import sky as rust_sky

        svfalfa = np.random.default_rng(2).uniform(0.05, 1.4, (10, 10)).astype(np.float32)

        zen_below = (90 - 2.99) * (np.pi / 180)
        zen_above = (90 - 3.01) * (np.pi / 180)
        rs_below = rust_sky.cylindric_wedge(float(zen_below), svfalfa)
        rs_above = rust_sky.cylindric_wedge(float(zen_above), svfalfa)
        assert rs_below.mean() < 0.999
        np.testing.assert_allclose(rs_below, rs_above, atol=5e-3)
        np.testing.assert_allclose(rs_below, cylindric_wedge(zen_below, svfalfa, 10, 10), rtol=2e-5, atol=1e-5)
        np.testing.assert_allclose(rs_above, cylindric_wedge(zen_above, svfalfa, 10, 10), rtol=2e-5, atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
