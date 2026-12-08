"""Nodata in a relative canopy raster means "no canopy", whatever the terrain elevation.

Up to b105 ``fill_nan`` filled NaN in the canopy and trunk layers with the
terrain elevation even when the layer held heights above ground (the default,
``cdsm_relative=True``). ``preprocess()`` then read the elevation as a canopy
height: on terrain at 50 m a nodata pixel became a 50 m canopy. A canopy whose
height was within 0.1 m of the elevation was set to the elevation.
"""

from __future__ import annotations

import numpy as np
import pytest
from solweig import SurfaceData

SHAPE = (20, 20)
ELEVATION = 50.0


def _surface(*, with_dem: bool, cdsm_relative: bool = True) -> SurfaceData:
    dem = np.full(SHAPE, ELEVATION, dtype=np.float32)
    dsm = dem.copy()
    dsm[2:5, 2:5] = ELEVATION + 10.0
    cdsm = np.zeros(SHAPE, dtype=np.float32)
    cdsm[10:14, 10:14] = 6.0  # trees
    cdsm[15:18, 2:6] = np.nan  # nodata
    cdsm[15:18, 10:14] = ELEVATION + 0.04  # a canopy height that happens to be close to the elevation
    cdsm[0, 15:18] = 0.05  # noise near the ground
    if not cdsm_relative:
        cdsm = np.where(np.isnan(cdsm), np.nan, cdsm + dem).astype(np.float32)
    return SurfaceData(
        dsm=dsm,
        dem=dem if with_dem else None,
        cdsm=cdsm,
        pixel_size=1.0,
        cdsm_relative=cdsm_relative,
        smooth_quantized_dem=False,
    )


@pytest.mark.parametrize("with_dem", [False, True])
def test_nodata_in_a_relative_canopy_raster_is_no_canopy(with_dem):
    surface = _surface(with_dem=with_dem)
    surface.preprocess()
    assert surface.cdsm is not None and surface.tdsm is not None
    assert np.isnan(surface.cdsm[15:18, 2:6]).all(), "a nodata pixel must not become a canopy"
    assert np.isnan(surface.tdsm[15:18, 2:6]).all()
    np.testing.assert_allclose(surface.cdsm[10:14, 10:14], ELEVATION + 6.0, atol=1e-4)
    np.testing.assert_allclose(surface.tdsm[10:14, 10:14], ELEVATION + 1.5, atol=1e-4)


@pytest.mark.parametrize("with_dem", [False, True])
def test_a_canopy_height_close_to_the_elevation_is_kept(with_dem):
    surface = _surface(with_dem=with_dem)
    surface.preprocess()
    assert surface.cdsm is not None
    np.testing.assert_allclose(surface.cdsm[15:18, 10:14], 2 * ELEVATION + 0.04, atol=1e-3)


@pytest.mark.parametrize("with_dem", [False, True])
def test_relative_canopy_noise_near_the_ground_is_removed(with_dem):
    surface = _surface(with_dem=with_dem)
    surface.preprocess()
    assert surface.cdsm is not None
    assert np.isnan(surface.cdsm[0, 15:18]).all()


def test_an_absolute_canopy_raster_is_still_filled_with_the_ground_level():
    """The absolute convention keeps its rule: NaN and near-ground values go to the base."""
    surface = _surface(with_dem=True, cdsm_relative=False)
    surface.fill_nan()
    assert surface.cdsm is not None
    np.testing.assert_allclose(surface.cdsm[15:18, 2:6], ELEVATION, atol=1e-5)
    np.testing.assert_allclose(surface.cdsm[0, 15:18], ELEVATION, atol=1e-5)
    np.testing.assert_allclose(surface.cdsm[10:14, 10:14], ELEVATION + 6.0, atol=1e-4)
