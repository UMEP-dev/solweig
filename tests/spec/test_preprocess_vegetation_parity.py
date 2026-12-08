"""Vegetation layers from ``preprocess()`` against the reference runner's.

The function-level parity tests and the goldens pass their own canopy and
trunk arrays, so they do not see what ``SurfaceData.preprocess`` makes of the
rasters a user supplies. Here the same relative canopy raster goes two ways:

* through ``preprocess()`` and the CPU shadow path, and
* through the derivation in the reference ``Solweig_run.py``
  (``vegdsm + dsm``, ``vegdsm * trunkratio + dsm``, both cleared where they
  equal the DSM, and the bush layer from the two) into the reference
  ``shadowingfunction_wallheight_23``.

Up to b105 ``preprocess()`` removed every trunk below ``min_object_height``,
which shaded the ground under canopies lower than 4 m where the reference
leaves it sunlit (24 to 50 pixels on this scene).
"""

from __future__ import annotations

import numpy as np
import pytest
import solweig
from solweig import SurfaceData, rustalgos

from tests.reference_package import reference_module  # noqa: E402

_shadow_module = reference_module("util.SEBESOLWEIGCommonFiles.shadowingfunction_wallheight_23")

SHAPE = (60, 60)
TRUNK_RATIO = 0.25
MAX_HEIGHT = 15.0


def _rasters():
    """Flat ground at 2 m, two buildings, three low canopies and one taller one (heights above ground)."""
    rng = np.random.default_rng(11)
    dsm = np.ones(SHAPE, dtype=np.float32) * 2.0
    dsm[15:30, 15:30] = 8.0
    dsm[35:50, 35:50] = 12.0
    cdsm = np.zeros(SHAPE, dtype=np.float32)
    cdsm[45:55, 5:15] = 1.5 + rng.uniform(0, 2, (10, 10)).astype(np.float32)
    cdsm[31:34, 18:28] = 2.0 + rng.uniform(0, 1.5, (3, 10)).astype(np.float32)
    cdsm[5:9, 40:44] = 3.0
    cdsm[5:12, 5:12] = 5.0 + rng.uniform(0, 1, (7, 7)).astype(np.float32)
    return dsm, cdsm


def _walls(dsm):
    walls = np.zeros(SHAPE, dtype=np.float32)
    aspect = np.zeros(SHAPE, dtype=np.float32)
    for r0, r1, c0, c1 in ((15, 30, 15, 30), (35, 50, 35, 50)):
        h = float(dsm[r0, c0] - 2.0)
        walls[r0, c0:c1] = h
        walls[r1 - 1, c0:c1] = h
        aspect[r1 - 1, c0:c1] = np.pi
        walls[r0:r1, c0] = h
        aspect[r0:r1, c0] = 1.5 * np.pi
        walls[r0:r1, c1 - 1] = h
        aspect[r0:r1, c1 - 1] = 0.5 * np.pi
    return walls, aspect


def _runner_vegetation(dsm, cdsm):
    """Canopy, trunk and bush layers as ``Solweig_run.py`` derives them."""
    dsm64 = dsm.astype(np.float64)
    vegdsm = cdsm.astype(np.float64)
    vegdsm2 = vegdsm * TRUNK_RATIO
    vegdsm = vegdsm + dsm64
    vegdsm[vegdsm == dsm64] = 0
    vegdsm2 = vegdsm2 + dsm64
    vegdsm2[vegdsm2 == dsm64] = 0
    bush = np.logical_not(vegdsm2 * vegdsm) * vegdsm
    return vegdsm, vegdsm2, bush


@pytest.fixture(scope="module")
def scene():
    dsm, cdsm = _rasters()
    surface = SurfaceData(dsm=dsm.copy(), cdsm=cdsm.copy(), pixel_size=1.0, trunk_ratio=TRUNK_RATIO)
    surface.preprocess()
    walls, aspect = _walls(dsm)
    return dsm, cdsm, surface, walls, aspect


def test_low_trunks_keep_their_height(scene):
    dsm, cdsm, surface, _, _ = scene
    assert surface.tdsm is not None
    low = (cdsm > 0) & (cdsm * TRUNK_RATIO < surface.min_object_height)
    assert low.any()
    np.testing.assert_allclose(surface.tdsm[low], dsm[low] + cdsm[low] * TRUNK_RATIO, rtol=0, atol=1e-5)


@pytest.mark.parametrize(
    "azimuth,altitude",
    [(100.0, 20.0), (180.0, 55.0), (250.0, 35.0), (135.0, 70.0), (90.0, 10.0), (200.0, 80.0)],
)
def test_shadows_from_preprocessed_layers_match_the_runner_derivation(scene, azimuth, altitude):
    dsm, cdsm, surface, walls, aspect = scene
    assert surface.cdsm is not None and surface.tdsm is not None

    solweig.disable_gpu()
    try:
        ours = rustalgos.shadowing.calculate_shadows_wall_ht_25(
            azimuth,
            altitude,
            1.0,
            MAX_HEIGHT,
            np.ascontiguousarray(surface.dsm, dtype=np.float32),
            np.ascontiguousarray(surface.cdsm, dtype=np.float32),
            np.ascontiguousarray(surface.tdsm, dtype=np.float32),
            np.zeros(SHAPE, dtype=np.float32),
            walls,
            aspect,
        )
    finally:
        solweig.enable_gpu()

    vegdsm, vegdsm2, bush = _runner_vegetation(dsm, cdsm)
    reference = _shadow_module.shadowingfunction_wallheight_23(
        dsm.astype(np.float64),
        vegdsm,
        vegdsm2,
        azimuth,
        altitude,
        1.0,
        MAX_HEIGHT,
        bush,
        walls.astype(np.float64),
        aspect.astype(np.float64),
    )
    names = ("veg_sh", "bldg_sh", "veg_blocks_bldg_sh", "wall_sh", "wall_sun", "wall_sh_veg")
    for name, expected in zip(names, reference, strict=False):
        np.testing.assert_allclose(
            np.asarray(getattr(ours, name), dtype=np.float64),
            np.asarray(expected, dtype=np.float64),
            rtol=0,
            atol=1e-3,
            err_msg=f"{name} differs from the reference (azimuth {azimuth}, altitude {altitude})",
        )
    # The comparison must include vegetation shade.
    assert (np.asarray(ours.veg_sh) < 0.5).sum() > 100
