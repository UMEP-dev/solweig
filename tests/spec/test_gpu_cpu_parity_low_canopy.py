"""GPU vs CPU parity for canopies without a trunk and for low canopies.

``SurfaceData.preprocess`` sets the trunk (TDSM) to NaN where a canopy has no
trunk (a trunk height of zero: a bush). The CPU path treats a NaN trunk as
"below the target" in the pergola test; the GPU shader used to skip such
canopies entirely (issue 16). Up to b105 the trunk was also set to NaN where
it was below ``min_object_height``, which with the default trunk ratio of
0.25 was every canopy below 4 m; since b106 a low trunk keeps its height. The
scenes in ``test_gpu_cpu_parity.py`` use 4-6 m canopies with trunks of 1 m or
more, so they cover neither case.

The scene mixes two canopies without a trunk, one low canopy with a low
trunk (3 m, trunk 0.75 m) and one taller canopy (5-6 m) next to buildings, so
the per-timestep shadows, the wall outputs (vegetation shadow on walls via
the propagated vegetation height) and the SVF are all exercised. Tolerances
are tight: both paths implement the same discrete ray march.
"""

from __future__ import annotations

import numpy as np
import pytest
import solweig
from solweig import SurfaceData

pytestmark = pytest.mark.slow

SHAPE = (60, 60)


def _scene():
    rng = np.random.default_rng(11)
    dsm = np.ones(SHAPE, dtype=np.float32) * 2.0
    dsm[15:30, 15:30] = 8.0
    dsm[35:50, 35:50] = 12.0
    cdsm = np.zeros(SHAPE, dtype=np.float32)
    # Low canopies
    cdsm[45:55, 5:15] = 1.5 + rng.uniform(0, 2, (10, 10)).astype(np.float32)
    cdsm[31:34, 18:28] = 2.0 + rng.uniform(0, 1.5, (3, 10)).astype(np.float32)
    cdsm[5:9, 40:44] = 3.0
    # Taller canopy
    cdsm[5:12, 5:12] = 5.0 + rng.uniform(0, 1, (7, 7)).astype(np.float32)
    # Trunk heights: a quarter of the canopy, and none under the first two
    # low canopies (bushes), which become NaN in preprocess.
    tdsm = cdsm * np.float32(0.25)
    tdsm[45:55, 5:15] = 0.0
    tdsm[31:34, 18:28] = 0.0
    s = SurfaceData(dsm=dsm, cdsm=cdsm, tdsm=tdsm, pixel_size=1.0)
    s.preprocess()
    assert s.tdsm is not None
    assert np.isnan(s.tdsm[45:55, 5:15]).all(), "canopies without a trunk must have NaN trunks"
    assert np.isfinite(s.tdsm[5:9, 40:44]).all(), "a low trunk must keep its height"
    return s


def _walls(dsm):
    """Simple wall rasters: wall height on the outer ring of each building,
    aspect pointing away from the building (radians)."""
    walls = np.zeros(SHAPE, dtype=np.float32)
    aspect = np.zeros(SHAPE, dtype=np.float32)
    for r0, r1, c0, c1 in ((15, 30, 15, 30), (35, 50, 35, 50)):
        h = float(dsm[r0, c0] - 2.0)
        walls[r0, c0:c1] = h
        aspect[r0, c0:c1] = 0.0
        walls[r1 - 1, c0:c1] = h
        aspect[r1 - 1, c0:c1] = np.pi
        walls[r0:r1, c0] = h
        aspect[r0:r1, c0] = 1.5 * np.pi
        walls[r0:r1, c1 - 1] = h
        aspect[r0:r1, c1 - 1] = 0.5 * np.pi
    return walls, aspect


def _shadows(s, walls, aspect, az, alt):
    from solweig import rustalgos

    bush = np.zeros(SHAPE, dtype=np.float32)
    return rustalgos.shadowing.calculate_shadows_wall_ht_25(
        az,
        alt,
        1.0,
        15.0,
        np.ascontiguousarray(s.dsm, dtype=np.float32),
        np.ascontiguousarray(s.cdsm, dtype=np.float32),
        np.ascontiguousarray(s.tdsm, dtype=np.float32),
        bush,
        walls,
        aspect,
    )


@pytest.mark.parametrize("az,alt", [(100.0, 20.0), (180.0, 55.0), (250.0, 35.0), (135.0, 70.0)])
def test_low_canopy_shadows_gpu_vs_cpu_match(az, alt):
    if not solweig.is_gpu_available():
        pytest.skip("GPU not available on this host")
    s = _scene()
    walls, aspect = _walls(s.dsm)

    solweig.enable_gpu()
    solweig.reset_gpu_metrics()
    gpu = _shadows(s, walls, aspect, az, alt)
    if solweig.gpu_dispatch_count() == 0:
        pytest.skip("GPU shadow dispatch never executed")
    solweig.disable_gpu()
    try:
        cpu = _shadows(s, walls, aspect, az, alt)
    finally:
        solweig.enable_gpu()

    for name in ("bldg_sh", "veg_sh", "veg_blocks_bldg_sh", "wall_sh", "wall_sun", "wall_sh_veg"):
        g, c = getattr(gpu, name), getattr(cpu, name)
        assert g is not None and c is not None, name
        np.testing.assert_allclose(g, c, atol=1e-4, err_msg=f"{name} differs (az={az}, alt={alt})")
    # The low canopies must actually cast shade on the CPU reference.
    assert (cpu.veg_sh[40:60, 0:20] < 0.5).any()


def test_low_canopy_svf_gpu_vs_cpu_match():
    if not solweig.is_gpu_available():
        pytest.skip("GPU not available on this host")

    solweig.enable_gpu()
    solweig.reset_gpu_metrics()
    s_gpu = _scene()
    s_gpu.compute_svf()
    if solweig.gpu_dispatch_count() == 0:
        pytest.skip("GPU SVF dispatch never executed")
    solweig.disable_gpu()
    try:
        s_cpu = _scene()
        s_cpu.compute_svf()
    finally:
        solweig.enable_gpu()

    for field in (
        "svf",
        "svf_veg",
        "svf_veg_north",
        "svf_veg_east",
        "svf_veg_south",
        "svf_veg_west",
        "svf_aveg",
        "svf_aveg_north",
        "svf_aveg_east",
        "svf_aveg_south",
        "svf_aveg_west",
    ):
        np.testing.assert_allclose(
            getattr(s_gpu.svf, field),
            getattr(s_cpu.svf, field),
            atol=1e-4,
            err_msg=f"{field} differs between GPU and CPU",
        )
