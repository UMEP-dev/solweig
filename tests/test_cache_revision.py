"""A vegetated SVF cache written before a result-changing fix is recomputed.

Up to 0.1.0b104 the GPU shadow shader dropped vegetation shadow that the CPU
path casts (issue 16), so a vegetated SVF cache written on the GPU holds wrong
``svf_veg*`` fields. The cache metadata carries a revision, compared only for
caches computed with vegetation.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from solweig.cache import (
    CACHE_VERSION,
    CacheMetadata,
    compare_prepare_fingerprints,
    compute_prepare_fingerprint,
    validate_cache,
)

SHAPE = (40, 40)


def _rasters():
    rng = np.random.default_rng(5)
    dsm = rng.uniform(0.0, 20.0, SHAPE).astype(np.float32)
    cdsm = rng.uniform(0.0, 8.0, SHAPE).astype(np.float32)
    return dsm, cdsm, (cdsm * 0.25).astype(np.float32)


def _save_with_revision(meta: CacheMetadata, revision: str, directory) -> None:
    dataclasses.replace(meta, version=revision).save(directory)


def test_vegetated_svf_cache_of_an_older_revision_is_stale(tmp_path):
    dsm, cdsm, tdsm = _rasters()
    _save_with_revision(CacheMetadata.from_arrays(dsm, 1.0, cdsm, tdsm), "1.0", tmp_path)
    assert not validate_cache(tmp_path, dsm, 1.0, cdsm, tdsm)


def test_vegetated_svf_cache_of_the_current_revision_validates(tmp_path):
    dsm, cdsm, tdsm = _rasters()
    CacheMetadata.from_arrays(dsm, 1.0, cdsm, tdsm).save(tmp_path)
    loaded = CacheMetadata.load(tmp_path)
    assert loaded is not None and loaded.version == CACHE_VERSION
    assert validate_cache(tmp_path, dsm, 1.0, cdsm, tdsm)


def test_svf_cache_without_vegetation_validates_across_revisions(tmp_path):
    dsm, _, _ = _rasters()
    _save_with_revision(CacheMetadata.from_arrays(dsm, 1.0), "1.0", tmp_path)
    assert validate_cache(tmp_path, dsm, 1.0)


def test_wall_cache_validates_across_revisions(tmp_path):
    """Wall caches record the canopy hash and no trunk hash."""
    dsm, cdsm, _ = _rasters()
    _save_with_revision(CacheMetadata.from_arrays(dsm, 1.0, cdsm), "1.0", tmp_path)
    assert validate_cache(tmp_path, dsm, 1.0, cdsm)


def test_metadata_without_a_version_key_counts_as_the_first_revision(tmp_path):
    dsm, cdsm, tdsm = _rasters()
    data = CacheMetadata.from_arrays(dsm, 1.0, cdsm, tdsm).to_dict()
    del data["version"]
    assert CacheMetadata.from_dict(data).version == "1.0"


def test_a_prepare_fingerprint_written_before_the_revision_does_not_match():
    """The prepare() fast path skips cache validation, so a fingerprint written
    up to 0.1.0b104 (version "1") must force one full prepare()."""
    current = compute_prepare_fingerprint({"dsm": None}, {"pixel_size": 1.0})
    written_by_b104 = {**current, "version": "1"}
    assert compare_prepare_fingerprints(current, current) == []
    assert compare_prepare_fingerprints(written_by_b104, current) != []
