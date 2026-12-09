"""The 2026a ground scheme is initialised from the air temperature of the whole run.

The reference runner passes every row of its met file to the scheme
initialisation, so the initial deep-soil temperature follows the mean air
temperature of the whole period. Until b107 the package passed the first
simulated day only.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest
import solweig
from conftest import make_mock_svf
from solweig import Location, SurfaceData, Weather
from solweig.components import ground_scheme

pytestmark = pytest.mark.slow


def _surface() -> SurfaceData:
    shape = (24, 24)
    dsm = np.zeros(shape, dtype=np.float32)
    return SurfaceData(
        dsm=dsm,
        pixel_size=1.0,
        svf=make_mock_svf(shape),
        land_cover=np.zeros(shape, dtype=np.uint8),
        wall_height=np.zeros(shape, dtype=np.float32),
        wall_aspect=np.zeros(shape, dtype=np.float32),
    )


def test_initial_series_covers_every_timestep(tmp_path, monkeypatch):
    # Two night hours on each of two days, 10 degC on the first and 20 degC on the second.
    start = datetime(2024, 7, 15, 22, 0)
    temperatures = [10.0, 10.0, 20.0, 20.0]
    series = [
        Weather(datetime=start + timedelta(hours=i), ta=ta, rh=60.0, global_rad=0.0)
        for i, ta in enumerate(temperatures)
    ]
    assert series[0].datetime.date() != series[-1].datetime.date()

    seen: dict[str, list[float]] = {}
    original = ground_scheme.initiate_ground_scheme

    def capture(land_cover, materials, day_of_year, ta_series, latitude):
        seen["ta"] = [float(t) for t in ta_series]
        return original(land_cover, materials, day_of_year, ta_series, latitude)

    monkeypatch.setattr(ground_scheme, "initiate_ground_scheme", capture)

    solweig.calculate(
        _surface(),
        series,
        Location(latitude=57.7, longitude=12.0, utc_offset=1),
        output_dir=str(tmp_path),
        use_ground_scheme=True,
        use_outgoing_longwave=True,
    )

    assert seen["ta"] == temperatures
