from __future__ import annotations

import sys
from pathlib import Path

_API = Path(__file__).resolve().parent
for p in (_API.parent, _API.parent / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from api.tuning_grid import (
    TUNING_PARAM_SPECS,
    ranges_to_search_grid,
    sample_range,
    validate_ranges,
)


def test_sample_range_int_unique():
    vals = sample_range(21, 31, 5, kind="int")
    assert vals[0] >= 21
    assert vals[-1] <= 31
    assert len(vals) >= 2


def test_ranges_to_search_grid():
    ranges = {
        "models.spike.params.window": {"min": 20, "max": 22, "points": 3},
    }
    grid = ranges_to_search_grid(ranges)
    assert "models.spike.params.window" in grid
    assert len(grid["models.spike.params.window"]) == 3


def test_tuning_specs_include_sensitivity_and_expected_noise():
    keys = {s["key"] for s in TUNING_PARAM_SPECS}
    assert "models.spike.params.sensitivity" in keys
    assert "models.glitch.params.expected_noise" in keys


def test_validate_ranges_rejects_bad_points():
    try:
        validate_ranges(
            {"models.spike.params.window": {"min": 1, "max": 2, "points": 0}}
        )
        assert False
    except ValueError:
        pass
