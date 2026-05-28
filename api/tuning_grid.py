from __future__ import annotations

from typing import Any, Literal

import numpy as np

ParamKind = Literal["int", "float"]

TUNING_PARAM_SPECS: list[dict[str, Any]] = [
    {
        "key": "models.spike.params.window",
        "label": "Spike — окно",
        "kind": "int",
        "default": {"min": 21, "max": 31, "points": 3},
    },
    {
        "key": "models.spike.params.sigma_cutoff",
        "label": "Spike — sigma cutoff",
        "kind": "float",
        "default": {"min": 2.5, "max": 3.5, "points": 3},
    },
    {
        "key": "models.spike.params.sensitivity",
        "label": "Spike — sensitivity",
        "kind": "float",
        "default": {"min": 1.0, "max": 2.0, "points": 3},
    },
    {
        "key": "models.glitch.params.window_size",
        "label": "Glitch — размер окна",
        "kind": "int",
        "default": {"min": 10, "max": 20, "points": 3},
    },
    {
        "key": "models.glitch.params.decision_threshold",
        "label": "Glitch — порог",
        "kind": "float",
        "default": {"min": 0.6, "max": 0.8, "points": 3},
    },
    {
        "key": "models.glitch.params.expected_noise",
        "label": "Glitch — expected noise",
        "kind": "float",
        "default": {"min": 0.1, "max": 0.5, "points": 3},
    },
]

_SPEC_BY_KEY = {s["key"]: s for s in TUNING_PARAM_SPECS}


def default_tuning_ranges() -> dict[str, dict[str, int | float]]:
    return {s["key"]: dict(s["default"]) for s in TUNING_PARAM_SPECS}


def sample_range(
    min_v: float,
    max_v: float,
    points: int,
    *,
    kind: ParamKind = "float",
) -> list[int | float]:
    points = max(1, int(points))
    lo, hi = float(min_v), float(max_v)
    if lo > hi:
        lo, hi = hi, lo
    if points == 1:
        v: int | float = int(round(lo)) if kind == "int" else round(lo, 6)
        return [v]
    raw = np.linspace(lo, hi, points)
    if kind == "int":
        uniq = np.unique(np.round(raw).astype(int))
        return [int(x) for x in uniq]
    return [round(float(x), 6) for x in raw]


def ranges_to_search_grid(
    ranges: dict[str, dict[str, Any]],
    *,
    specs: list[dict[str, Any]] | None = None,
) -> dict[str, list[Any]]:
    specs = specs or TUNING_PARAM_SPECS
    grid: dict[str, list[Any]] = {}
    for spec in specs:
        key = spec["key"]
        if key not in ranges:
            continue
        row = ranges[key]
        grid[key] = sample_range(
            float(row["min"]),
            float(row["max"]),
            int(row["points"]),
            kind=spec["kind"],
        )
    return grid


def merge_saved_ranges(
    saved: dict[str, Any] | None,
) -> dict[str, dict[str, int | float]]:
    base = default_tuning_ranges()
    if not saved:
        return base
    for key, row in saved.items():
        if key not in _SPEC_BY_KEY or not isinstance(row, dict):
            continue
        base[key] = {
            "min": row.get("min", base[key]["min"]),
            "max": row.get("max", base[key]["max"]),
            "points": row.get("points", base[key]["points"]),
        }
    return base


def validate_ranges(
    ranges: dict[str, Any],
    *,
    base: dict[str, Any] | None = None,
) -> dict[str, dict[str, int | float]]:
    out = merge_saved_ranges(base)
    for key, row in ranges.items():
        if key not in _SPEC_BY_KEY:
            continue
        if not isinstance(row, dict):
            raise ValueError(f"Диапазон для {key} должен быть объектом")
        spec = _SPEC_BY_KEY[key]
        points = int(row.get("points", spec["default"]["points"]))
        if points < 1:
            raise ValueError(f"Число точек для {key} должно быть >= 1")
        min_v = float(row["min"])
        max_v = float(row["max"])
        if min_v > max_v:
            raise ValueError(f"min не может быть больше max для {key}")
        kind: ParamKind = spec["kind"]
        if kind == "int":
            min_v, max_v = int(round(min_v)), int(round(max_v))
        if key == "models.spike.params.window":
            if min_v < 3:
                raise ValueError("Spike window: min должен быть не меньше 3")
            if max_v < 3:
                raise ValueError("Spike window: max должен быть не меньше 3")
        if key == "models.glitch.params.expected_noise":
            if min_v <= 0 or max_v <= 0:
                raise ValueError("Glitch expected_noise: min и max должны быть > 0")
        out[key] = {"min": min_v, "max": max_v, "points": points}
    return out
