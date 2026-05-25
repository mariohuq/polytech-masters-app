from __future__ import annotations

import copy
import itertools
import sys
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from data import Alert, Observation, Window
from evaluate.metrics import aggregate_metrics, evaluate
from infer.implementation import CompositeDetect
from infer.types import Detect

from api.generator import MockSeriesGenerator
from api.model_factory import MODEL_CLASS_COMPOSITE, build_detect

DEFAULT_TUNING_GRID: dict[str, list[Any]] = {
    "models.spike.params.window": [21, 25, 31],
    "models.spike.params.sigma_cutoff": [2.5, 3.0, 3.5],
    "models.glitch.params.window_size": [10, 15, 20],
    "models.glitch.params.decision_threshold": [0.6, 0.7, 0.8],
}


def _set_nested(obj: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur: Any = obj
    for key in parts[:-1]:
        if key not in cur or not isinstance(cur[key], dict):
            cur[key] = {}
        cur = cur[key]
    cur[parts[-1]] = value


def iter_grid(
    base: dict[str, Any], grid: dict[str, list[Any]]
) -> Iterable[dict[str, Any]]:
    if not grid:
        yield copy.deepcopy(base)
        return
    keys = list(grid.keys())
    for combo in itertools.product(*(grid[k] for k in keys)):
        hp = copy.deepcopy(base)
        for k, v in zip(keys, combo):
            _set_nested(hp, k, v)
        yield hp


def _observations_from_matrix(
    values: np.ndarray,
    sensor_names: list[str],
    t0: datetime,
) -> list[Observation]:
    out: list[Observation] = []
    for t in range(values.shape[0]):
        ts = t0 + timedelta(seconds=t)
        out.append(
            Observation(
                timestamp=ts,
                sensor_names=sensor_names,
                values=values[t].astype(np.float32),
            )
        )
    return out


def _window_from_buffer(buf: deque[Observation]) -> Window:
    first = buf[0]
    timestamps = [o.timestamp for o in buf]
    stacked = np.stack([o.values for o in buf], axis=0)
    return Window(
        timestamps=timestamps,
        sensor_names=first.sensor_names,
        values=stacked,
    )


def run_detect_offline(
    detect: Detect,
    observations: list[Observation],
    *,
    window_size: int,
    stride: int,
) -> list[Alert]:
    """Синхронный прогон CompositeDetect с тем же буфером, что у Inferist."""
    buf: deque[Observation] = deque(maxlen=window_size)
    skip_n = 0
    alerts: list[Alert] = []
    for obs in observations:
        if skip_n > 0:
            skip_n -= 1
            continue
        buf.append(obs)
        if len(buf) < window_size:
            continue
        window = _window_from_buffer(buf)
        alerts.extend(detect(window))
        for _ in range(min(stride, len(buf))):
            buf.popleft()
        skip_n = max(0, stride - window_size)
    return alerts


def score_hyperparameters(
    hyperparams: dict[str, Any],
    *,
    seed: int,
    n_steps: int,
    sensor_names: list[str],
    bounds: dict[str, tuple[float, float]],
    window_size: int,
    stride: int,
    match_window: int,
    model_class: str = MODEL_CLASS_COMPOSITE,
) -> dict[str, Any]:
    values, ground_truth = MockSeriesGenerator.episode_from_seed(
        seed, n_steps, sensor_names, bounds
    )
    t0 = datetime(2020, 1, 1)
    observations = _observations_from_matrix(values, sensor_names, t0)
    detect = build_detect(model_class, hyperparams)
    if isinstance(detect, CompositeDetect):
        detect.is_fitted = False
    predicted = run_detect_offline(
        detect,
        observations,
        window_size=window_size,
        stride=stride,
    )
    per_group = evaluate(ground_truth, predicted, window=match_window)
    summary = aggregate_metrics(per_group)
    return {
        "summary": summary,
        "per_group": {
            f"{sensor}|{kind}": metrics
            for (sensor, kind), metrics in per_group.items()
        },
        "n_ground_truth": len(ground_truth),
        "n_predicted": len(predicted),
    }


def tune_hyperparameters(
    base_hyperparams: dict[str, Any],
    *,
    seed: int,
    n_steps: int,
    sensor_names: list[str],
    bounds: dict[str, tuple[float, float]],
    window_size: int,
    stride: int,
    match_window: int,
    search_grid: dict[str, list[Any]] | None = None,
    model_class: str = MODEL_CLASS_COMPOSITE,
) -> dict[str, Any]:
    grid = search_grid if search_grid is not None else DEFAULT_TUNING_GRID
    best_hp: dict[str, Any] | None = None
    best_score = -1.0
    best_metrics: dict[str, Any] | None = None
    trials: list[dict[str, Any]] = []

    for candidate in iter_grid(base_hyperparams, grid):
        metrics = score_hyperparameters(
            candidate,
            seed=seed,
            n_steps=n_steps,
            sensor_names=sensor_names,
            bounds=bounds,
            window_size=window_size,
            stride=stride,
            match_window=match_window,
            model_class=model_class,
        )
        f1 = metrics["summary"]["F1"]
        trials.append({"hyperparameters": candidate, "metrics": metrics})
        if f1 > best_score:
            best_score = f1
            best_hp = candidate
            best_metrics = metrics

    assert best_hp is not None and best_metrics is not None
    return {
        "best_hyperparameters": best_hp,
        "best_f1": best_score,
        "metrics": best_metrics,
        "trials": trials,
        "search_grid": grid,
    }
