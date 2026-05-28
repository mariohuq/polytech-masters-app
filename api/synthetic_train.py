from __future__ import annotations

import copy
import itertools
import sys
from collections import deque
from collections.abc import Iterable, Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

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

SearchMethod = Literal["grid", "random"]

DEFAULT_TUNING_GRID: dict[str, list[Any]] = {
    "models.spike.params.window": [21, 25, 31],
    "models.spike.params.sigma_cutoff": [2.5, 3.0, 3.5],
    "models.spike.params.sensitivity": [1.0, 1.5, 2.0],
    "models.glitch.params.window_size": [10, 15, 20],
    "models.glitch.params.decision_threshold": [0.6, 0.7, 0.8],
    "models.glitch.params.expected_noise": [0.1, 0.3, 0.5],
}

_SYNTHETIC_T0 = datetime(2020, 1, 1)


def _set_nested(obj: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur: Any = obj
    for key in parts[:-1]:
        if key not in cur or not isinstance(cur[key], dict):
            cur[key] = {}
        cur = cur[key]
    cur[parts[-1]] = value


def count_grid_combinations(grid: dict[str, list[Any]]) -> int:
    if not grid:
        return 1
    n = 1
    for values in grid.values():
        n *= max(1, len(values))
    return n


def iter_grid(
    base: dict[str, Any], grid: dict[str, list[Any]]
) -> Iterator[dict[str, Any]]:
    if not grid:
        yield copy.deepcopy(base)
        return
    keys = list(grid.keys())
    for combo in itertools.product(*(grid[k] for k in keys)):
        hp = copy.deepcopy(base)
        for k, v in zip(keys, combo):
            _set_nested(hp, k, v)
        yield hp


def iter_random_grid(
    base: dict[str, Any],
    grid: dict[str, list[Any]],
    n_trials: int,
    rng: np.random.Generator,
) -> Iterator[dict[str, Any]]:
    """Случайная выборка комбинаций: по одному значению из списка на каждый ключ."""
    if not grid:
        yield copy.deepcopy(base)
        return
    keys = list(grid.keys())
    for _ in range(max(1, n_trials)):
        hp = copy.deepcopy(base)
        for k in keys:
            choices = grid[k]
            if not choices:
                continue
            _set_nested(hp, k, choices[int(rng.integers(0, len(choices)))])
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


def prepare_labelled_episode(
    *,
    seed: int,
    n_steps: int,
    sensor_names: list[str],
    bounds: dict[str, tuple[float, float]],
) -> tuple[list[Alert], list[Observation]]:
    """Один раз сгенерировать синтетику и истинные метки для всех trials."""
    values, ground_truth = MockSeriesGenerator.episode_from_seed(
        seed, n_steps, sensor_names, bounds
    )
    observations = _observations_from_matrix(values, sensor_names, _SYNTHETIC_T0)
    return ground_truth, observations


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


def score_on_labelled_episode(
    hyperparams: dict[str, Any],
    *,
    ground_truth: list[Alert],
    observations: list[Observation],
    window_size: int,
    stride: int,
    match_window: int,
    model_class: str = MODEL_CLASS_COMPOSITE,
) -> dict[str, Any]:
    detect = build_detect(model_class, hyperparams)
    if isinstance(detect, CompositeDetect):
        detect.is_fitted = False
        detect._call_count = 0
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
    ground_truth, observations = prepare_labelled_episode(
        seed=seed,
        n_steps=n_steps,
        sensor_names=sensor_names,
        bounds=bounds,
    )
    return score_on_labelled_episode(
        hyperparams,
        ground_truth=ground_truth,
        observations=observations,
        window_size=window_size,
        stride=stride,
        match_window=match_window,
        model_class=model_class,
    )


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
    search_method: SearchMethod = "random",
    n_trials: int = 32,
    tuning_seed: int | None = None,
    ground_truth: list[Alert] | None = None,
    observations: list[Observation] | None = None,
) -> dict[str, Any]:
    grid = search_grid if search_grid is not None else DEFAULT_TUNING_GRID
    grid_size = count_grid_combinations(grid)

    if ground_truth is None or observations is None:
        ground_truth, observations = prepare_labelled_episode(
            seed=seed,
            n_steps=n_steps,
            sensor_names=sensor_names,
            bounds=bounds,
        )

    if search_method == "grid":
        candidates = list(iter_grid(base_hyperparams, grid))
    else:
        rng = np.random.default_rng(
            tuning_seed if tuning_seed is not None else int(seed)
        )
        candidates = list(
            iter_random_grid(base_hyperparams, grid, n_trials, rng)
        )

    best_hp: dict[str, Any] | None = None
    best_score = -1.0
    best_metrics: dict[str, Any] | None = None
    trials: list[dict[str, Any]] = []

    for candidate in candidates:
        metrics = score_on_labelled_episode(
            candidate,
            ground_truth=ground_truth,
            observations=observations,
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
        "search_method": search_method,
        "n_trials": len(trials),
        "grid_size": grid_size,
    }
