from __future__ import annotations

import sys
from pathlib import Path

import pytest

_API = Path(__file__).resolve().parent
_SRC = _API.parent / "src"
for p in (_API.parent, _SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from api.generator import MockSeriesGenerator
from api.synthetic_train import score_hyperparameters, tune_hyperparameters
from evaluate.metrics import aggregate_metrics, evaluate
from data import Alert


def test_generator_episode_has_ground_truth_labels():
    names = ["s0", "s1"]
    bounds = {"s0": (-1.0, 1.0), "s1": (-1.0, 1.0)}
    _, gt = MockSeriesGenerator.episode_from_seed(42, 5000, names, bounds)
    kinds = {a.kind for a in gt}
    assert "spike" in kinds or "glitch" in kinds or "out-of-bound" in kinds
    assert all(a.sensorname in names for a in gt)


def test_tune_returns_best_hyperparameters():
    names = ["a", "b"]
    bounds = {"a": (-5.0, 5.0), "b": (-5.0, 5.0)}
    base = {
        "transformer": {"class": "high_pass", "params": {}},
        "models": {
            "out-of-bound": {"class": "bounds", "params": {"bounds": bounds}},
            "spike": {
                "class": "robust_rolling_lookahead",
                "params": {"window": 25, "sigma_cutoff": 3.0, "sensitivity": 1.5},
            },
            "glitch": {
                "class": "probabilistic_stuck",
                "params": {
                    "window_size": 15,
                    "expected_noise": 0.3,
                    "decision_threshold": 0.7,
                },
            },
        },
    }
    small_grid = {
        "models.spike.params.window": [21, 25],
        "models.glitch.params.decision_threshold": [0.65, 0.75],
    }
    out = tune_hyperparameters(
        base,
        seed=7,
        n_steps=800,
        sensor_names=names,
        bounds=bounds,
        window_size=40,
        stride=2,
        match_window=5,
        search_grid=small_grid,
    )
    assert "best_hyperparameters" in out
    assert out["best_f1"] >= 0.0
    assert len(out["trials"]) == 4


def test_score_produces_metrics():
    names = ["x"]
    bounds = {"x": (-10.0, 10.0)}
    base = {
        "transformer": {"class": "high_pass", "params": {}},
        "models": {
            "out-of-bound": {"class": "bounds", "params": {"bounds": bounds}},
            "spike": {
                "class": "robust_rolling_lookahead",
                "params": {"window": 25, "sigma_cutoff": 3.0, "sensitivity": 1.5},
            },
            "glitch": {
                "class": "probabilistic_stuck",
                "params": {
                    "window_size": 12,
                    "expected_noise": 0.3,
                    "decision_threshold": 0.7,
                },
            },
        },
    }
    m = score_hyperparameters(
        base,
        seed=1,
        n_steps=600,
        sensor_names=names,
        bounds=bounds,
        window_size=30,
        stride=2,
        match_window=3,
    )
    assert "summary" in m
    assert "F1" in m["summary"]
