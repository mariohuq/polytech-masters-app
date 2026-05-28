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
from api.synthetic_train import (
    count_grid_combinations,
    score_hyperparameters,
    tune_hyperparameters,
)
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
        search_method="grid",
    )
    assert "best_hyperparameters" in out
    assert out["best_f1"] >= 0.0
    assert len(out["trials"]) == 4
    assert out["search_method"] == "grid"


def test_random_search_samples_n_trials():
    names = ["a"]
    bounds = {"a": (-5.0, 5.0)}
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
    grid = {
        "models.spike.params.window": [21, 25, 31],
        "models.glitch.params.decision_threshold": [0.6, 0.7, 0.8],
    }
    n_trials = 5
    out = tune_hyperparameters(
        base,
        seed=3,
        n_steps=400,
        sensor_names=names,
        bounds=bounds,
        window_size=30,
        stride=2,
        match_window=3,
        search_grid=grid,
        search_method="random",
        n_trials=n_trials,
        tuning_seed=99,
    )
    assert len(out["trials"]) == n_trials
    assert out["search_method"] == "random"
    assert out["grid_size"] == count_grid_combinations(grid)


def test_labelled_episode_reused_across_trials(monkeypatch):
    names = ["x"]
    bounds = {"x": (-10.0, 10.0)}
    calls = {"n": 0}

    import api.synthetic_train as st

    real_prepare = st.prepare_labelled_episode

    def counting_prepare(**kwargs):
        calls["n"] += 1
        return real_prepare(**kwargs)

    monkeypatch.setattr(st, "prepare_labelled_episode", counting_prepare)
    tune_hyperparameters(
        {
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
        },
        seed=1,
        n_steps=300,
        sensor_names=names,
        bounds=bounds,
        window_size=25,
        stride=2,
        match_window=3,
        search_grid={"models.spike.params.window": [21, 25]},
        search_method="random",
        n_trials=4,
    )
    assert calls["n"] == 1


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


def test_spike_window_below_three_does_not_crash():
    """Подбор мог выставить window=1; детектор должен поднять до 3 и не падать."""
    names = ["x"]
    bounds = {"x": (-10.0, 10.0)}
    base = {
        "transformer": {"class": "high_pass", "params": {}},
        "models": {
            "out-of-bound": {"class": "bounds", "params": {"bounds": bounds}},
            "spike": {
                "class": "robust_rolling_lookahead",
                "params": {"window": 1, "sigma_cutoff": 3.0, "sensitivity": 1.5},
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
        seed=3,
        n_steps=400,
        sensor_names=names,
        bounds=bounds,
        window_size=30,
        stride=2,
        match_window=3,
    )
    assert m["n_predicted"] >= 0
