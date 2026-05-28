from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from data import Window
from infer.implementation import CompositeDetect
from infer.types import Detector, Transformer


class _IdentityTransformer(Transformer):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X

    def fit_transform(self, X, y=None):
        return X


class _AllOnesDetector(Detector):
    """Predicts 1 for every (t, s) cell so we can count emissions deterministically."""

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.ones_like(X, dtype=int)


class _CountingFitDetector(Detector):
    def __init__(self) -> None:
        self.fit_count = 0

    def fit(self, X, y=None):
        self.fit_count += 1
        return self

    def predict(self, X):
        return np.zeros_like(X, dtype=int)


def _make_window(n_ts: int, sensors: list[str]) -> Window:
    t0 = datetime(2024, 1, 1)
    timestamps = [t0 + timedelta(seconds=i) for i in range(n_ts)]
    values = np.arange(n_ts * len(sensors), dtype=np.float32).reshape(n_ts, len(sensors))
    return Window(timestamps=timestamps, sensor_names=sensors, values=values)


def test_refit_every_three_windows():
    sensors = ["a"]
    window = _make_window(5, sensors)
    counter = _CountingFitDetector()
    detect = CompositeDetect(
        transformer=_IdentityTransformer(),
        models={"spike": counter},
        refit_every=3,
    )
    for _ in range(7):
        list(detect(window))
    assert counter.fit_count == 3


def test_emit_last_n_caps_alerts_per_window():
    sensors = ["a", "b"]
    window = _make_window(50, sensors)
    detect = CompositeDetect(
        transformer=_IdentityTransformer(),
        models={"spike": _AllOnesDetector(), "glitch": _AllOnesDetector()},
        emit_last_n=2,
    )
    alerts = list(detect(window))
    # 2 (edge timestamps) * 2 sensors * 2 kinds = 8 alerts
    assert len(alerts) == 8
    edge_ts = set(window.timestamps[-2:])
    assert {a.timestamp for a in alerts} == edge_ts


def test_emit_last_n_default_is_one():
    sensors = ["a", "b", "c"]
    window = _make_window(10, sensors)
    detect = CompositeDetect(
        transformer=_IdentityTransformer(),
        models={"spike": _AllOnesDetector()},
    )
    alerts = list(detect(window))
    # 1 ts * 3 sensors * 1 kind = 3
    assert len(alerts) == 3
    assert all(a.timestamp == window.timestamps[-1] for a in alerts)


def test_emit_carries_values_snapshot():
    sensors = ["a", "b"]
    window = _make_window(5, sensors)
    detect = CompositeDetect(
        transformer=_IdentityTransformer(),
        models={"spike": _AllOnesDetector()},
        emit_last_n=1,
    )
    alerts = list(detect(window))
    assert len(alerts) == 2
    last_row_values = {
        sensors[j]: float(window.values[-1, j]) for j in range(len(sensors))
    }
    for a in alerts:
        assert dict(a.values) == last_row_values


class _DemeaningTransformer(Transformer):
    """Имитация high-pass: вычитаем среднее по столбцу. После него вне-границ исчезает."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return arr - arr.mean(axis=0, keepdims=True)

    def fit_transform(self, X, y=None):
        return self.transform(X)


class _BoundsDetector(Detector):
    """Тривиальная имитация BoundsDetector: 1 если |x| > 1."""

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        arr = np.asarray(X)
        return (np.abs(arr) > 1.0).astype(int)


def test_setstate_backfills_use_transformer_for_legacy_pkls():
    """Старые pkl без `use_transformer` должны не падать и подцеплять корректные дефолты."""
    # имитируем pickle: __new__ без __init__, затем __setstate__ со старой схемой
    legacy = CompositeDetect.__new__(CompositeDetect)
    legacy_state = {
        "transformer": _IdentityTransformer(),
        "models": {
            "out-of-bound": _AllOnesDetector(),
            "spike": _AllOnesDetector(),
        },
        "is_fitted": False,
    }
    legacy.__setstate__(legacy_state)
    assert legacy.use_transformer == {"out-of-bound": False, "spike": True}
    assert legacy.emit_last_n == 1


def test_use_transformer_false_passes_raw_values_to_detector():
    """Регрессия: out-of-bound должен видеть сырые значения, иначе detrend убирает DC."""
    sensors = ["a"]
    t0 = datetime(2024, 1, 1)
    timestamps = [t0 + timedelta(seconds=i) for i in range(8)]
    # Сигнал стабильно -21 — далеко за границей |x|<=1. После demean он 0 — внутри границ.
    values = np.full((8, 1), -21.0, dtype=np.float32)
    window = Window(timestamps=timestamps, sensor_names=sensors, values=values)

    # Без отключения transformer — алертов нет (signal становится 0)
    silent = CompositeDetect(
        transformer=_DemeaningTransformer(),
        models={"out-of-bound": _BoundsDetector()},
        emit_last_n=1,
    )
    assert list(silent(window)) == []

    # С use_transformer=False для out-of-bound — алерты есть на сырых -21
    firing = CompositeDetect(
        transformer=_DemeaningTransformer(),
        models={"out-of-bound": _BoundsDetector()},
        emit_last_n=1,
        use_transformer={"out-of-bound": False},
    )
    alerts = list(firing(window))
    assert len(alerts) == 1
    assert alerts[0].kind == "out-of-bound"
    assert alerts[0].sensorname == "a"
