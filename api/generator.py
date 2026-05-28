from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from data import Alert, AlertKind

# Диапазон значений mock-ряда (по умолчанию крупнее, чем N(0,1) random walk).
MOCK_VALUE_MIN = -30.0
MOCK_VALUE_MAX = 30.0


@dataclass(frozen=True)
class GeneratorConfig:
    seed: int
    n_features: int
    step_sigma: float
    spike_prob: float
    spike_scale: float
    plateau_prob: float
    plateau_len: int


class MockSeriesGenerator:
    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        cfg = self._draw_config(rng)

        self.n_features = cfg.n_features
        self.step_sigma = cfg.step_sigma
        self.spike_prob = cfg.spike_prob
        self.spike_scale = cfg.spike_scale
        self.plateau_prob = cfg.plateau_prob
        self.plateau_len = cfg.plateau_len

        self._rng = rng
        self._state = self._rng.uniform(
            MOCK_VALUE_MIN * 0.5, MOCK_VALUE_MAX * 0.5, size=self.n_features
        )
        self._plateau_left = 0
        self._plateau_value: np.ndarray | None = None
        self._step = 0
        self._last_step_events: list[tuple[AlertKind, list[int]]] = []
        self._oob_active: set[str] = set()

    @staticmethod
    def _draw_config(rng: np.random.Generator) -> GeneratorConfig:
        return GeneratorConfig(
            seed=-1,
            n_features=2 + int(rng.integers(0, 3)),
            step_sigma=float(rng.uniform(0.4, 1.2)),
            spike_prob=float(rng.uniform(0.01, 0.04)),
            spike_scale=float(rng.uniform(5.0, 12.0)),
            plateau_prob=float(rng.uniform(0.005, 0.02)),
            plateau_len=int(rng.integers(15, 40)),
        )

    @classmethod
    def config_from_seed(cls, seed: int) -> GeneratorConfig:
        rng = np.random.default_rng(seed)
        drawn = cls._draw_config(rng)
        return GeneratorConfig(
            seed=seed,
            n_features=drawn.n_features,
            step_sigma=drawn.step_sigma,
            spike_prob=drawn.spike_prob,
            spike_scale=drawn.spike_scale,
            plateau_prob=drawn.plateau_prob,
            plateau_len=drawn.plateau_len,
        )

    @classmethod
    def from_config(cls, cfg: GeneratorConfig) -> MockSeriesGenerator:
        gen = object.__new__(cls)
        gen.seed = int(cfg.seed)
        gen.n_features = int(cfg.n_features)
        gen.step_sigma = float(cfg.step_sigma)
        gen.spike_prob = float(cfg.spike_prob)
        gen.spike_scale = float(cfg.spike_scale)
        gen.plateau_prob = float(cfg.plateau_prob)
        gen.plateau_len = int(cfg.plateau_len)
        gen._rng = np.random.default_rng(gen.seed)
        gen._state = gen._rng.uniform(
            MOCK_VALUE_MIN * 0.5, MOCK_VALUE_MAX * 0.5, size=gen.n_features
        )
        gen._plateau_left = 0
        gen._plateau_value = None
        gen._step = 0
        gen._last_step_events = []
        gen._oob_active = set()
        return gen

    def describe(self) -> dict:
        return asdict(self.config_from_seed(self.seed))

    def _clamp(self, values: np.ndarray) -> np.ndarray:
        return np.clip(values, MOCK_VALUE_MIN, MOCK_VALUE_MAX)

    def next_row(self) -> np.ndarray:
        events: list[tuple[AlertKind, list[int]]] = []
        all_idx = list(range(self.n_features))

        if self._plateau_left > 0 and self._plateau_value is not None:
            self._plateau_left -= 1
            self._step += 1
            self._last_step_events = events
            return self._clamp(self._plateau_value.copy())

        step = self._rng.normal(scale=self.step_sigma, size=self.n_features)
        self._state = self._clamp(self._state + step)

        output = self._state.copy()
        if self._rng.random() < self.spike_prob:
            output = self._clamp(
                output
                + self._rng.normal(scale=self.spike_scale, size=self.n_features)
            )
            events.append(("spike", all_idx))

        if self._rng.random() < self.plateau_prob:
            self._plateau_value = self._state.copy()
            self._plateau_left = self.plateau_len - 1
            events.append(("glitch", all_idx))

        self._step += 1
        self._last_step_events = events
        return self._clamp(output)

    @property
    def step(self) -> int:
        return self._step

    def step_ground_truth(
        self,
        sensor_names: list[str],
        values: np.ndarray,
        bounds: dict[str, tuple[float, float]] | None = None,
    ) -> list[tuple[str, AlertKind]]:
        """
        Метки на текущем такте: начало зависания (glitch), выброс (spike),
        первый выход за границы (out-of-bound).
        """
        labels: list[tuple[str, AlertKind]] = []
        n_out = min(len(sensor_names), int(values.shape[0]))

        for kind, indices in self._last_step_events:
            for j in indices:
                if j < n_out:
                    labels.append((sensor_names[j], kind))

        if bounds:
            for j in range(n_out):
                name = sensor_names[j]
                if name not in bounds:
                    continue
                lo, hi = bounds[name]
                v = float(values[j])
                out = v < lo or v > hi
                if out and name not in self._oob_active:
                    self._oob_active.add(name)
                    labels.append((name, "out-of-bound"))
                elif not out and name in self._oob_active:
                    self._oob_active.discard(name)

        return labels

    def generate_episode(
        self,
        n_steps: int,
        sensor_names: list[str],
        bounds: dict[str, tuple[float, float]] | None = None,
        *,
        t0: datetime | None = None,
    ) -> tuple[np.ndarray, list[Alert]]:
        """
        Воспроизводимый офлайн-эпизод: матрица значений (T, F) и истинные алерты
        по внедрённым в генератор событиям (spike, glitch/plateau, out-of-bound).
        """
        if n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        t0 = t0 or datetime(2020, 1, 1)
        bounds = bounds or {}
        n_out = min(len(sensor_names), self.n_features)
        values = np.zeros((n_steps, n_out), dtype=np.float32)
        ground_truth: list[Alert] = []

        for t in range(n_steps):
            row = self.next_row()
            values[t, :] = row[:n_out]
            ts = t0 + timedelta(seconds=t)
            for name, kind in self.step_ground_truth(sensor_names, row[:n_out], bounds):
                ground_truth.append(Alert(ts, name, kind))

        return values, ground_truth

    @classmethod
    def episode_from_seed(
        cls,
        seed: int,
        n_steps: int,
        sensor_names: list[str],
        bounds: dict[str, tuple[float, float]] | None = None,
        *,
        t0: datetime | None = None,
    ) -> tuple[np.ndarray, list[Alert]]:
        return cls(seed).generate_episode(
            n_steps, sensor_names, bounds, t0=t0
        )
