from __future__ import annotations

import asyncio
import json
import math
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import urlencode

import numpy as np
from pydantic import BaseModel, Field

from api.mock_stream import effective_mock_seed
from data import Alert, AlertKind, GroundTruthMarkSchema, ObservationSchema

SINE_SENSOR_WS_PATH = "/api/ws/mock/sine-sensors"


class SineStreamParamsIn(BaseModel):
    """Параметры синусоидального mock-стрима (с шумом + spikes + plateau)."""

    sine_amp: float = Field(10.0, gt=0)
    sine_freq_hz: float = Field(0.04, gt=0)
    noise_sigma: float = Field(0.7, ge=0)
    spike_prob: float = Field(0.02, ge=0, le=1)
    spike_scale: float = Field(8.0, ge=0)
    plateau_prob: float = Field(0.01, ge=0, le=1)
    plateau_len: int = Field(20, ge=1, le=10_000)
    sleep_ms: float = Field(500.0, ge=0, le=60_000)
    use_time_bucket: bool = False


@dataclass(frozen=True)
class SineStreamRuntime:
    base_seed: int
    n_features: int
    sensor_names: list[str]
    bounds: dict[str, tuple[float, float]]
    sine_amp: float
    sine_freq_hz: float
    noise_sigma: float
    spike_prob: float
    spike_scale: float
    plateau_prob: float
    plateau_len: int
    sleep_s: float
    use_time_bucket: bool


def _bounds_from_sensors(sensors: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for s in sensors:
        sid = s.get("id_str") or s.get("id")
        if not sid:
            continue
        lo, hi = s.get("low"), s.get("high")
        if lo is not None and hi is not None:
            out[str(sid)] = (float(lo), float(hi))
    return out


def build_sine_stream_runtime(
    *,
    seed: int,
    sensors: list[dict[str, Any]],
    params: SineStreamParamsIn | None = None,
) -> SineStreamRuntime:
    params = params or SineStreamParamsIn.model_validate({})
    names = [str(s["id_str"]) for s in sensors if s.get("id_str")]
    n_features = max(1, len(names))
    return SineStreamRuntime(
        base_seed=int(seed),
        n_features=n_features,
        sensor_names=names or [f"s{i}" for i in range(n_features)],
        bounds=_bounds_from_sensors(sensors),
        sine_amp=float(params.sine_amp),
        sine_freq_hz=float(params.sine_freq_hz),
        noise_sigma=float(params.noise_sigma),
        spike_prob=float(params.spike_prob),
        spike_scale=float(params.spike_scale),
        plateau_prob=float(params.plateau_prob),
        plateau_len=int(params.plateau_len),
        sleep_s=float(params.sleep_ms) / 1000.0,
        use_time_bucket=bool(params.use_time_bucket),
    )


def runtime_to_query(runtime: SineStreamRuntime) -> dict[str, str]:
    q: dict[str, str] = {
        "seed": str(runtime.base_seed),
        "n_features": str(runtime.n_features),
        "sine_amp": str(runtime.sine_amp),
        "sine_freq_hz": str(runtime.sine_freq_hz),
        "noise_sigma": str(runtime.noise_sigma),
        "spike_prob": str(runtime.spike_prob),
        "spike_scale": str(runtime.spike_scale),
        "plateau_prob": str(runtime.plateau_prob),
        "plateau_len": str(runtime.plateau_len),
        "sleep_ms": str(int(runtime.sleep_s * 1000)),
    }
    if runtime.sensor_names:
        q["sensor_names"] = ",".join(runtime.sensor_names)
    if runtime.use_time_bucket:
        q["use_time_bucket"] = "1"
    if runtime.bounds:
        q["bounds"] = json.dumps(
            {k: [lo, hi] for k, (lo, hi) in runtime.bounds.items()},
            separators=(",", ":"),
        )
    return q


def build_sine_sensor_source_uri(
    *,
    seed: int,
    sensors: list[dict[str, Any]],
    params: SineStreamParamsIn | None = None,
) -> str:
    runtime = build_sine_stream_runtime(seed=seed, sensors=sensors, params=params)
    return f"{SINE_SENSOR_WS_PATH}?{urlencode(runtime_to_query(runtime))}"


def parse_sine_stream_query(query: dict[str, str]) -> SineStreamRuntime:
    seed = int(query["seed"])
    sensor_names: list[str] = []
    if query.get("sensor_names"):
        sensor_names = [x.strip() for x in query["sensor_names"].split(",") if x.strip()]
    n_features = int(query.get("n_features", max(1, len(sensor_names))))
    if sensor_names:
        n_features = max(n_features, len(sensor_names))
    bounds: dict[str, tuple[float, float]] = {}
    if query.get("bounds"):
        raw = json.loads(query["bounds"])
        for name, pair in raw.items():
            bounds[str(name)] = (float(pair[0]), float(pair[1]))
    return SineStreamRuntime(
        base_seed=seed,
        n_features=n_features,
        sensor_names=sensor_names or [f"s{i}" for i in range(n_features)],
        bounds=bounds,
        sine_amp=float(query.get("sine_amp", 10.0)),
        sine_freq_hz=float(query.get("sine_freq_hz", 0.04)),
        noise_sigma=float(query.get("noise_sigma", 0.7)),
        spike_prob=float(query.get("spike_prob", 0.02)),
        spike_scale=float(query.get("spike_scale", 8.0)),
        plateau_prob=float(query.get("plateau_prob", 0.01)),
        plateau_len=int(query.get("plateau_len", 20)),
        sleep_s=float(query.get("sleep_ms", 500.0)) / 1000.0,
        use_time_bucket=query.get("use_time_bucket", "0") in ("1", "true", "yes"),
    )


async def stream_sine_observations(runtime: SineStreamRuntime) -> AsyncIterator[ObservationSchema]:
    stream_seed = (
        effective_mock_seed(runtime.base_seed)
        if runtime.use_time_bucket
        else runtime.base_seed
    )
    rng = np.random.default_rng(stream_seed)
    names = runtime.sensor_names
    n = len(names)
    phases = rng.uniform(0.0, 2 * math.pi, size=n).astype(np.float32)
    offsets = rng.uniform(-runtime.sine_amp * 0.2, runtime.sine_amp * 0.2, size=n).astype(np.float32)
    t = 0
    plateau_left = 0
    plateau_value: np.ndarray | None = None
    oob_active: set[str] = set()

    while True:
        events: list[tuple[AlertKind, list[int]]] = []
        idx = list(range(n))

        if plateau_left > 0 and plateau_value is not None:
            values = plateau_value.copy()
            plateau_left -= 1
        else:
            angle = (2.0 * math.pi * runtime.sine_freq_hz * t) + phases
            base = offsets + runtime.sine_amp * np.sin(angle)
            noise = rng.normal(scale=runtime.noise_sigma, size=n)
            values = (base + noise).astype(np.float32)
            if rng.random() < runtime.spike_prob:
                values = (values + rng.normal(scale=runtime.spike_scale, size=n)).astype(np.float32)
                events.append(("spike", idx))
            if rng.random() < runtime.plateau_prob:
                plateau_value = values.copy()
                plateau_left = runtime.plateau_len - 1
                events.append(("glitch", idx))

        gt_marks: list[GroundTruthMarkSchema] | None = None
        labels: list[tuple[str, AlertKind]] = []
        for kind, indices in events:
            for j in indices:
                labels.append((names[j], kind))
        for j, name in enumerate(names):
            if name not in runtime.bounds:
                continue
            lo, hi = runtime.bounds[name]
            out = float(values[j]) < lo or float(values[j]) > hi
            if out and name not in oob_active:
                oob_active.add(name)
                labels.append((name, "out-of-bound"))
            elif not out and name in oob_active:
                oob_active.discard(name)
        if labels:
            gt_marks = [GroundTruthMarkSchema(sensor=s, kind=k) for s, k in labels]

        yield ObservationSchema(
            timestamp=datetime.now(),
            sensor_names=names,
            values=values,
            ground_truth=gt_marks,
        )

        t += 1
        if runtime.sleep_s > 0:
            await asyncio.sleep(runtime.sleep_s)


def generate_sine_episode(
    runtime: SineStreamRuntime,
    *,
    n_steps: int,
    t0: datetime | None = None,
) -> tuple[np.ndarray, list[Alert]]:
    """Офлайн-эпизод sine-генератора с теми же событиями, что в live WS."""
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    t0 = t0 or datetime(2020, 1, 1)
    stream_seed = (
        effective_mock_seed(runtime.base_seed)
        if runtime.use_time_bucket
        else runtime.base_seed
    )
    rng = np.random.default_rng(stream_seed)
    names = runtime.sensor_names
    n = len(names)
    phases = rng.uniform(0.0, 2 * math.pi, size=n).astype(np.float32)
    offsets = rng.uniform(-runtime.sine_amp * 0.2, runtime.sine_amp * 0.2, size=n).astype(np.float32)
    bounds = runtime.bounds or {}
    oob_active: set[str] = set()

    values = np.zeros((n_steps, n), dtype=np.float32)
    ground_truth: list[Alert] = []
    plateau_left = 0
    plateau_value: np.ndarray | None = None

    for t in range(n_steps):
        events: list[tuple[AlertKind, list[int]]] = []
        idx = list(range(n))
        if plateau_left > 0 and plateau_value is not None:
            row = plateau_value.copy()
            plateau_left -= 1
        else:
            angle = (2.0 * math.pi * runtime.sine_freq_hz * t) + phases
            base = offsets + runtime.sine_amp * np.sin(angle)
            noise = rng.normal(scale=runtime.noise_sigma, size=n)
            row = (base + noise).astype(np.float32)
            if rng.random() < runtime.spike_prob:
                row = (row + rng.normal(scale=runtime.spike_scale, size=n)).astype(np.float32)
                events.append(("spike", idx))
            if rng.random() < runtime.plateau_prob:
                plateau_value = row.copy()
                plateau_left = runtime.plateau_len - 1
                events.append(("glitch", idx))

        values[t, :] = row
        ts = t0 + timedelta(seconds=t)
        for kind, indices in events:
            for j in indices:
                ground_truth.append(Alert(ts, names[j], kind))
        for j, name in enumerate(names):
            if name not in bounds:
                continue
            lo, hi = bounds[name]
            out = float(row[j]) < lo or float(row[j]) > hi
            if out and name not in oob_active:
                oob_active.add(name)
                ground_truth.append(Alert(ts, name, "out-of-bound"))
            elif not out and name in oob_active:
                oob_active.discard(name)

    return values, ground_truth
