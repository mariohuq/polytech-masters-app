from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any
from urllib.parse import urlencode

import numpy as np
from pydantic import BaseModel, Field

from api.generator import GeneratorConfig, MockSeriesGenerator
from api.mock_stream import effective_mock_seed
from data import AlertKind, GroundTruthMarkSchema, ObservationSchema

MOCK_SENSOR_WS_PATH = "/api/ws/mock/sensors"


class MockStreamParamsIn(BaseModel):
    """Параметры mock-генератора и стрима (сохраняются в source_uri и source_params)."""

    step_sigma: float | None = None
    spike_prob: float | None = None
    spike_scale: float | None = None
    plateau_prob: float | None = None
    plateau_len: int | None = None
    sleep_ms: float = Field(200.0, ge=0, le=60_000)
    use_time_bucket: bool = False


@dataclass(frozen=True)
class MockStreamRuntime:
    generator: GeneratorConfig
    sensor_names: list[str]
    bounds: dict[str, tuple[float, float]]
    sleep_s: float
    use_time_bucket: bool
    base_seed: int


def _bounds_from_sensors(
    sensors: list[dict[str, Any]],
) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for s in sensors:
        sid = s.get("id_str") or s.get("id")
        if not sid:
            continue
        lo, hi = s.get("low"), s.get("high")
        if lo is not None and hi is not None:
            out[str(sid)] = (float(lo), float(hi))
    return out


def build_mock_generator_config(
    seed: int,
    sensor_names: list[str],
    params: MockStreamParamsIn | None = None,
) -> GeneratorConfig:
    params = params or MockStreamParamsIn()
    drawn = MockSeriesGenerator.config_from_seed(int(seed))
    n_features = max(len(sensor_names), 1) if sensor_names else drawn.n_features
    return GeneratorConfig(
        seed=int(seed),
        n_features=n_features,
        step_sigma=float(params.step_sigma if params.step_sigma is not None else drawn.step_sigma),
        spike_prob=float(params.spike_prob if params.spike_prob is not None else drawn.spike_prob),
        spike_scale=float(params.spike_scale if params.spike_scale is not None else drawn.spike_scale),
        plateau_prob=float(
            params.plateau_prob if params.plateau_prob is not None else drawn.plateau_prob
        ),
        plateau_len=int(params.plateau_len if params.plateau_len is not None else drawn.plateau_len),
    )


def build_mock_stream_runtime(
    *,
    seed: int,
    sensors: list[dict[str, Any]],
    params: MockStreamParamsIn | None = None,
) -> MockStreamRuntime:
    params = params or MockStreamParamsIn()
    names = [str(s["id_str"]) for s in sensors if s.get("id_str")]
    gen_cfg = build_mock_generator_config(seed, names, params)
    return MockStreamRuntime(
        generator=gen_cfg,
        sensor_names=names,
        bounds=_bounds_from_sensors(sensors),
        sleep_s=float(params.sleep_ms) / 1000.0,
        use_time_bucket=bool(params.use_time_bucket),
        base_seed=int(seed),
    )


def runtime_to_query(runtime: MockStreamRuntime) -> dict[str, str]:
    g = runtime.generator
    q: dict[str, str] = {
        "seed": str(runtime.base_seed),
        "n_features": str(g.n_features),
        "step_sigma": str(g.step_sigma),
        "spike_prob": str(g.spike_prob),
        "spike_scale": str(g.spike_scale),
        "plateau_prob": str(g.plateau_prob),
        "plateau_len": str(g.plateau_len),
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


def build_mock_sensor_source_uri(
    *,
    seed: int,
    sensors: list[dict[str, Any]],
    params: MockStreamParamsIn | None = None,
) -> str:
    runtime = build_mock_stream_runtime(seed=seed, sensors=sensors, params=params)
    return f"{MOCK_SENSOR_WS_PATH}?{urlencode(runtime_to_query(runtime))}"


def parse_mock_stream_query(query: dict[str, str]) -> MockStreamRuntime:
    seed = int(query["seed"])
    drawn = MockSeriesGenerator.config_from_seed(seed)

    sensor_names: list[str] = []
    if query.get("sensor_names"):
        sensor_names = [x.strip() for x in query["sensor_names"].split(",") if x.strip()]

    n_features = int(query.get("n_features", drawn.n_features))
    if sensor_names:
        n_features = max(n_features, len(sensor_names))

    gen_cfg = GeneratorConfig(
        seed=seed,
        n_features=n_features,
        step_sigma=float(query.get("step_sigma", drawn.step_sigma)),
        spike_prob=float(query.get("spike_prob", drawn.spike_prob)),
        spike_scale=float(query.get("spike_scale", drawn.spike_scale)),
        plateau_prob=float(query.get("plateau_prob", drawn.plateau_prob)),
        plateau_len=int(query.get("plateau_len", drawn.plateau_len)),
    )

    bounds: dict[str, tuple[float, float]] = {}
    if query.get("bounds"):
        raw = json.loads(query["bounds"])
        for name, pair in raw.items():
            bounds[str(name)] = (float(pair[0]), float(pair[1]))

    sleep_ms = float(query.get("sleep_ms", 200.0))

    return MockStreamRuntime(
        generator=gen_cfg,
        sensor_names=sensor_names or [f"s{i}" for i in range(n_features)],
        bounds=bounds,
        sleep_s=sleep_ms / 1000.0,
        use_time_bucket=query.get("use_time_bucket", "0") in ("1", "true", "yes"),
        base_seed=seed,
    )


def runtime_to_public_dict(runtime: MockStreamRuntime) -> dict[str, Any]:
    return {
        "generator": asdict(runtime.generator),
        "sensor_names": runtime.sensor_names,
        "bounds": {k: list(v) for k, v in runtime.bounds.items()},
        "sleep_ms": int(runtime.sleep_s * 1000),
        "use_time_bucket": runtime.use_time_bucket,
        "base_seed": runtime.base_seed,
    }


def _make_generator(runtime: MockStreamRuntime) -> MockSeriesGenerator:
    stream_seed = (
        effective_mock_seed(runtime.base_seed)
        if runtime.use_time_bucket
        else runtime.base_seed
    )
    return MockSeriesGenerator.from_config(
        GeneratorConfig(
            seed=stream_seed,
            n_features=runtime.generator.n_features,
            step_sigma=runtime.generator.step_sigma,
            spike_prob=runtime.generator.spike_prob,
            spike_scale=runtime.generator.spike_scale,
            plateau_prob=runtime.generator.plateau_prob,
            plateau_len=runtime.generator.plateau_len,
        )
    )


async def stream_sensor_observations(
    runtime: MockStreamRuntime,
) -> AsyncIterator[ObservationSchema]:
    gen = _make_generator(runtime)
    names = runtime.sensor_names
    bounds = runtime.bounds or None

    while True:
        row = gen.next_row()
        values = np.asarray(row, dtype=np.float32)
        if len(names) < values.shape[0]:
            values = values[: len(names)]
        elif len(names) > values.shape[0]:
            pad = np.zeros(len(names) - values.shape[0], dtype=np.float32)
            values = np.concatenate([values, pad])

        gt_marks: list[GroundTruthMarkSchema] | None = None
        if bounds:
            labels = gen.step_ground_truth(names, values, bounds)
            if labels:
                gt_marks = [
                    GroundTruthMarkSchema(sensor=s, kind=k) for s, k in labels
                ]

        yield ObservationSchema(
            timestamp=datetime.now(),
            sensor_names=names,
            values=values,
            ground_truth=gt_marks,
        )

        if runtime.sleep_s > 0:
            await asyncio.sleep(runtime.sleep_s)
