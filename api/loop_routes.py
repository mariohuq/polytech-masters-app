
from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import parse_qs, urlparse
from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field

from api.deps import get_loop_repo, public_base_url
from api.detect_registry_hub import reload_loop
from api.mock_sensor_stream import (
    MockStreamParamsIn,
    build_mock_sensor_source_uri,
    build_mock_stream_runtime,
    runtime_to_public_dict,
)
from api.grafana_template import grafana_dashboard_stub
from api.model_factory import MODEL_CLASS_COMPOSITE, serialize
from api.synthetic_train import DEFAULT_TUNING_GRID, tune_hyperparameters
from api.mock_sensor_stream import parse_mock_stream_query
from api.sine_sensor_stream import generate_sine_episode, parse_sine_stream_query
from api.tuning_grid import (
    TUNING_PARAM_SPECS,
    default_tuning_ranges,
    merge_saved_ranges,
    ranges_to_search_grid,
    validate_ranges,
)
from data import Alert, Observation
from api.generator import MockSeriesGenerator
from loops.types import Sensor

router = APIRouter(prefix="/api/loops", tags=["loops"])


class SensorIn(BaseModel):
    id_str: str
    low: float | None = None
    high: float | None = None


class InferConfigIn(BaseModel):
    buffer: dict[str, Any] = Field(
        default_factory=lambda: {
            "window_size": 25,
            "stride": 1,
            "refit_every": 20,
            "emit_last_n": 1,
            "use_executor": False,
        }
    )
    filters: dict[str, Any] = Field(default_factory=dict)


class CreateLoopBody(BaseModel):
    ui_name: str
    seed: int = Field(..., description="Seed mock-источника")
    source_uri: str | None = Field(
        None,
        description="WS-источник датчиков; если пусто — /api/ws/mock/sensors?…",
    )
    sensors: list[SensorIn] = Field(..., min_length=1)
    infer_config: InferConfigIn = Field(default_factory=InferConfigIn)
    mock: MockStreamParamsIn = Field(
        default_factory=lambda: MockStreamParamsIn.model_validate({}),
        description="Параметры mock-генератора для source_uri",
    )


class AddModelBody(BaseModel):
    ui_name: str
    model_class: str = MODEL_CLASS_COMPOSITE
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    copy_from_model_id: int | None = None


class SetCurrentBody(BaseModel):
    model_id: int


class TuningRangeIn(BaseModel):
    min: float
    max: float
    points: int = Field(..., ge=1, le=50)


class TuningGridBody(BaseModel):
    ranges: dict[str, TuningRangeIn]


class TrainSyntheticBody(BaseModel):
    n_steps: int = Field(400, ge=200, le=50_000)
    match_window: int = Field(5, ge=0, le=500)
    search_grid: dict[str, list] | None = Field(
        None,
        description="Сетка гиперпараметров (dot-path -> список значений). По умолчанию — встроенная.",
    )
    persist: bool = Field(
        True,
        description="Добавить новую модель с лучшими гиперпараметрами в список контура",
    )
    ui_name: str | None = Field(
        None,
        description="Имя новой модели; если пусто — сгенерируется автоматически",
    )
    set_current: bool = Field(
        False,
        description="Сделать новую модель текущей после подбора",
    )
    search_method: str = Field(
        "random",
        description="grid — полный перебор; random — случайная выборка из сетки",
    )
    n_trials: int = Field(
        32,
        ge=1,
        le=500,
        description="Число случайных комбинаций (для search_method=random)",
    )
    tuning_seed: int | None = Field(
        None,
        description="Seed для случайного поиска; по умолчанию seed контура",
    )


def _loop_to_dict(loop) -> dict[str, Any]:
    return {
        "id": loop.id,
        "ui_name": loop.ui_name,
        "source_uri": loop.source_uri,
        "alert_uri": loop.alert_uri,
        "source_params": loop.source_params,
        "infer_config": loop.infer_config,
        "created_at": loop.created_at,
        "current_model": (
            {
                "id": loop.current_model.id,
                "ui_name": loop.current_model.ui_name,
                "model_class": loop.current_model.model_class,
            }
            if loop.current_model
            else None
        ),
        "sensors": [
            {
                "id_str": s.id_str,
                "ui_name": s.ui_name,
                "low": s.low,
                "high": s.high,
            }
            for s in loop.sensors
        ],
        "models": [
            {
                "id": m.id,
                "ui_name": m.ui_name,
                "model_class": m.model_class,
                "hyperparameters": m.hyperparams,
                "is_current": loop.current_model is not None and m.id == loop.current_model.id,
            }
            for m in loop.models
        ],
    }


def _default_hyperparams(sensors: list[SensorIn]) -> dict[str, Any]:
    bounds = {
        s.id_str: (s.low if s.low is not None else -1e9, s.high if s.high is not None else 1e9)
        for s in sensors
    }
    return {
        "transformer": {"class": "high_pass", "params": {}},
        "models": {
            "out-of-bound": {"class": "out-of-bound", "params": {"bounds": bounds}},
            "spike": {
                "class": "spike",
                "params": {"window": 15, "sigma_cutoff": 3.0, "sensitivity": 1.5},
            },
            "glitch": {
                "class": "glitch",
                "params": {
                    "window_size": 8,
                    "expected_noise": 0.3,
                    "decision_threshold": 0.7,
                },
            },
        },
    }


@router.get("/default-source-uri")
def default_source_uri(
    seed: int = Query(..., description="Seed mock-источника"),
    sensors: str = Query(
        ...,
        description='JSON-массив датчиков: [{"id_str":"T1","low":-30,"high":30}]',
    ),
) -> dict[str, str]:
    """URI по умолчанию для source_uri (тот же, что при создании контура без явного source_uri)."""
    try:
        sensor_dicts = json.loads(sensors)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"Некорректный JSON sensors: {e}") from e
    if not isinstance(sensor_dicts, list) or not sensor_dicts:
        raise HTTPException(status_code=400, detail="sensors должен быть непустым JSON-массивом")
    return {
        "source_uri": build_mock_sensor_source_uri(
            seed=seed,
            sensors=sensor_dicts,
        ),
    }


@router.post("")
def create_loop(body: CreateLoopBody) -> dict[str, Any]:
    repo = get_loop_repo()
    sensor_dicts = [s.model_dump() for s in body.sensors]
    stream_runtime = build_mock_stream_runtime(
        seed=body.seed,
        sensors=sensor_dicts,
        params=body.mock,
    )
    explicit_uri = (body.source_uri or "").strip()
    source_uri = explicit_uri or build_mock_sensor_source_uri(
        seed=body.seed,
        sensors=sensor_dicts,
        params=body.mock,
    )
    source_params = {
        "seed": body.seed,
        "sensors": sensor_dicts,
        "mock_stream": runtime_to_public_dict(stream_runtime),
    }
    infer_config = body.infer_config.model_dump()

    sensors = [
        Sensor(
            id_str=s.id_str,
            ui_name=s.id_str,
            low=s.low,
            high=s.high,
        )
        for s in body.sensors
    ]

    placeholder_alert = "/api/ws/alerts?loop_id=0"
    loop = repo.create_loop(
        ui_name=body.ui_name,
        sensors=sensors,
        source_uri=source_uri,
        alert_uri=placeholder_alert,
        source_params=source_params,
        infer_config=infer_config,
    )

    alert_uri = f"/api/ws/alerts?loop_id={loop.id}"
    full_source = source_uri if source_uri.startswith("http") else f"{public_base_url()}{source_uri}"
    full_alert = f"{public_base_url()}{alert_uri}"

    # update URIs in DB
    from sqlalchemy import text
    from api.deps import get_engine

    with get_engine().begin() as conn:
        conn.execute(
            text("""
                UPDATE "Loop"
                SET alert_uri = :alert_uri, source_uri = :source_uri
                WHERE id = :id
            """),
            {
                "alert_uri": alert_uri,
                "source_uri": source_uri,
                "id": loop.id,
            },
        )

    loop = repo.get_loop(loop.id)
    assert loop is not None
    out = _loop_to_dict(loop)
    out["urls"] = {
        "source_ws": full_source.replace("http://", "ws://").replace("https://", "wss://"),
        "alerts_ws": full_alert.replace("http://", "ws://").replace("https://", "wss://"),
        "grafana_template": f"{public_base_url()}/api/loops/{loop.id}/grafana-template",
    }
    return out


@router.get("")
def list_loops() -> dict[str, Any]:
    loops = get_loop_repo().get_loops()
    base = public_base_url()
    items = []
    for loop in loops:
        d = _loop_to_dict(loop)
        d["urls"] = {
            "alerts_ws": f"{base.replace('http://', 'ws://')}{loop.alert_uri}",
            "detail": f"/contours/{loop.id}",
        }
        items.append(d)
    return {"loops": items}


@router.get("/{loop_id}")
def get_loop(loop_id: int) -> dict[str, Any]:
    loop = get_loop_repo().get_loop(loop_id)
    if loop is None:
        raise HTTPException(404, "Контур не найден")
    base = public_base_url()
    out = _loop_to_dict(loop)
    src = loop.source_uri
    if not src.startswith("http"):
        src = f"{base}{src}"
    out["urls"] = {
        "source_ws": src.replace("http://", "ws://").replace("https://", "wss://"),
        "alerts_ws": f"{base.replace('http://', 'ws://')}{loop.alert_uri}",
        "grafana_template": f"{base}/api/loops/{loop_id}/grafana-template",
    }
    return out


@router.delete("/{loop_id}")
def delete_loop(loop_id: int) -> dict[str, str]:
    loop = get_loop_repo().get_loop(loop_id)
    if loop is None:
        raise HTTPException(404, "Контур не найден")
    get_loop_repo().remove_loop(loop_id)
    return {"status": "hidden", "loop_id": str(loop_id)}


@router.post("/{loop_id}/models")
def add_model(loop_id: int, body: AddModelBody) -> dict[str, Any]:
    loop = get_loop_repo().get_loop(loop_id)
    if loop is None:
        raise HTTPException(404, "Контур не найден")

    hyperparams = dict(body.hyperparameters)
    if body.copy_from_model_id is not None:
        src = next((m for m in loop.models if m.id == body.copy_from_model_id), None)
        if src is None:
            raise HTTPException(400, "copy_from_model_id не найден")
        hyperparams = {**src.hyperparams, **hyperparams}

    if not hyperparams.get("models"):
        hyperparams = _default_hyperparams(
            [SensorIn(id_str=s.id_str, low=s.low, high=s.high) for s in loop.sensors]
        )

    n_features = max(1, len(loop.sensors))
    blob = serialize(body.model_class, hyperparams, n_features)
    model = get_loop_repo().add_model(
        loop_id, body.ui_name, body.model_class, hyperparams, blob
    )
    return {
        "id": model.id,
        "ui_name": model.ui_name,
        "model_class": model.model_class,
        "hyperparameters": model.hyperparams,
    }


@router.delete("/{loop_id}/models/{model_id}")
def delete_model(loop_id: int, model_id: int) -> dict[str, str]:
    loop = get_loop_repo().get_loop(loop_id)
    if loop is None:
        raise HTTPException(404, "Контур не найден")
    try:
        get_loop_repo().remove_model(model_id)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"status": "deleted", "model_id": str(model_id)}


@router.put("/{loop_id}/models/current")
def set_current(loop_id: int, body: SetCurrentBody) -> dict[str, Any]:
    loop = get_loop_repo().get_loop(loop_id)
    if loop is None:
        raise HTTPException(404, "Контур не найден")
    try:
        get_loop_repo().set_current_model(loop_id, body.model_id)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    reload_loop(loop_id)
    return {"loop_id": loop_id, "current_model_id": body.model_id}


@router.get("/{loop_id}/anomalies")
def list_anomalies(
    loop_id: int,
    hours: int = 24,
    limit: int = Query(50, ge=1, le=500, description="Макс. число последних алертов"),
) -> dict[str, Any]:
    loop = get_loop_repo().get_loop(loop_id)
    if loop is None:
        raise HTTPException(404, "Контур не найден")
    rows = get_loop_repo().list_anomalies(loop_id, hours=hours, limit=limit)
    return {
        "anomalies": [
            {
                "id": r.id,
                "sensor_id": r.sensor_id,
                "kind": r.kind_str,
                "timestamp": r.timestamp,
                "model_id": r.model_id,
            }
            for r in rows
        ]
    }


@router.get("/{loop_id}/grafana-template")
def download_grafana_template(loop_id: int) -> Response:
    loop = get_loop_repo().get_loop(loop_id)
    if loop is None:
        raise HTTPException(404, "Контур не найден")
    base = public_base_url()
    ws = f"{base.replace('http://', 'ws://')}{loop.alert_uri}"
    content = grafana_dashboard_stub(loop.ui_name, ws)
    return Response(
        content=content,
        media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="grafana-loop-{loop_id}.json"'
        },
    )


@router.get("/meta/model-template")
def model_hyperparams_template() -> dict[str, Any]:
    return {"model_class": MODEL_CLASS_COMPOSITE, "hyperparameters": _default_hyperparams([])}


@router.get("/meta/tuning-grid")
def tuning_grid_meta() -> dict[str, Any]:
    """Статический список гиперпараметров для сетки подбора."""
    return {
        "params": TUNING_PARAM_SPECS,
        "default_ranges": default_tuning_ranges(),
    }


def _loop_tuning_payload(loop) -> dict[str, Any]:
    infer_cfg = loop.infer_config or {}
    ranges = merge_saved_ranges(infer_cfg.get("tuning_grid_ranges"))
    search_grid = ranges_to_search_grid(ranges)
    return {
        "loop_id": loop.id,
        "params": TUNING_PARAM_SPECS,
        "ranges": ranges,
        "search_grid": search_grid,
    }


@router.get("/{loop_id}/tuning-grid")
def get_loop_tuning_grid(loop_id: int) -> dict[str, Any]:
    loop = get_loop_repo().get_loop(loop_id)
    if loop is None:
        raise HTTPException(404, "Контур не найден")
    return _loop_tuning_payload(loop)


@router.put("/{loop_id}/tuning-grid")
def put_loop_tuning_grid(loop_id: int, body: TuningGridBody) -> dict[str, Any]:
    loop = get_loop_repo().get_loop(loop_id)
    if loop is None:
        raise HTTPException(404, "Контур не найден")
    try:
        existing = (loop.infer_config or {}).get("tuning_grid_ranges")
        incoming = {k: v.model_dump() for k, v in body.ranges.items()}
        ranges = validate_ranges(incoming, base=existing)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    infer_cfg = dict(loop.infer_config or {})
    infer_cfg["tuning_grid_ranges"] = ranges
    loop = get_loop_repo().update_loop_infer_config(loop_id, infer_cfg)
    return _loop_tuning_payload(loop)


def _base_hyperparams_for_tuning(loop) -> tuple[dict[str, Any], str]:
    """Базовые гиперпараметры: текущая модель контура или шаблон по датчикам."""
    sensors = [SensorIn(id_str=s.id_str, low=s.low, high=s.high) for s in loop.sensors]
    default_hp = _default_hyperparams(sensors)
    model_class = MODEL_CLASS_COMPOSITE

    ref = loop.current_model
    if ref is None and loop.models:
        ref = loop.models[-1]
    if ref is not None:
        model_class = ref.model_class
        hp = dict(ref.hyperparams)
        if hp.get("models"):
            return hp, model_class
    return default_hp, model_class


def _observations_from_matrix(values, sensor_names: list[str]) -> list[Observation]:
    t0 = datetime(2020, 1, 1)
    out: list[Observation] = []
    for t in range(values.shape[0]):
        out.append(
            Observation(
                timestamp=t0 + timedelta(seconds=t),
                sensor_names=sensor_names,
                values=values[t].astype("float32"),
            )
        )
    return out


def _prepare_episode_from_source_uri(
    source_uri: str,
    *,
    seed: int,
    n_steps: int,
    sensor_names: list[str],
    bounds: dict[str, tuple[float, float]],
) -> tuple[list[Alert], list[Observation], str]:
    parsed = urlparse(source_uri)
    path = parsed.path or source_uri
    query_raw = parse_qs(parsed.query)
    query = {k: v[0] for k, v in query_raw.items() if v}
    query.setdefault("seed", str(seed))
    if sensor_names and "sensor_names" not in query:
        query["sensor_names"] = ",".join(sensor_names)
    if bounds and "bounds" not in query:
        query["bounds"] = json.dumps({k: [lo, hi] for k, (lo, hi) in bounds.items()})

    if path.endswith("/api/ws/mock/sensors"):
        runtime = parse_mock_stream_query(query)
        gen = MockSeriesGenerator.from_config(runtime.generator)
        values, gt = gen.generate_episode(
            n_steps=n_steps,
            sensor_names=runtime.sensor_names,
            bounds=runtime.bounds or bounds,
            t0=datetime(2020, 1, 1),
        )
        return gt, _observations_from_matrix(values, runtime.sensor_names), "mock"

    if path.endswith("/api/ws/mock/sine-sensors"):
        runtime = parse_sine_stream_query(query)
        values, gt = generate_sine_episode(
            runtime,
            n_steps=n_steps,
            t0=datetime(2020, 1, 1),
        )
        return gt, _observations_from_matrix(values, runtime.sensor_names), "sine"

    raise HTTPException(
        400,
        f"Неподдерживаемый source_uri для train-synthetic: {source_uri}",
    )


@router.post("/{loop_id}/train-synthetic")
def train_on_synthetic(loop_id: int, body: TrainSyntheticBody) -> dict[str, Any]:
    """
    Подбор гиперпараметров на синтетике контура (seed).
    Лучший вариант добавляется в список моделей как новая запись.
    """
    loop = get_loop_repo().get_loop(loop_id)
    if loop is None:
        raise HTTPException(404, "Контур не найден")

    seed = loop.source_params.get("seed")
    if seed is None:
        raise HTTPException(400, "У контура не задан seed в source_params")

    sensor_names = [s.id_str for s in loop.sensors]
    bounds = {
        s.id_str: (
            s.low if s.low is not None else -1e9,
            s.high if s.high is not None else 1e9,
        )
        for s in loop.sensors
    }
    infer_cfg = loop.infer_config or {}
    buf_cfg = infer_cfg.get("buffer") or {}
    window_size = int(buf_cfg.get("window_size", 25))
    stride = int(buf_cfg.get("stride", 1))

    base_hp, model_class = _base_hyperparams_for_tuning(loop)

    search_grid = body.search_grid
    if search_grid is None:
        saved = merge_saved_ranges(infer_cfg.get("tuning_grid_ranges"))
        built = ranges_to_search_grid(saved)
        search_grid = built if built else None

    method = body.search_method if body.search_method in ("grid", "random") else "random"
    ground_truth, observations, source_kind = _prepare_episode_from_source_uri(
        loop.source_uri,
        seed=int(seed),
        n_steps=body.n_steps,
        sensor_names=sensor_names,
        bounds=bounds,
    )

    result = tune_hyperparameters(
        base_hp,
        seed=int(seed),
        n_steps=body.n_steps,
        sensor_names=sensor_names,
        bounds=bounds,
        window_size=window_size,
        stride=stride,
        match_window=body.match_window,
        search_grid=search_grid,
        model_class=model_class,
        search_method=method,
        n_trials=body.n_trials,
        tuning_seed=body.tuning_seed,
        ground_truth=ground_truth,
        observations=observations,
    )

    created_model: dict[str, Any] | None = None
    if body.persist:
        best = result["best_hyperparameters"]
        ui_name = (body.ui_name or "").strip() or f"Подбор #{len(loop.models) + 1}"
        blob = serialize(model_class, best, max(1, len(sensor_names)))
        model = get_loop_repo().add_model(
            loop_id, ui_name, model_class, best, blob
        )
        if body.set_current:
            get_loop_repo().set_current_model(loop_id, model.id)
            reload_loop(loop_id)
        created_model = {
            "id": model.id,
            "ui_name": model.ui_name,
            "model_class": model.model_class,
            "hyperparameters": model.hyperparams,
        }

    return {
        "loop_id": loop_id,
        "seed": int(seed),
        "n_steps": body.n_steps,
        "match_window": body.match_window,
        "source_kind": source_kind,
        "default_search_grid": DEFAULT_TUNING_GRID,
        "persisted": body.persist,
        "created_model": created_model,
        **result,
    }
