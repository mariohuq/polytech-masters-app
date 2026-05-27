
from __future__ import annotations

import json
from typing import Any
from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field

from api.deps import get_loop_repo, public_base_url
from api.grafana_template import grafana_dashboard_stub
from api.model_factory import MODEL_CLASS_COMPOSITE, serialize
from api.synthetic_train import DEFAULT_TUNING_GRID, tune_hyperparameters
from loops.types import Sensor

router = APIRouter(prefix="/api/loops", tags=["loops"])


class SensorIn(BaseModel):
    id_str: str
    low: float | None = None
    high: float | None = None


class InferConfigIn(BaseModel):
    buffer: dict[str, Any] = Field(
        default_factory=lambda: {"window_size": 50, "stride": 2}
    )
    filters: dict[str, Any] = Field(default_factory=dict)


class CreateLoopBody(BaseModel):
    ui_name: str
    seed: int = Field(..., description="Seed mock-источника")
    source_uri: str | None = Field(
        None,
        description="WS/SSE источник; если пусто — соберём /mock/ws/stream?seed=…",
    )
    sensors: list[SensorIn] = Field(..., min_length=1)
    infer_config: InferConfigIn = Field(default_factory=InferConfigIn)


class AddModelBody(BaseModel):
    ui_name: str
    model_class: str = MODEL_CLASS_COMPOSITE
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    copy_from_model_id: int | None = None


class SetCurrentBody(BaseModel):
    model_id: int


class TrainSyntheticBody(BaseModel):
    n_steps: int = Field(2000, ge=200, le=50_000)
    match_window: int = Field(5, ge=0, le=500)
    search_grid: dict[str, list] | None = Field(
        None,
        description="Сетка гиперпараметров (dot-path -> список значений). По умолчанию — встроенная.",
    )
    persist: bool = Field(
        True,
        description="Сохранить лучшие гиперпараметры и пересобрать pkl в БД",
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
                "params": {"window": 25, "sigma_cutoff": 3.0, "sensitivity": 1.5},
            },
            "glitch": {
                "class": "glitch",
                "params": {
                    "window_size": 15,
                    "expected_noise": 0.3,
                    "decision_threshold": 0.7,
                },
            },
        },
    }


@router.post("")
def create_loop(body: CreateLoopBody) -> dict[str, Any]:
    repo = get_loop_repo()
    source_uri = body.source_uri or f"/mock/ws/stream?seed={body.seed}"
    source_params = {
        "seed": body.seed,
        "sensors": [s.model_dump() for s in body.sensors],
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


@router.post("/{loop_id}/models/{model_id}/train-synthetic")
def train_model_on_synthetic(
    loop_id: int, model_id: int, body: TrainSyntheticBody
) -> dict[str, Any]:
    """
    Подбор гиперпараметров на воспроизводимой синтетике (seed контура):
    истинные алерты из генератора, предсказания — CompositeDetect, метрики — evaluate.
    """
    loop = get_loop_repo().get_loop(loop_id)
    if loop is None:
        raise HTTPException(404, "Контур не найден")
    model = next((m for m in loop.models if m.id == model_id), None)
    if model is None:
        raise HTTPException(404, "Модель не найдена")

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
    window_size = int(buf_cfg.get("window_size", 50))
    stride = int(buf_cfg.get("stride", 2))

    base_hp = dict(model.hyperparams)
    if not base_hp.get("models"):
        base_hp = _default_hyperparams(
            [SensorIn(id_str=s.id_str, low=s.low, high=s.high) for s in loop.sensors]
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
        search_grid=body.search_grid,
        model_class=model.model_class,
    )

    if body.persist:
        best = result["best_hyperparameters"]
        blob = serialize(model.model_class, best, max(1, len(sensor_names)))
        get_loop_repo().update_model(model_id, best, blob)

    return {
        "loop_id": loop_id,
        "model_id": model_id,
        "seed": int(seed),
        "n_steps": body.n_steps,
        "match_window": body.match_window,
        "default_search_grid": DEFAULT_TUNING_GRID,
        "persisted": body.persist,
        **result,
    }
