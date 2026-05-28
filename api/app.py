from __future__ import annotations

import asyncio
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from api.generator import MockSeriesGenerator
from api.loop_routes import router as loop_router
from api.mock_sensor_stream import parse_mock_stream_query, stream_sensor_observations
from api.sensor_stream_routes import router as sensor_stream_router
from api.ws_routes import router as ws_router
from models import DetectorKind, UnifiedAnomalyDetector, list_models

app = FastAPI(title="Polytech masters API", version="0.3.0")
app.include_router(loop_router)
app.include_router(ws_router)
app.include_router(sensor_stream_router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _check_readiness() -> dict[str, Any]:
    import numpy as np

    probe = np.zeros((8, 2), dtype=float)
    checked: list[str] = []
    for kind in DetectorKind:
        det = UnifiedAnomalyDetector(kind)
        det.fit(probe)
        _ = det.predict(probe)
        _ = det.predict_proba(probe)
        checked.append(kind.value)
    return {"status": "ready", "models": checked}


@app.get("/readiness")
def readiness() -> dict[str, Any]:
    try:
        return _check_readiness()
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail={"status": "not_ready", "error": str(e)},
        ) from e


@app.get("/models")
def models_endpoint() -> dict[str, list[str]]:
    return {"models": list_models()}


@app.get("/mock/profile")
def mock_profile(seed: int = Query(..., description="Seed генератора")) -> dict[str, Any]:
    return MockSeriesGenerator.config_from_seed(seed).__dict__


@app.get("/mock/stream")
async def mock_stream_sse(
    seed: int = Query(..., description="Базовый seed"),
    sensor_names: str = Query("", description="id датчиков через запятую"),
    step_sigma: float | None = None,
    spike_prob: float | None = None,
    spike_scale: float | None = None,
    plateau_prob: float | None = None,
    plateau_len: int | None = None,
    sleep_ms: float = Query(500.0, ge=0),
    use_time_bucket: bool = Query(False),
    bounds: str | None = Query(None, description="JSON: {sensor:[low,high]}"),
) -> StreamingResponse:
    """SSE-обёртка над тем же движком, что и /api/ws/mock/sensors."""
    query: dict[str, str] = {"seed": str(seed), "sleep_ms": str(int(sleep_ms))}
    if sensor_names:
        query["sensor_names"] = sensor_names
    if step_sigma is not None:
        query["step_sigma"] = str(step_sigma)
    if spike_prob is not None:
        query["spike_prob"] = str(spike_prob)
    if spike_scale is not None:
        query["spike_scale"] = str(spike_scale)
    if plateau_prob is not None:
        query["plateau_prob"] = str(plateau_prob)
    if plateau_len is not None:
        query["plateau_len"] = str(plateau_len)
    if use_time_bucket:
        query["use_time_bucket"] = "1"
    if bounds:
        query["bounds"] = bounds

    runtime = parse_mock_stream_query(query)

    async def events():
        async for payload in stream_sensor_observations(runtime):
            yield f"data: {payload.model_dump_json()}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.websocket("/mock/ws/stream")
async def mock_stream_ws_legacy(
    websocket: WebSocket,
    seed: int = Query(..., description="Базовый seed (legacy path)"),
) -> None:
    """Устаревший путь; новые контуры используют /api/ws/mock/sensors."""
    await websocket.accept()
    query = {k: str(v) for k, v in websocket.query_params.multi_items()}
    query.setdefault("seed", str(seed))
    runtime = parse_mock_stream_query(query)
    try:
        async for payload in stream_sensor_observations(runtime):
            await websocket.send_json(payload.model_dump(mode="json"))
    except WebSocketDisconnect:
        pass
