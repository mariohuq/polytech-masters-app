from __future__ import annotations

import asyncio
import datetime
import json
from typing import Any, AsyncIterable

import numpy as np
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from api.generator import MockSeriesGenerator
from api.loop_routes import router as loop_router
from api.registry_routes import router as registry_router
from api.ws_routes import router as ws_router
from data import ObservationSchema
from models import DetectorKind, UnifiedAnomalyDetector, list_models

# Параметры стрима (не влияют на воспроизводимость ряда — ряд задаёт только seed в генераторе)
_STREAM_SLEEP_MS = 50.0

app = FastAPI(title="Polytech masters API", version="0.2.0")
app.include_router(loop_router)
app.include_router(ws_router)
app.include_router(registry_router)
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


async def get_anomaly_stream_engine(seed: int) -> AsyncIterable[ObservationSchema]:
    gen = MockSeriesGenerator(seed)
    sensor_names = [f"SENSOR-{i:03}" for i in range(1, gen.n_features + 1)]
    # i = 0
    while True:
        now = datetime.datetime.now()
        yield ObservationSchema(
            timestamp=now, #  + datetime.timedelta(milliseconds=i * _STREAM_SLEEP_MS)
            sensor_names=sensor_names,
            values=gen.next_row(),
        )
        # i += 1
        if _STREAM_SLEEP_MS > 0:
            await asyncio.sleep(_STREAM_SLEEP_MS / 1000.0)


@app.get("/mock/stream")
async def mock_stream(
    seed: int = Query(..., description="Единственный параметр: воспроизводимый seed стрима"),
) -> StreamingResponse:
    async def events():
        async for payload in get_anomaly_stream_engine(seed):
            yield f"data: {payload.model_dump_json()}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.websocket("/mock/ws/stream")
async def mock_stream_ws(
    websocket: WebSocket,
    seed: int = Query(..., description="Единственный параметр: воспроизводимый seed стрима"),
):
    await websocket.accept()
    try:
        async for payload in get_anomaly_stream_engine(seed):
            await websocket.send_json(payload.model_dump_json())
    except WebSocketDisconnect:
        pass