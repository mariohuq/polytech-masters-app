from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from api.generator import MockSeriesGenerator
from api.mock_sensor_stream import (
    build_mock_generator_config,
    build_mock_sensor_source_uri,
    parse_mock_stream_query,
    stream_sensor_observations,
)
from api.sine_sensor_stream import (
    SineStreamParamsIn,
    build_sine_sensor_source_uri,
    parse_sine_stream_query,
    stream_sine_observations,
)

router = APIRouter(tags=["sensor-stream"])


@router.get("/meta/mock-sensor-defaults")
def mock_sensor_defaults(
    seed: int = Query(..., description="Базовый seed контура"),
    sensor_names: str = Query("", description="id датчиков через запятую"),
) -> dict[str, Any]:
    names = [x.strip() for x in sensor_names.split(",") if x.strip()]
    cfg = build_mock_generator_config(seed, names)
    return {
        "generator": cfg.__dict__,
        "example_source_uri": build_mock_sensor_source_uri(
            seed=seed,
            sensors=[{"id_str": n, "low": -30, "high": 30} for n in names]
            or [{"id_str": "s0", "low": -30, "high": 30}],
        ),
    }


@router.websocket("/api/ws/mock/sensors")
async def mock_sensor_ws(websocket: WebSocket) -> None:
    """
    WebSocket-стрим значений датчиков (ObservationSchema).
    Все query-параметры mock-генератора — в URL при подключении.
    """
    await websocket.accept()
    query = {k: str(v) for k, v in websocket.query_params.multi_items()}
    if "seed" not in query:
        await websocket.send_json({"error": "Обязателен query-параметр seed"})
        await websocket.close(code=4400)
        return

    try:
        runtime = parse_mock_stream_query(query)
    except (ValueError, KeyError, json.JSONDecodeError) as e:
        await websocket.send_json({"error": f"Некорректные параметры стрима: {e}"})
        await websocket.close(code=4400)
        return

    try:
        async for payload in stream_sensor_observations(runtime):
            await websocket.send_json(payload.model_dump(mode="json"))
    except WebSocketDisconnect:
        pass


@router.get("/meta/sine-sensor-defaults")
def sine_sensor_defaults(
    seed: int = Query(..., description="Базовый seed контура"),
    sensor_names: str = Query("", description="id датчиков через запятую"),
) -> dict[str, Any]:
    names = [x.strip() for x in sensor_names.split(",") if x.strip()]
    params = SineStreamParamsIn()
    return {
        "generator": params.model_dump(),
        "example_source_uri": build_sine_sensor_source_uri(
            seed=seed,
            sensors=[{"id_str": n, "low": -30, "high": 30} for n in names]
            or [{"id_str": "s0", "low": -30, "high": 30}],
            params=params,
        ),
    }


@router.websocket("/api/ws/mock/sine-sensors")
async def sine_sensor_ws(websocket: WebSocket) -> None:
    """
    WebSocket-стрим синусоиды с шумом + spikes + plateau.
    Все query-параметры генератора — в URL подключения.
    """
    await websocket.accept()
    query = {k: str(v) for k, v in websocket.query_params.multi_items()}
    if "seed" not in query:
        await websocket.send_json({"error": "Обязателен query-параметр seed"})
        await websocket.close(code=4400)
        return

    try:
        runtime = parse_sine_stream_query(query)
    except (ValueError, KeyError, json.JSONDecodeError) as e:
        await websocket.send_json({"error": f"Некорректные параметры стрима: {e}"})
        await websocket.close(code=4400)
        return

    try:
        async for payload in stream_sine_observations(runtime):
            await websocket.send_json(payload.model_dump(mode="json"))
    except WebSocketDisconnect:
        pass
