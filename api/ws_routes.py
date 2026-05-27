from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime
from typing import Any, AsyncIterator
from urllib.parse import parse_qs, urlparse

import numpy as np
from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect
import websockets

from api.deps import get_loop_repo
from api.generator import MockSeriesGenerator
from api.mock_stream import effective_mock_seed
from api.pipeline import build_inferist
from data import Alert, Observation, ObservationSchema

router = APIRouter(tags=["ws"])


def _parse_seed_from_uri(uri: str) -> int | None:
    if "seed=" in uri:
        q = parse_qs(urlparse(uri).query)
        if "seed" in q:
            return int(q["seed"][0])
    m = re.search(r"seed=(\d+)", uri)
    return int(m.group(1)) if m else None


async def _mock_observations(
    seed: int, sensor_names: list[str], sleep_s: float = 0.05
) -> AsyncIterator[Observation]:
    gen = MockSeriesGenerator(effective_mock_seed(seed))
    while True:
        row = gen.next_row()
        values = np.asarray(row, dtype=np.float32)
        if len(sensor_names) < values.shape[0]:
            values = values[: len(sensor_names)]
        elif len(sensor_names) > values.shape[0]:
            pad = np.zeros(len(sensor_names) - values.shape[0], dtype=np.float32)
            values = np.concatenate([values, pad])
        yield Observation(
            timestamp=datetime.now(),
            sensor_names=sensor_names,
            values=values,
        )
        if sleep_s > 0:
            await asyncio.sleep(sleep_s)


async def _observation_stream(loop_id: int) -> AsyncIterator[Observation]:
    loop = get_loop_repo().get_loop(loop_id)
    if loop is None:
        raise HTTPException(404, "Контур не найден")
    seed = loop.source_params.get("seed")
    if seed is None:
        seed = _parse_seed_from_uri(loop.source_uri)
    if seed is None:
        raise HTTPException(400, "Не задан seed для mock-источника")
    names = [s.id_str for s in loop.sensors] or [
        f"s{i}" for i in range(MockSeriesGenerator(int(seed)).n_features)
    ]
    async for obs in _mock_observations(int(seed), names):
        yield obs


def _alert_to_json(a: Alert) -> dict[str, Any]:
    return {
        "timestamp": a.timestamp.isoformat() if hasattr(a.timestamp, "isoformat") else str(a.timestamp),
        "sensor": a.sensorname,
        "kind": a.kind,
    }


async def read_from_ws(source_uri) -> AsyncIterator[Observation]:
    """
    Consumes JSON data streamed to the FastAPI WebSocket endpoint 
    and yields parsed Observation NamedTuples.
    """
    try:
        async with websockets.connect(source_uri) as websocket:
        # iter_json() handles the long-lived frame reading loop and clean disconnects safely
            async for data in websocket:
                # Validate payload schema
                parsed_payload = ObservationSchema(**json.loads(data))
                
                # Map back to your target NamedTuple with the required NumPy array structure
                yield Observation(
                    timestamp=parsed_payload.timestamp,
                    sensor_names=parsed_payload.sensor_names,
                    values=np.array(parsed_payload.values, dtype=np.float64)
                )
    except WebSocketDisconnect:
        pass



@router.websocket("/api/ws/chart")
async def ws_chart(
    websocket: WebSocket,
    loop_id: int = Query(...),
):
    await websocket.accept()
    loop = get_loop_repo().get_loop(loop_id)
    if loop is None:
        await websocket.close(code=4404)
        return
    if loop.current_model is None:
        await websocket.send_json({"error": "Текущая модель не задана"})
        await websocket.close(code=4400)
        return

    infer = build_inferist(loop)
    queue: asyncio.Queue[Observation | None] = asyncio.Queue(maxsize=200)

    async def read_and_send_obs() -> None:
        try:
            async for obs in _observation_stream(loop_id):
                await websocket.send_json({
                    "type": "obs",
                    "timestamp": obs.timestamp.isoformat(),
                    "sensor_names": obs.sensor_names,
                    "values": obs.values.tolist(),
                })
                await queue.put(obs)
        finally:
            await queue.put(None)

    async def _from_queue() -> AsyncIterator[Observation]:
        while True:
            obs = await queue.get()
            if obs is None:
                return
            yield obs

    async def run_infer() -> None:
        async for alert in infer(_from_queue()):
            ts_str = alert.timestamp.isoformat()
            get_loop_repo().save_anomaly(
                loop_id=loop_id,
                model_id=loop.current_model.id if loop.current_model else None,
                sensor_id=alert.sensorname,
                kind_str=alert.kind,
                timestamp=ts_str,
            )
            await websocket.send_json({
                "type": "alert",
                "timestamp": ts_str,
                "sensor": alert.sensorname,
                "kind": alert.kind,
            })

    try:
        await asyncio.gather(read_and_send_obs(), run_infer())
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"error": str(e)})
        except Exception:
            pass
        await websocket.close(code=1011)


@router.websocket("/api/ws/alerts")
async def ws_alerts(
    websocket: WebSocket,
    loop_id: int = Query(...),
):
    await websocket.accept()
    loop = get_loop_repo().get_loop(loop_id)
    if loop is None:
        await websocket.close(code=4404)
        return
    if loop.current_model is None:
        await websocket.send_json({"error": "Текущая модель не задана"})
        await websocket.close(code=4400)
        return

    try:
        infer = build_inferist(loop)
        
        observations: AsyncIterator[Observation] = read_from_ws(loop.source_uri)

        async def persist(alerts: AsyncIterator[Alert]) -> AsyncIterator[Alert]:
            async for alert in alerts:
                get_loop_repo().save_anomaly(
                    loop_id=loop_id,
                    model_id=loop.current_model.id if loop.current_model else None,
                    sensor_id=alert.sensorname,
                    kind_str=alert.kind,
                    timestamp=alert.timestamp.isoformat(),
                )
                yield alert

        stream = infer(observations)
        async for alert in persist(stream):
            await websocket.send_json(_alert_to_json(alert))
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"error": str(e)})
        except Exception:
            pass
        await websocket.close(code=1011)
