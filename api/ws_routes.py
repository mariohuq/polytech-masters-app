from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from api.anomaly_persist import AnomalyPersistWorker, AnomalySaveJob
from api.deps import get_loop_repo
from api.detect_registry_hub import register, unregister
from api.pipeline import build_inferist, load_detect_for_loop
from infer.implementation import PklDetectRegistry
from api.ws_source import read_observation_frames, read_observations
from data import Alert, Observation

router = APIRouter(tags=["ws"])


def _alert_to_json(a: Alert) -> dict[str, Any]:
    return {
        "timestamp": a.timestamp.isoformat()
        if hasattr(a.timestamp, "isoformat")
        else str(a.timestamp),
        "sensor": a.sensorname,
        "kind": a.kind,
    }


def _offer_obs(queue: asyncio.Queue[Observation | None], obs: Observation) -> None:
    """Keep latest observations under backpressure (drop oldest, not newest)."""
    try:
        queue.put_nowait(obs)
        return
    except asyncio.QueueFull:
        pass
    try:
        queue.get_nowait()
    except asyncio.QueueEmpty:
        pass
    try:
        queue.put_nowait(obs)
    except asyncio.QueueFull:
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

    registry = PklDetectRegistry(
        load_detect_for_loop(loop),
        model_id=loop.current_model.id,
    )
    register(loop_id, registry)
    infer = build_inferist(loop, registry=registry)
    queue: asyncio.Queue[Observation | None] = asyncio.Queue(maxsize=32)

    async def _from_queue() -> AsyncIterator[Observation]:
        while True:
            obs = await queue.get()
            if obs is None:
                return
            yield obs

    persist = AnomalyPersistWorker()
    persist.start()

    async def run_infer() -> None:
        try:
            async for alert in infer(_from_queue()):
                ts_str = alert.timestamp.isoformat()
                await websocket.send_json({
                    "type": "alert",
                    "timestamp": ts_str,
                    "sensor": alert.sensorname,
                    "kind": alert.kind,
                })
                persist.enqueue(
                    AnomalySaveJob(
                        loop_id=loop_id,
                        model_id=registry.model_id,
                        sensor_id=alert.sensorname,
                        kind_str=alert.kind,
                        timestamp=ts_str,
                    )
                )
        except asyncio.CancelledError:
            raise

    infer_task = asyncio.create_task(run_infer())

    try:
        async for obs, ground_truth in read_observation_frames(loop.source_uri):
            payload: dict[str, Any] = {
                "type": "obs",
                "timestamp": obs.timestamp.isoformat(),
                "sensor_names": obs.sensor_names,
                "values": obs.values.tolist(),
            }
            if ground_truth:
                payload["ground_truth"] = [
                    {"sensor": sensor, "kind": kind} for sensor, kind in ground_truth
                ]
            await websocket.send_json(payload)
            _offer_obs(queue, obs)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"error": str(e)})
        except Exception:
            pass
        await websocket.close(code=1011)
    finally:
        unregister(loop_id, registry)
        try:
            queue.put_nowait(None)
        except asyncio.QueueFull:
            pass
        infer_task.cancel()
        try:
            await infer_task
        except asyncio.CancelledError:
            pass
        await persist.stop()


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
        observations = read_observations(loop.source_uri)

        model_id = loop.current_model.id if loop.current_model else None
        repo = get_loop_repo()

        async def persist(alerts: AsyncIterator[Alert]) -> AsyncIterator[Alert]:
            async for alert in alerts:
                ts_str = alert.timestamp.isoformat()
                await asyncio.to_thread(
                    repo.save_anomaly,
                    loop_id,
                    model_id,
                    alert.sensorname,
                    alert.kind,
                    ts_str,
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
