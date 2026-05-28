from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlparse

import numpy as np
import websockets
from websockets.exceptions import ConnectionClosed

from api.deps import public_base_url
from data import AlertKind, Observation, ObservationSchema


def resolve_source_ws_url(source_uri: str, *, base_url: str | None = None) -> str:
    """Относительный путь из БД → ws://… для клиента websockets."""
    uri = source_uri.strip()
    if uri.startswith("ws://") or uri.startswith("wss://"):
        return uri
    base = (base_url or public_base_url()).rstrip("/")
    if uri.startswith("http://") or uri.startswith("https://"):
        return uri.replace("https://", "wss://").replace("http://", "ws://")
    path = uri if uri.startswith("/") else f"/{uri}"
    return base.replace("https://", "wss://").replace("http://", "ws://") + path


def _parse_message(raw: str | bytes) -> ObservationSchema:
    if isinstance(raw, bytes):
        raw = raw.decode()
    data = json.loads(raw)
    if isinstance(data, str):
        data = json.loads(data)
    return ObservationSchema.model_validate(data)


def _to_observation(payload: ObservationSchema) -> Observation:
    return Observation(
        timestamp=payload.timestamp,
        sensor_names=list(payload.sensor_names),
        values=np.asarray(payload.values, dtype=np.float32),
    )


def _ground_truth_from_payload(
    payload: ObservationSchema,
) -> list[tuple[str, AlertKind]]:
    if not payload.ground_truth:
        return []
    return [(m.sensor, m.kind) for m in payload.ground_truth]


async def read_observation_frames(
    source_uri: str,
    *,
    base_url: str | None = None,
) -> AsyncIterator[tuple[Observation, list[tuple[str, AlertKind]]]]:
    """Читает стрим датчиков по source_uri (websockets)."""
    url = resolve_source_ws_url(source_uri, base_url=base_url)
    async with websockets.connect(url) as ws:
        try:
            async for raw in ws:
                payload = _parse_message(raw)
                yield _to_observation(payload), _ground_truth_from_payload(payload)
        except ConnectionClosed:
            return


async def read_observations(
    source_uri: str,
    *,
    base_url: str | None = None,
) -> AsyncIterator[Observation]:
    async for obs, _gt in read_observation_frames(source_uri, base_url=base_url):
        yield obs
