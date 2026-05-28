from __future__ import annotations

import sys
from pathlib import Path

_API = Path(__file__).resolve().parent
for p in (_API.parent, _API.parent / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from api.mock_sensor_stream import (
    MockStreamParamsIn,
    build_mock_sensor_source_uri,
    parse_mock_stream_query,
)
from api.ws_source import resolve_source_ws_url


def test_build_source_uri_contains_generator_params():
    uri = build_mock_sensor_source_uri(
        seed=42,
        sensors=[
            {"id_str": "T1", "low": -30, "high": 30},
            {"id_str": "P1", "low": -5, "high": 5},
        ],
        params=MockStreamParamsIn(step_sigma=0.9, sleep_ms=200),
    )
    assert uri.startswith("/api/ws/mock/sensors?")
    assert "seed=42" in uri
    assert "step_sigma=0.9" in uri
    assert "sensor_names=T1%2CP1" in uri or "sensor_names=T1,P1" in uri
    assert "bounds=" in uri


def test_parse_roundtrip():
    sensors = [{"id_str": "a", "low": -1.0, "high": 1.0}]
    uri = build_mock_sensor_source_uri(seed=7, sensors=sensors)
    q = uri.split("?", 1)[1]
    from urllib.parse import parse_qs

    query = {k: v[0] for k, v in parse_qs(q).items()}
    runtime = parse_mock_stream_query(query)
    assert runtime.base_seed == 7
    assert "a" in runtime.sensor_names


def test_resolve_ws_url_relative():
    url = resolve_source_ws_url(
        "/api/ws/mock/sensors?seed=1",
        base_url="http://127.0.0.1:8765",
    )
    assert url == "ws://127.0.0.1:8765/api/ws/mock/sensors?seed=1"
