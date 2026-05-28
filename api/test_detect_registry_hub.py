from __future__ import annotations

import sys
from pathlib import Path

_API = Path(__file__).resolve().parent
for p in (_API.parent, _API.parent / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from infer.implementation import DummyDetect, PklDetectRegistry

from api.detect_registry_hub import register, reload_loop, unregister


def test_reload_loop_updates_registered_registry(monkeypatch):
    reg = PklDetectRegistry(DummyDetect(), model_id=1)

    class _Loop:
        current_model = type("M", (), {"id": 99, "blob_model_pkl": b""})()

    monkeypatch.setattr(
        "api.detect_registry_hub.get_loop_repo",
        lambda: type(
            "R",
            (),
            {"get_loop": lambda _self, _lid: _Loop()},
        )(),
    )
    monkeypatch.setattr(
        "api.detect_registry_hub.load_detect_for_loop",
        lambda _loop: DummyDetect(),
    )

    register(7, reg)
    try:
        mid = reload_loop(7)
        assert mid == 99
        assert reg.model_id == 99
    finally:
        unregister(7, reg)
