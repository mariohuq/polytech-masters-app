from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import joblib

from infer.implementation import (
    AlertFatigueFilter,
    ChainFilter,
    CompositeDetect,
    DuplicatesFilter,
    FixedSizeBuffer,
    Inferist,
    PklDetectRegistry,
)
from infer.types import Detect, Infer
from loops.types import Loop


def load_detect_for_loop(loop: Loop) -> Detect:
    if loop.current_model is None:
        raise ValueError("Текущая модель не задана")
    detect: Detect = joblib.load(io.BytesIO(loop.current_model.blob_model_pkl))
    if isinstance(detect, CompositeDetect):
        buf_cfg = (loop.infer_config or {}).get("buffer") or {}
        detect.refit_every = max(1, int(buf_cfg.get("refit_every", 20)))
        detect.emit_last_n = max(1, int(buf_cfg.get("emit_last_n", 1)))
        detect.is_fitted = False
        detect._call_count = 0
    return detect


def build_inferist(loop: Loop, registry: PklDetectRegistry | None = None) -> Infer:
    cfg = loop.infer_config or {}
    buf_cfg = cfg.get("buffer") or {}
    window_size = int(buf_cfg.get("window_size", 25))
    stride = int(buf_cfg.get("stride", 1))

    filters_cfg = cfg.get("filters") or {}
    chain_specs = filters_cfg.get("chain") or [
        {"class": "duplicates", "params": {"window_size_seconds": 47}},
        {"class": "alert_fatigue", "params": {"window_size_seconds": 15}},
    ]
    filters = []
    for spec in chain_specs:
        cls = spec.get("class")
        params = spec.get("params") or {}
        if cls == "duplicates":
            filters.append(DuplicatesFilter(**params))
        elif cls == "alert_fatigue":
            filters.append(AlertFatigueFilter(**params))
        else:
            raise ValueError(f"Unknown filter: {cls!r}")

    if registry is None:
        registry = PklDetectRegistry(
            load_detect_for_loop(loop),
            model_id=loop.current_model.id if loop.current_model else None,
        )
    buffer = FixedSizeBuffer(window_size=window_size, stride=stride)
    alert_filter = ChainFilter(*filters) if filters else ChainFilter()
    use_executor = bool(buf_cfg.get("use_executor", False))
    return Inferist(
        buffer=buffer,
        registry=registry,
        a_filter=alert_filter,
        use_executor=use_executor,
    )
