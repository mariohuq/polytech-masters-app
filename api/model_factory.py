from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import io

import joblib
import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from infer.implementation import CompositeDetect  
from infer.types import Detect, Detector, Transformer  
from models import (  
    BoundsDetector,
    HighPassFilterTransformer,
    ProbabilisticStuckSignalDetector,
    RobustRollingOutlierLookahead,
)

MODEL_CLASS_COMPOSITE = "composite"

_DETECTOR_BUILDERS: dict[str, type] = {
    "bounds": BoundsDetector,
    "out-of-bound": BoundsDetector,
    "spike": RobustRollingOutlierLookahead,
    "robust_rolling_lookahead": RobustRollingOutlierLookahead,
    "glitch": ProbabilisticStuckSignalDetector,
    "probabilistic_stuck": ProbabilisticStuckSignalDetector,
}


def _build_transformer(spec: dict[str, Any] | None) -> Transformer:
    spec = spec or {"class": "high_pass"}
    cls = spec.get("class", "high_pass")
    params = spec.get("params") or {}
    if cls in ("high_pass", "HighPassFilterTransformer"):
        return HighPassFilterTransformer(**params)
    raise ValueError(f"Unknown transformer class: {cls!r}")


def _build_detector(kind: str, params: dict[str, Any]) -> Detector:
    key = kind.replace("_", "-") if kind == "out_of_bound" else kind
    builder = _DETECTOR_BUILDERS.get(kind) or _DETECTOR_BUILDERS.get(key)
    if builder is None:
        raise ValueError(f"Unknown detector kind: {kind!r}")
    return builder(**params)


def build_composite_detect(hyperparams: dict[str, Any]) -> CompositeDetect:
    """
    Ожидаемый JSON (как в todo/ui.txt):

    {
      "transformer": {"class": "high_pass", "params": {}},
      "models": {
        "out-of-bound": {"class": "bounds", "params": {"bounds": {"a": [-1, 21]}}},
        "spike": {"class": "robust_rolling_lookahead", "params": {"window": 25}},
        "glitch": {"class": "probabilistic_stuck", "params": {"window_size": 15}}
      }
    }
    """
    transformer = _build_transformer(hyperparams.get("transformer"))
    raw_models = hyperparams.get("models") or {}
    detectors: dict[str, Detector] = {}
    for alert_kind, spec in raw_models.items():
        if isinstance(spec, dict) and "params" in spec:
            cls = spec.get("class", alert_kind)
            params = spec.get("params") or {}
        else:
            cls, params = alert_kind, spec if isinstance(spec, dict) else {}
        detectors[alert_kind] = _build_detector(str(cls), params)
    return CompositeDetect(transformer=transformer, models=detectors)


def build_detect(model_class: str, hyperparams: dict[str, Any]) -> Detect:
    if model_class != MODEL_CLASS_COMPOSITE:
        raise ValueError(f"Only {MODEL_CLASS_COMPOSITE!r} is supported, got {model_class!r}")
    return build_composite_detect(hyperparams)


def fit_and_serialize(model_class: str, hyperparams: dict[str, Any], n_features: int) -> bytes:
    """Лёгкий fit на синтетике, чтобы объект был готов к predict в CompositeDetect."""
    detect = build_detect(model_class, hyperparams)
    probe = np.random.randn(max(32, 64), max(1, n_features)).astype(np.float32)
    from data import Window  # noqa: E402
    from pandas import Timestamp, Timedelta  # noqa: E402

    ts = [Timestamp("2020-01-01 00:00:00")]
    for i in range(1, probe.shape[0]):
        ts.append(ts[-1] + Timedelta(seconds=1))
    window = Window(
        timestamps=ts,
        sensor_names=[f"s{i}" for i in range(probe.shape[1])],
        values=probe,
    )
    list(detect(window))
    buf = io.BytesIO()
    joblib.dump(detect, buf)
    return buf.getvalue()


def load_detect(blob: bytes) -> Detect:
    return joblib.load(io.BytesIO(blob))
