from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_API = Path(__file__).resolve().parent
_SRC = _API.parent / "src"
for p in (_API.parent, _SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from api.generator import MockSeriesGenerator


def test_oob_label_only_on_range_entry():
    gen = MockSeriesGenerator(1)
    names = ["a"]
    bounds = {"a": (-1.0, 1.0)}

    gt1 = gen.step_ground_truth(names, np.array([5.0], dtype=np.float32), bounds)
    assert gt1 == [("a", "out-of-bound")]

    gt2 = gen.step_ground_truth(names, np.array([5.0], dtype=np.float32), bounds)
    assert gt2 == []

    gen.step_ground_truth(names, np.array([0.0], dtype=np.float32), bounds)
    gt3 = gen.step_ground_truth(names, np.array([5.0], dtype=np.float32), bounds)
    assert gt3 == [("a", "out-of-bound")]


def test_plateau_continuation_emits_no_glitch():
    gen = MockSeriesGenerator(99)
    gen._plateau_left = 3
    gen._plateau_value = np.zeros(gen.n_features)
    gen.next_row()
    assert gen._last_step_events == []
    assert gen.step_ground_truth(["s0"], np.zeros(1), None) == []


def test_plateau_start_emits_glitch():
    gen = MockSeriesGenerator(7)
    gen.plateau_prob = 1.0
    gen._rng = np.random.default_rng(0)
    row = gen.next_row()
    labels = gen.step_ground_truth(["s0"], row[:1], None)
    assert ("s0", "glitch") in labels
