from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

_API = Path(__file__).resolve().parent
for p in (_API.parent, _API.parent / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from api.mock_stream import effective_mock_seed, time_bucket_10s


def test_time_bucket_10s_rounds_down():
    t = datetime(2024, 1, 1, 12, 0, 7, tzinfo=timezone.utc)
    assert time_bucket_10s(t) == int(t.timestamp()) // 10


def test_effective_mock_seed_adds_bucket():
    base = 42
    t = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    assert effective_mock_seed(base, t) == base + time_bucket_10s(t)


def test_same_10s_window_same_effective_seed():
    t1 = datetime(2024, 1, 1, 12, 0, 3, tzinfo=timezone.utc)
    t2 = datetime(2024, 1, 1, 12, 0, 9, tzinfo=timezone.utc)
    assert effective_mock_seed(7, t1) == effective_mock_seed(7, t2)
