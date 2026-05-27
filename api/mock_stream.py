from __future__ import annotations

from datetime import datetime

MOCK_STREAM_TIME_BUCKET_S = 10


def time_bucket_10s(moment: datetime | None = None) -> int:
    """Unix-время, округлённое вниз до 10 секунд."""
    moment = moment or datetime.now()
    return int(moment.timestamp()) // MOCK_STREAM_TIME_BUCKET_S


def effective_mock_seed(base_seed: int, moment: datetime | None = None) -> int:
    """
    Seed для MockSeriesGenerator на момент запроса/подключения:
    base_seed + unix_time, округлённый до 10 с.
    """
    return int(base_seed) + time_bucket_10s(moment)
