from __future__ import annotations

import asyncio
from dataclasses import dataclass


@dataclass(frozen=True)
class AnomalySaveJob:
    loop_id: int
    model_id: int | None
    sensor_id: str
    kind_str: str
    timestamp: str


class AnomalyPersistWorker:
    """Один фоновый воркер на соединение: очередь + последовательная запись в БД."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[AnomalySaveJob | None] | None = None
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is not None:
            return
        self._queue = asyncio.Queue(maxsize=500)
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._queue is None or self._task is None:
            return
        await self._queue.put(None)
        try:
            await self._task
        finally:
            self._task = None
            self._queue = None

    def enqueue(self, job: AnomalySaveJob) -> None:
        if self._queue is None:
            return
        try:
            self._queue.put_nowait(job)
        except asyncio.QueueFull:
            pass

    async def _run(self) -> None:
        from api.deps import get_loop_repo

        repo = get_loop_repo()
        assert self._queue is not None
        while True:
            job = await self._queue.get()
            if job is None:
                return
            await asyncio.to_thread(
                repo.save_anomaly,
                job.loop_id,
                job.model_id,
                job.sensor_id,
                job.kind_str,
                job.timestamp,
            )
