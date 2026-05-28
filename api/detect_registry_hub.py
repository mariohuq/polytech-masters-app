from __future__ import annotations

import threading
from collections import defaultdict
from typing import TYPE_CHECKING

from api.deps import get_loop_repo
from api.pipeline import load_detect_for_loop

if TYPE_CHECKING:
    from infer.implementation import PklDetectRegistry

_lock = threading.Lock()
_by_loop: dict[int, list[PklDetectRegistry]] = defaultdict(list)


def register(loop_id: int, registry: PklDetectRegistry) -> None:
    with _lock:
        _by_loop[loop_id].append(registry)


def unregister(loop_id: int, registry: PklDetectRegistry) -> None:
    with _lock:
        regs = _by_loop.get(loop_id)
        if not regs:
            return
        try:
            regs.remove(registry)
        except ValueError:
            pass
        if not regs:
            del _by_loop[loop_id]


def reload_loop(loop_id: int) -> int | None:
    """Подгрузить текущую модель контура во все активные registry (без перезапуска WS)."""
    loop = get_loop_repo().get_loop(loop_id)
    if loop is None or loop.current_model is None:
        return None
    model_id = loop.current_model.id
    with _lock:
        registries = list(_by_loop.get(loop_id, ()))
    for reg in registries:
        reg.set_detect(load_detect_for_loop(loop), model_id=model_id)
    return model_id
