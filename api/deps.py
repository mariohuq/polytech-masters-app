from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

# src/ на PYTHONPATH (data, loops, infer, models)
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from loops.implementation import SqliteLoopRepository  
from loops.types import LoopRepository  

_DEFAULT_DB = Path(__file__).resolve().parents[1] / "data" / "db_data" / "data.db"


def database_url() -> str:
    return os.environ.get("DATABASE_URL", f"sqlite:///{_DEFAULT_DB.as_posix()}")


@lru_cache
def get_engine() -> Engine:
    url = database_url()
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    _DEFAULT_DB.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(url, echo=False, connect_args=connect_args)


@lru_cache
def get_loop_repo() -> LoopRepository:
    return SqliteLoopRepository(get_engine())


def public_base_url() -> str:
    return os.environ.get("PUBLIC_API_BASE", "http://127.0.0.1:8765").rstrip("/")
