from __future__ import annotations

import json

import pytest
from sqlalchemy import create_engine, text

from loops.implementation import SqliteLoopRepository
from loops.types import Sensor


def _bootstrap_schema(engine) -> None:
    """Минимальная схема без values_json, чтобы проверить идемпотентный ALTER."""
    with engine.begin() as conn:
        conn.execute(text('''
            CREATE TABLE IF NOT EXISTS "Loop" (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ui_name TEXT NOT NULL,
                source_uri TEXT NOT NULL,
                alert_uri TEXT NOT NULL,
                source_params TEXT NOT NULL DEFAULT '{}',
                infer_config TEXT NOT NULL DEFAULT '{}',
                is_hidden INTEGER DEFAULT 0,
                current_model_id INTEGER,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
        '''))
        conn.execute(text('''
            CREATE TABLE IF NOT EXISTS Model (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ui_name TEXT NOT NULL,
                loop_id INTEGER NOT NULL,
                model_class TEXT NOT NULL DEFAULT 'composite',
                hyperparams TEXT NOT NULL,
                blob_model_pkl BLOB NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
        '''))
        conn.execute(text('''
            CREATE TABLE IF NOT EXISTS Sensor (
                id_str TEXT NOT NULL,
                ui_name TEXT NOT NULL,
                loop_id INTEGER NOT NULL,
                low REAL,
                high REAL,
                PRIMARY KEY (id_str, loop_id)
            );
        '''))
        # Старая схема Anomaly, без values_json — проверим, что миграция её добавит
        conn.execute(text('''
            CREATE TABLE IF NOT EXISTS Anomaly (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                loop_id INTEGER NOT NULL,
                model_id INTEGER,
                sensor_id TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                kind_str TEXT NOT NULL
            );
        '''))


@pytest.fixture()
def repo(tmp_path):
    db = tmp_path / "test.db"
    engine = create_engine(f"sqlite:///{db.as_posix()}", future=True)
    _bootstrap_schema(engine)
    repo = SqliteLoopRepository(engine)  # noqa: F841 — миграция запускается в __init__
    return repo


def _create_loop_with_model(repo: SqliteLoopRepository) -> tuple[int, int]:
    loop = repo.create_loop(
        ui_name="t",
        sensors=[Sensor(id_str="s0", ui_name="s0", low=0, high=1)],
        source_uri="ws://x",
        alert_uri="ws://a",
        source_params={"seed": 1},
        infer_config={},
    )
    model = repo.add_model(
        loop_id=loop.id,
        ui_name="m",
        model_class="composite",
        hyperparams={},
        blob_model_pkl=b"\x00",
    )
    return loop.id, model.id


def test_migration_adds_values_json_column(repo):
    with repo.engine.begin() as conn:
        cols = {
            r["name"]
            for r in conn.execute(text('PRAGMA table_info("Anomaly")')).mappings()
        }
    assert "values_json" in cols


def test_save_and_list_anomaly_roundtrips_values(repo):
    loop_id, model_id = _create_loop_with_model(repo)
    payload = {"s0": 1.5, "s1": -2.0}
    repo.save_anomaly(
        loop_id=loop_id,
        model_id=model_id,
        sensor_id="s0",
        kind_str="spike",
        values_json=json.dumps(payload),
    )
    rows = repo.list_anomalies(loop_id, hours=24)
    assert len(rows) == 1
    assert rows[0].values_json is not None
    assert json.loads(rows[0].values_json) == payload


def test_save_anomaly_without_values_keeps_null(repo):
    loop_id, model_id = _create_loop_with_model(repo)
    repo.save_anomaly(
        loop_id=loop_id,
        model_id=model_id,
        sensor_id="s0",
        kind_str="spike",
    )
    rows = repo.list_anomalies(loop_id, hours=24)
    assert len(rows) == 1
    assert rows[0].values_json is None
