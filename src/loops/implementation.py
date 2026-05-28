from __future__ import annotations

import functools
import json
import threading
from collections import defaultdict
from typing import Any

from sqlalchemy import Engine, text

from .types import AnomalyRow, Loop, LoopRepository, Model, Sensor


def with_transaction(method):
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self.engine.begin() as conn:
            self._tls.conn = conn
            try:
                return method(self, *args, **kwargs)
            finally:
                if hasattr(self._tls, "conn"):
                    del self._tls.conn

    return wrapper


class SqliteLoopRepository(LoopRepository):
    def __init__(self, engine: Engine):
        self.engine = engine
        self._tls = threading.local()
        with engine.connect() as conn:
            assert conn.execute(text("SELECT 1;")).scalar() == 1

    @property
    def conn(self):
        c = getattr(self._tls, "conn", None)
        if c is None:
            raise RuntimeError("SqliteLoopRepository: нет активной транзакции")
        return c

    def _row_to_loop(
        self,
        l: dict[str, Any],
        sensors: list[Sensor],
        models: list[Model],
        current: Model | None,
    ) -> Loop:
        return Loop(
            id=l["id"],
            ui_name=l["ui_name"],
            source_uri=l["source_uri"],
            alert_uri=l["alert_uri"],
            source_params=json.loads(l.get("source_params") or "{}"),
            infer_config=json.loads(l.get("infer_config") or "{}"),
            is_hidden=bool(l["is_hidden"]),
            current_model=current,
            sensors=sensors,
            models=models,
            created_at=l.get("created_at"),
        )

    def _load_loop_aggregate(self, loop_id: int) -> Loop | None:
        row = self.conn.execute(
            text('SELECT * FROM "Loop" WHERE id = :id AND is_hidden = 0'),
            {"id": loop_id},
        ).mappings().first()
        if not row:
            return None
        return self._hydrate_loop(dict(row))

    def _hydrate_loop(self, l: dict[str, Any]) -> Loop:
        lid = l["id"]
        sensors_res = self.conn.execute(
            text("SELECT id_str, ui_name, low, high FROM Sensor WHERE loop_id = :lid"),
            {"lid": lid},
        ).mappings().all()
        sensors = [
            Sensor(
                id_str=s["id_str"],
                ui_name=s["ui_name"],
                low=s["low"],
                high=s["high"],
            )
            for s in sensors_res
        ]
        models_res = self.conn.execute(
            text(
                "SELECT id, loop_id, ui_name, model_class, hyperparams, blob_model_pkl "
                "FROM Model WHERE loop_id = :lid"
            ),
            {"lid": lid},
        ).mappings().all()
        models = [
            Model(
                id=m["id"],
                loop_id=m["loop_id"],
                ui_name=m["ui_name"],
                model_class=m["model_class"],
                hyperparams=json.loads(m["hyperparams"] or "{}"),
                blob_model_pkl=m["blob_model_pkl"],
            )
            for m in models_res
        ]
        current = None
        if l.get("current_model_id"):
            current = next((m for m in models if m.id == l["current_model_id"]), None)
        return self._row_to_loop(l, sensors, models, current)

    @with_transaction
    def create_loop(
        self,
        ui_name: str,
        sensors: list[Sensor],
        source_uri: str,
        alert_uri: str,
        source_params: dict[str, Any],
        infer_config: dict[str, Any],
    ) -> Loop:
        loop_id = self.conn.execute(
            text("""
                INSERT INTO "Loop" (ui_name, source_uri, alert_uri, source_params, infer_config)
                VALUES (:ui_name, :source_uri, :alert_uri, :source_params, :infer_config)
                RETURNING id;
            """),
            {
                "ui_name": ui_name,
                "source_uri": source_uri,
                "alert_uri": alert_uri,
                "source_params": json.dumps(source_params),
                "infer_config": json.dumps(infer_config),
            },
        ).scalar_one()

        if sensors:
            self.conn.execute(
                text("""
                    INSERT INTO Sensor (id_str, ui_name, loop_id, low, high)
                    VALUES (:id_str, :ui_name, :loop_id, :low, :high);
                """),
                [
                    {
                        "id_str": s.id_str,
                        "ui_name": s.ui_name,
                        "loop_id": loop_id,
                        "low": s.low,
                        "high": s.high,
                    }
                    for s in sensors
                ],
            )

        loop = self._load_loop_aggregate(loop_id)
        assert loop is not None
        return loop

    @with_transaction
    def remove_loop(self, loop_id: int) -> None:
        self.conn.execute(
            text('UPDATE "Loop" SET is_hidden = 1 WHERE id = :loop_id'),
            {"loop_id": loop_id},
        )

    @with_transaction
    def get_loops(self) -> list[Loop]:
        rows = self.conn.execute(
            text('SELECT * FROM "Loop" WHERE is_hidden = 0 ORDER BY id DESC')
        ).mappings().all()
        return [self._hydrate_loop(dict(r)) for r in rows]

    @with_transaction
    def get_loop(self, loop_id: int) -> Loop | None:
        return self._load_loop_aggregate(loop_id)

    @with_transaction
    def add_model(
        self,
        loop_id: int,
        ui_name: str,
        model_class: str,
        hyperparams: dict[str, Any],
        blob_model_pkl: bytes,
    ) -> Model:
        model_id = self.conn.execute(
            text("""
                INSERT INTO Model (loop_id, ui_name, model_class, hyperparams, blob_model_pkl)
                VALUES (:loop_id, :ui_name, :model_class, :hyperparams, :blob_model_pkl)
                RETURNING id;
            """),
            {
                "loop_id": loop_id,
                "ui_name": ui_name,
                "model_class": model_class,
                "hyperparams": json.dumps(hyperparams),
                "blob_model_pkl": blob_model_pkl,
            },
        ).scalar_one()

        cur = self.conn.execute(
            text('SELECT current_model_id FROM "Loop" WHERE id = :loop_id'),
            {"loop_id": loop_id},
        ).scalar()
        if cur is None:
            self.conn.execute(
                text('UPDATE "Loop" SET current_model_id = :mid WHERE id = :loop_id'),
                {"mid": model_id, "loop_id": loop_id},
            )

        return Model(
            id=model_id,
            loop_id=loop_id,
            ui_name=ui_name,
            model_class=model_class,
            hyperparams=hyperparams,
            blob_model_pkl=blob_model_pkl,
        )

    @with_transaction
    def remove_model(self, model_id: int) -> None:
        result = self.conn.execute(
            text("""
                DELETE FROM Model
                WHERE id = :model_id
                  AND id NOT IN (
                      SELECT current_model_id FROM "Loop" WHERE current_model_id IS NOT NULL
                  );
            """),
            {"model_id": model_id},
        )
        if result.rowcount == 0:
            raise ValueError("Can't remove current model!")

    @with_transaction
    def update_loop_infer_config(self, loop_id: int, infer_config: dict[str, Any]) -> Loop:
        row = self.conn.execute(
            text('SELECT id FROM "Loop" WHERE id = :id AND is_hidden = 0'),
            {"id": loop_id},
        ).first()
        if row is None:
            raise ValueError(f"Loop {loop_id} not found")
        self.conn.execute(
            text('UPDATE "Loop" SET infer_config = :infer_config WHERE id = :id'),
            {"id": loop_id, "infer_config": json.dumps(infer_config)},
        )
        loop = self._load_loop_aggregate(loop_id)
        if loop is None:
            raise ValueError(f"Loop {loop_id} not found")
        return loop

    @with_transaction
    def update_model(
        self,
        model_id: int,
        hyperparams: dict[str, Any],
        blob_model_pkl: bytes,
    ) -> Model:
        row = self.conn.execute(
            text("SELECT * FROM Model WHERE id = :mid"),
            {"mid": model_id},
        ).mappings().first()
        if row is None:
            raise ValueError(f"Model {model_id} not found")
        self.conn.execute(
            text("""
                UPDATE Model
                SET hyperparams = :hyperparams, blob_model_pkl = :blob
                WHERE id = :mid
            """),
            {
                "mid": model_id,
                "hyperparams": json.dumps(hyperparams),
                "blob": blob_model_pkl,
            },
        )
        return Model(
            id=model_id,
            loop_id=row["loop_id"],
            ui_name=row["ui_name"],
            model_class=row["model_class"],
            hyperparams=hyperparams,
            blob_model_pkl=blob_model_pkl,
        )

    @with_transaction
    def set_current_model(self, loop_id: int, model_id: int) -> None:
        owned = self.conn.execute(
            text("SELECT 1 FROM Model WHERE id = :mid AND loop_id = :lid"),
            {"mid": model_id, "lid": loop_id},
        ).first()
        if not owned:
            raise ValueError("Model does not belong to loop")
        self.conn.execute(
            text('UPDATE "Loop" SET current_model_id = :mid WHERE id = :lid'),
            {"mid": model_id, "lid": loop_id},
        )

    @with_transaction
    def save_anomaly(
        self,
        loop_id: int,
        model_id: int | None,
        sensor_id: str,
        kind_str: str,
        timestamp: str | None = None,
    ) -> None:
        if timestamp:
            self.conn.execute(
                text("""
                    INSERT INTO Anomaly (loop_id, model_id, sensor_id, kind_str, timestamp)
                    VALUES (:loop_id, :model_id, :sensor_id, :kind_str, :timestamp);
                """),
                {
                    "loop_id": loop_id,
                    "model_id": model_id,
                    "sensor_id": sensor_id,
                    "kind_str": kind_str,
                    "timestamp": timestamp,
                },
            )
        else:
            self.conn.execute(
                text("""
                    INSERT INTO Anomaly (loop_id, model_id, sensor_id, kind_str)
                    VALUES (:loop_id, :model_id, :sensor_id, :kind_str);
                """),
                {
                    "loop_id": loop_id,
                    "model_id": model_id,
                    "sensor_id": sensor_id,
                    "kind_str": kind_str,
                },
            )

    @with_transaction
    def list_anomalies(
        self, loop_id: int, hours: int = 24, limit: int = 50
    ) -> list[AnomalyRow]:
        rows = self.conn.execute(
            text("""
                SELECT id, loop_id, model_id, sensor_id, timestamp, kind_str
                FROM Anomaly
                WHERE loop_id = :loop_id
                  AND timestamp >= datetime('now', :offset)
                ORDER BY timestamp DESC
                LIMIT :limit;
            """),
            {
                "loop_id": loop_id,
                "offset": f"-{int(hours)} hours",
                "limit": int(limit),
            },
        ).mappings().all()
        return [
            AnomalyRow(
                id=r["id"],
                loop_id=r["loop_id"],
                model_id=r["model_id"],
                sensor_id=r["sensor_id"],
                timestamp=str(r["timestamp"]),
                kind_str=r["kind_str"],
            )
            for r in rows
        ]
