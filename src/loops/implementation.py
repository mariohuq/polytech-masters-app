from collections import defaultdict
import functools
import json
from typing import Any
from sqlalchemy import Engine, text
from .types import LoopRepository, Loop, Model, Sensor 


def with_transaction(method):
    """
    Decorator that intercepts repository method calls, opens a transactional
    connection context from the engine, binds it to 'self.conn', executes 
    the method, and safely cleans up/commits afterward.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        # Open an atomic context manager block from the engine pool.
        # engine.begin() automatically issues a COMMIT on success or ROLLBACK on error.
        with self.engine.begin() as conn:
            # Temporarily attach the active connection to the repository instance
            self.conn = conn
            try:
                return method(self, *args, **kwargs)
            finally:
                # Always remove the reference when exiting to keep the class clean
                del self.conn
                
    return wrapper


class SqliteLoopRepository(LoopRepository):
    def __init__(self, engine: Engine):
        """
        Initializes the repository with an active SQLAlchemy Connection context.
        """
        self.engine = engine

        with engine.connect() as conn:
            assert conn.execute(text("SELECT 1;")).scalar() == 1

    # --- Loop Management ---

    @with_transaction
    def create_loop(
        self, 
        ui_name: str, 
        sensors: list[Sensor],
        source_uri: str,
        alert_uri: str
    ) -> Loop:
        # Insert the Loop record
        loop_stmt = text("""
            INSERT INTO "Loop" (ui_name, source_uri, alert_uri)
            VALUES (:ui_name, :source_uri, :alert_uri)
            RETURNING id;
        """)
        loop_id = self.conn.execute(
            loop_stmt, 
            {
                "ui_name": ui_name, 
                "source_uri": source_uri, 
                "alert_uri": alert_uri
            }
        ).scalar_one()

        if sensors:
            sensor_stmt = text("""
                INSERT INTO Sensor (id_str, ui_name, loop_id)
                VALUES (:id_str, :ui_name, :loop_id);
            """)
            # Single execute call for all sensors (SQLAlchemy handles bulk mapping)
            self.conn.execute(
                sensor_stmt,
                [{"id_str": s.id_str, "ui_name": s.ui_name, "loop_id": loop_id} for s in sensors]
            )

        return Loop(
            id=loop_id,
            ui_name=ui_name,
            source_uri=source_uri,
            alert_uri=alert_uri,
            is_hidden=False,
            current_model=None,
            sensors=sensors,
            models=[]
        )

    @with_transaction
    def remove_loop(self, loop_id: int) -> None:
        """Flips the is_hidden flag to 1 (True) to soft-delete the loop."""
        stmt = text("""
            UPDATE "Loop"
            SET is_hidden = 1
            WHERE id = :loop_id;
        """)
        self.conn.execute(stmt, {"loop_id": loop_id})

    @with_transaction
    def _get_loops_one_query(self) -> list[Loop]:
        # Single query using SQLite JSON aggregation to nest collections
        stmt = text("""
            SELECT 
                l.id,
                l.ui_name,
                l.source_uri,
                l.alert_uri,
                l.is_hidden,
                
                -- 1. Construct the nested current active model (or NULL if none matching)
                (
                    SELECT json_object(
                        'id', cm.id,
                        'loop_id', cm.loop_id,
                        'ui_name', cm.ui_name,
                        'hyperparams', json(cm.hyperparams),
                        'blob_model_pkl', cm.blob_model_pkl
                    )
                    FROM Model cm WHERE cm.id = l.current_model_id
                ) AS current_model_json,

                -- 2. Aggregate all sensors as a JSON array of objects
                (
                    SELECT COALESCE(json_group_array(json_object(
                        'id_str', s.id_str,
                        'ui_name', s.ui_name
                    )), '[]')
                    FROM Sensor s WHERE s.loop_id = l.id
                ) AS sensors_json,

                -- 3. Aggregate all child models trained for this loop as a JSON array of objects
                (
                    SELECT COALESCE(json_group_array(json_object(
                        'id', m.id,
                        'loop_id', m.loop_id,
                        'ui_name', m.ui_name,
                        'hyperparams', json(m.hyperparams),
                        'blob_model_pkl', m.blob_model_pkl
                    )), '[]')
                    FROM Model m WHERE m.loop_id = l.id
                ) AS models_json

            FROM "Loop" l
            WHERE l.is_hidden = 0;
        """)

        res = self.conn.execute(stmt).mappings().all()
        
        loops: list[Loop] = []
        for row in res:
            # Parse out current model metadata (Handles conditional NULLs)
            cm_data = row["current_model_json"]
            current_model = None
            if cm_data:
                cm = json.loads(cm_data)
                current_model = Model(
                    id=cm["id"],
                    loop_id=cm["loop_id"],
                    ui_name=cm["ui_name"],
                    hyperparams=cm["hyperparams"],
                    blob_model_pkl=cm["blob_model_pkl"]
                )

            # Reconstruct the child sensors array
            sensors = [
                Sensor(id_str=s["id_str"], ui_name=s["ui_name"])
                for s in json.loads(row["sensors_json"])
                # SQLite json_group_array over an empty set can return '[null]', filter it
                if s is not None and s.get("id_str") is not None
            ]

            # Reconstruct the related models array
            models = [
                Model(
                    id=m["id"],
                    loop_id=m["loop_id"],
                    ui_name=m["ui_name"],
                    hyperparams=m["hyperparams"],
                    blob_model_pkl=m["blob_model_pkl"]
                )
                for m in json.loads(row["models_json"])
                if m is not None and m.get("id") is not None
            ]

            loops.append(Loop(
                id=row["id"],
                ui_name=row["ui_name"],
                source_uri=row["source_uri"],
                alert_uri=row["alert_uri"],
                is_hidden=bool(row["is_hidden"]),
                current_model=current_model,
                sensors=sensors,
                models=models
            ))

        return loops

    @with_transaction
    def get_loops(self) -> list[Loop]:
        # 1. Fetch active loops only
        loops_res = self.conn.execute(
            text('SELECT * FROM "Loop" WHERE is_hidden = 0;')
        ).mappings().all()
        
        if not loops_res:
            return []

        # 2. Fetch all tracked sensors allocated to any loop
        sensors_res = self.conn.execute(
            text('SELECT id_str, ui_name, loop_id FROM Sensor WHERE loop_id IS NOT NULL;')
        ).mappings().all()

        # 3. Fetch all registered machine learning models
        models_res = self.conn.execute(
            text('SELECT id, loop_id, ui_name, hyperparams, blob_model_pkl FROM Model;')
        ).mappings().all()

        # 4. Group child records using defaultdict(list) to cleanly map relations in-memory
        sensors_by_loop: dict[int, list[Sensor]] = defaultdict(list)
        for s in sensors_res:
            sensors_by_loop[s["loop_id"]].append(
                Sensor(id_str=s["id_str"], ui_name=s["ui_name"])
            )

        models_by_loop: dict[int, list[Model]] = defaultdict(list)
        models_by_id: dict[int, Model] = {}
        
        for m in models_res:
            model_obj = Model(
                id=m["id"],
                loop_id=m["loop_id"],
                ui_name=m["ui_name"],
                hyperparams=json.loads(m["hyperparams"]),
                blob_model_pkl=m["blob_model_pkl"]
            )
            models_by_loop[m["loop_id"]].append(model_obj)
            models_by_id[m["id"]] = model_obj

        # 5. Assemble fully constructed aggregate Loop domain entities
        loops: list[Loop] = []
        for l in loops_res:
            lid = l["id"]
            current_mid = l["current_model_id"]
            
            loops.append(Loop(
                id=lid,
                ui_name=l["ui_name"],
                source_uri=l["source_uri"],
                alert_uri=l["alert_uri"],
                is_hidden=bool(l["is_hidden"]),
                current_model=models_by_id.get(current_mid) if current_mid else None,
                sensors=sensors_by_loop[lid],  # Missing keys cleanly yield empty list []
                models=models_by_loop[lid]     # Missing keys cleanly yield empty list []
            ))

        return loops

    # --- Model Management ---
    @with_transaction
    def add_model(
        self,
        loop_id: int, 
        ui_name: str, 
        hyperparams: dict[str, Any], 
        blob_model_pkl: bytes
    ) -> Model:
        stmt = text("""
            INSERT INTO Model (loop_id, ui_name, hyperparams, blob_model_pkl)
            VALUES (:loop_id, :ui_name, :hyperparams, :blob_model_pkl)
            RETURNING id;
        """)
        model_id = self.conn.execute(
            stmt,
            {
                "loop_id": loop_id,
                "ui_name": ui_name,
                "hyperparams": json.dumps(hyperparams),
                "blob_model_pkl": blob_model_pkl
            }
        ).scalar_one()

        return Model(
            id=model_id,
            loop_id=loop_id,
            ui_name=ui_name,
            hyperparams=hyperparams,
            blob_model_pkl=blob_model_pkl
        )

    @with_transaction
    def remove_model(self, model_id: int) -> None:
        stmt = text("""
            DELETE FROM Model 
            WHERE id = :model_id 
              AND id NOT IN (
                  SELECT current_model_id 
                  FROM "Loop"
                  WHERE current_model_id IS NOT NULL
              );
        """)
        result = self.conn.execute(stmt, {"model_id": model_id})
        if result.rowcount > 0:
            return
        raise ValueError("Can't remove current model!")
        
    @with_transaction
    def get_models_by_loop(self, loop_id: int) -> list[Model]:
        stmt = text("""
            SELECT id, loop_id, ui_name, hyperparams, blob_model_pkl 
            FROM Model 
            WHERE loop_id = :loop_id;
        """)
        res = self.conn.execute(stmt, {"loop_id": loop_id}).mappings().all()
        
        return [
            Model(
                id=row["id"],
                loop_id=row["loop_id"],
                ui_name=row["ui_name"],
                hyperparams=json.loads(row["hyperparams"]) if row["hyperparams"] else {},
                blob_model_pkl=row["blob_model_pkl"]
            )
            for row in res
        ]

    @with_transaction
    def set_current_model(self, loop_id: int, model_id: int) -> None:
        stmt = text("""
            UPDATE "Loop" 
            SET current_model_id = :model_id 
            WHERE id = :loop_id;
        """)
        self.conn.execute(stmt, {"model_id": model_id, "loop_id": loop_id})