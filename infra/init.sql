PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS "Loop" (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ui_name TEXT NOT NULL,
    source_uri TEXT NOT NULL,
    alert_uri TEXT NOT NULL,
    source_params TEXT NOT NULL DEFAULT '{}',
    infer_config TEXT NOT NULL DEFAULT '{}',
    is_hidden INTEGER DEFAULT 0,
    current_model_id INTEGER,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (current_model_id) REFERENCES Model(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS Model (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ui_name TEXT NOT NULL,
    loop_id INTEGER NOT NULL,
    model_class TEXT NOT NULL DEFAULT 'composite',
    hyperparams TEXT NOT NULL,
    blob_model_pkl BLOB NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (loop_id) REFERENCES "Loop"(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS Sensor (
    id_str TEXT NOT NULL,
    ui_name TEXT NOT NULL,
    loop_id INTEGER NOT NULL,
    low REAL,
    high REAL,
    PRIMARY KEY (id_str, loop_id),
    FOREIGN KEY (loop_id) REFERENCES "Loop"(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS Anomaly (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    loop_id INTEGER NOT NULL,
    model_id INTEGER,
    sensor_id TEXT NOT NULL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    kind_str TEXT NOT NULL,
    FOREIGN KEY (loop_id) REFERENCES "Loop"(id) ON DELETE CASCADE,
    FOREIGN KEY (model_id) REFERENCES Model(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_anomaly_loop_ts ON Anomaly(loop_id, timestamp);
