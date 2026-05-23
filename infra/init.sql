-- Enable foreign key support in SQLite
PRAGMA foreign_keys = ON;

-- TODO add created dates etc

-- 1. Контур Table
CREATE TABLE IF NOT EXISTS "Loop" (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ui_name TEXT NOT NULL,
    source_uri TEXT,
    alert_uri TEXT,
    is_hidden INTEGER DEFAULT 0, -- 0 for false, 1 for true
    current_model_id INTEGER,
    FOREIGN KEY (current_model_id) REFERENCES Model(id) ON DELETE SET NULL
);

-- 2. Model Table
CREATE TABLE IF NOT EXISTS Model (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ui_name TEXT NOT NULL,
    loop_id INTEGER,
    hyperparams TEXT, -- Stored as a JSON string
    blob_model_pkl BLOB,
    FOREIGN KEY (loop_id) REFERENCES "Loop"(id) ON DELETE CASCADE
);

-- 3. Sensor Table
CREATE TABLE IF NOT EXISTS Sensor (
    id_str TEXT NOT NULL,
    ui_name TEXT NOT NULL,
    loop_id INTEGER,
    PRIMARY KEY (id_str, loop_id),
    FOREIGN KEY (loop_id) REFERENCES "Loop"(id) ON DELETE CASCADE
);

-- 4. Anomaly Table
CREATE TABLE IF NOT EXISTS Anomaly (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER,
    sensor_id TEXT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    kind_str TEXT,
    FOREIGN KEY (model_id) REFERENCES Model(id) ON DELETE CASCADE,
    FOREIGN KEY (sensor_id) REFERENCES Sensor(id_str) ON DELETE CASCADE
);