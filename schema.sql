-- SQL Schema for Traffic Audit Results
CREATE TABLE IF NOT EXISTS traffic_audits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    
    -- Geolocation
    my_lat REAL,
    my_lon REAL,
    dest_lat REAL,
    dest_lon REAL,
    
    -- Data Points
    google_rating REAL,                 -- The "Before" (Maps 1-10)
    sensor_congestion REAL,             -- Mean valid TomTom speed-based % (NULL if unavailable)
    start_sensor_congestion REAL,       -- Start point TomTom congestion %
    start_sensor_confidence REAL,       -- Start point TomTom confidence (0-1)
    end_sensor_congestion REAL,         -- End point TomTom congestion %
    end_sensor_confidence REAL,         -- End point TomTom confidence (0-1)
    start_camera_distance_miles REAL,   -- Distance to nearest start CCTV camera
    end_camera_distance_miles REAL,     -- Distance to nearest end CCTV camera
    is_holiday BOOLEAN,                 -- Flag for US public holidays
    camera_description TEXT,            -- LLM vision summary
    
    -- LLM Judge Results
    is_accurate BOOLEAN,
    corrected_rating REAL,              -- The "After" (Ground Truth 1-10)
    status TEXT,                        -- ACCURATE, GHOST_JAM, BLIND_SPOT, INSUFFICIENT_DATA
    reasoning TEXT
);

-- Index for Heatmap generation
CREATE INDEX IF NOT EXISTS idx_geolocation ON traffic_audits (my_lat, my_lon);
CREATE INDEX IF NOT EXISTS idx_timestamp ON traffic_audits (timestamp);

-- Camera refresh cadence & conditional polling diagnostics
CREATE TABLE IF NOT EXISTS camera_refresh_probes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    corridor_id TEXT,
    camera_name TEXT,
    image_url TEXT,
    video_url TEXT,
    observed_at TEXT,
    http_status INTEGER,
    not_modified BOOLEAN,
    etag TEXT,
    last_modified TEXT,
    frame_sha256 TEXT,
    byte_size INTEGER,
    changed BOOLEAN,
    fetch_ms REAL,
    hls_target_duration REAL,
    hls_segment_count INTEGER
);

CREATE INDEX IF NOT EXISTS idx_cam_probe_corridor_time
    ON camera_refresh_probes (corridor_id, observed_at);

-- Multi-source lag & CUSUM change-point observations
CREATE TABLE IF NOT EXISTS lag_observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    corridor_id TEXT,
    tick_index INTEGER,
    observed_at TEXT,
    event_time TEXT,
    source TEXT,
    available BOOLEAN,
    congestion_pct REAL,
    confidence REAL,
    cusum_score REAL,
    alert_state TEXT,
    fetch_ms REAL,
    detail TEXT
);

CREATE INDEX IF NOT EXISTS idx_lag_corridor_source_time
    ON lag_observations (corridor_id, source, tick_index);
