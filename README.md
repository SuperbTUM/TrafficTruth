# Traffic Truth: LLM Traffic Auditor

A diagnostic tool that validates Google Maps traffic predictions against real-world "Ground Truth" data sources (NYC 511 CCTV Camera Feeds and TomTom Road Sensors) using LLMs.

## 📐 Technical Design
![Traffic Truth Architecture](https://docs.google.com/drawings/d/1wPwX8Zc__B0KKDSFIHoTnQJH5ztQn3sA9G-Rb-tYd7k/export/png)

## 🎯 Goal
The goal of this project is to identify **"Ghost Jams"** (Google reports traffic where none exists) or **"Blind Spots"** (Google misses a crash or bottleneck) by cross-referencing independent data layers:
1. **Google Routes API**: Calibrated route-wide congestion rating (`1.0–10.0`), speed-interval severity (`NORMAL` / `SLOW` / `TRAFFIC_JAM`), and delay minutes.
2. **NYC 511 CCTV**: Visual verification via Vision LLM temporal analysis of sequential base64-encoded snapshots (within a 2-mile radius limit, with frozen-feed detection).
3. **TomTom Flow API**: Real-time road sensor speed reduction (`0–100%`) and confidence score at endpoints (plus midpoint flow sampling on segments > 0.5 miles).
4. **Backup ML Model**: Location-, time-, and holiday-aware fallback predictor trained strictly on verified high-confidence (`>= 0.5`) endpoint sensor readings.

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.9+
- API Keys for:
  - **Google Maps** (Routes API)
  - **TomTom** (Traffic Flow API)
  - **511NY** (CCTV Camera API)
  - **OpenAI / Anthropic / Gemini** (via LiteLLM, matching `models.py`)

### 2. Installation
```bash
pip install -r requirements.txt
```

### 3. Setup
Copy `.env.example` to `.env` (which is ignored by `.gitignore`) and populate your keys:
```bash
cp .env.example .env
```

### 4. Usage
Run the LLM Judge by providing a coordinate stream (JSON list of `[lat, lon]` pairs):

```bash
python llm_judge.py --coords "[[40.75, -73.98], [40.76, -73.99]]"
```

Benchmark multi-rate source lag, corridor cameras, and Google escalation:

```bash
python benchmark_lag.py --coords "[[40.75, -73.98], [40.76, -73.99]]" --camera-interval 5 --tomtom-interval 15 --google-interval 60 --duration 300 --phase-lock
```

Run unit tests:
```bash
python -m unittest discover -s tests -v
```

### 5. Project Structure
- `llm_judge.py`: Main orchestrator (parallel fetching, endpoint caching, midpoint sampling, LLM judge & DB logging).
- `benchmark_lag.py`: Multi-rate corridor lag benchmark CLI (decoupled camera/TomTom/adaptive-Google cadences, midpoint & multi-camera sampling, CUSUM tracking, SQLite WAL persistence).
- `stream_probes.py`: Publish-anchored conditional snapshot poller (`ETag`/`304`), rolling frame ring buffer, HLS `.m3u8` live-edge parser, and adaptive `CusumCongestionDetector`.
- `cv_decoder.py`: Built-in JPEG/PNG/BMP decoder (`cv2` → `Pillow` → Windows `GDI+`) and lighting-normalized `RollingTrafficCVScorer` (`EMPTY_CLEAR` vs. `FLOWING` vs. `STATIONARY_JAM`).
- `route_api.py`: Fetches calibrated Google Maps congestion reports and segment severity.
- `nyc_camera_image.py`: Cached 511NY CCTV discovery and base64 temporal burst Vision LLM analysis.
- `realtime_flow.py`: Real-time speed data and confidence from TomTom Flow.
- `ml_model.py`: Backup ML model trained strictly on verified high-confidence endpoint sensor data.
- `coords.py`: Shared `Coords` dataclass and `haversine_miles` helper.
- `models.py`: Central LLM model constants (`JUDGE_MODEL`, `JUDGE_FALLBACKS`, `VISION_MODEL`).
- `schema.sql`: Idempotent SQLite schema for storing audit results and per-endpoint sensor/camera metadata.

## ✨ Key Features
- **Calibrated Validation**: Aligns Google Maps speed-reduction ratings (`1.0–10.0`), TomTom flow (`0–100%`), and ML targets onto a consistent scale and distinguishes `ACCURATE`, `GHOST_JAM`, `BLIND_SPOT`, and `INSUFFICIENT_DATA`.
- **True Temporal Vision Burst**: Captures and base64-encodes sequential CCTV frames over 60 seconds and flags frozen/identical feeds.
- **Spatial & Confidence Guards**: Enforces a 2-mile 511NY camera distance cap, caches shared stream waypoints, checks route midpoints on segments > 0.5 miles, and avoids training ML on unverified or low-confidence fallback values.
- **Multi-Model Fallbacks**: Configured via `models.py` (`openai/gpt-5-mini` with `anthropic/claude-4-sonnet` and `gemini/gemini-flash-lite-latest` fallbacks; `openai/gpt-4o-mini` for vision).
