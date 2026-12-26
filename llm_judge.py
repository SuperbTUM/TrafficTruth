import argparse
import concurrent.futures
from dataclasses import dataclass
from datetime import datetime
import json
import os
import re
import sqlite3
from typing import Dict, Optional, Tuple

# Third-party imports
from dotenv import load_dotenv
import holidays
from litellm import completion

# Local module imports
from coords import Coords, haversine_miles
from ml_model import backup_predictor
from models import JUDGE_FALLBACKS, JUDGE_MODEL
from nyc_camera_image import analyze_camera_truth, get_closest_camera
from realtime_flow import get_realtime_congestion
from route_api import get_congestion_report

# Load .env without overwriting or injecting None values into os.environ
load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "traffic_truth.db")
DEFAULT_SCHEMA_PATH = os.path.join(BASE_DIR, "schema.sql")

VALID_STATUSES = {"ACCURATE", "GHOST_JAM", "BLIND_SPOT", "INSUFFICIENT_DATA"}
MIDPOINT_SENSOR_MIN_MILES = 0.5


@dataclass
class GroundTruth:
    """Container for ground truth data from visual, sensor, and backup ML sources."""

    camera_desc: str
    camera_available: bool
    camera_distance_miles: Optional[float]
    camera_is_frozen: bool
    sensor_val: Optional[float]
    sensor_confidence: float
    sensor_available: bool
    ml_backup_val: float
    is_holiday: bool


def get_traffic_rubric(rating: float) -> str:
    """Convert a 1-10 rating into a semantic description for the LLM."""
    if rating <= 2.0:
        return f"{rating}/10 (Clear: Free-flow speeds, minimal or no delays)"
    if rating <= 4.5:
        return f"{rating}/10 (Moderate: Noticeable slowing, moving steadily)"
    if rating <= 7.0:
        return f"{rating}/10 (Heavy: Stop-and-go, significant delays)"
    return f"{rating}/10 (Standstill: Bumper-to-bumper, extreme delays)"


def _format_point_gt(gt: GroundTruth) -> str:
    """Format point-level camera, sensor, and ML data transparently for the judge prompt."""
    if gt.camera_available:
        dist_note = (
            f"{gt.camera_distance_miles:.2f} mi from point"
            if gt.camera_distance_miles is not None
            else "distance unknown"
        )
        frozen_note = " [WARNING: Camera frames were identical/frozen]" if gt.camera_is_frozen else ""
        cam_line = f'Available ({dist_note}){frozen_note}: "{gt.camera_desc}"'
    else:
        cam_line = f'Unavailable ({gt.camera_desc})'

    if gt.sensor_available and gt.sensor_val is not None:
        sensor_line = f"{gt.sensor_val}% Congestion (Confidence: {int(gt.sensor_confidence * 100)}%)"
    else:
        sensor_line = "Unavailable (TomTom sensor failed or returned no road flow data)"

    return (
        f"- Camera: {cam_line}\n"
        f"    - Sensor: {sensor_line}\n"
        f"    - Backup ML Prediction: {gt.ml_backup_val:.1f}% Congestion (Location/Time/Holiday-aware)"
    )


def parse_judge_response(raw_text: str) -> Optional[dict]:
    """Parse and validate JSON returned by the LLM Judge, stripping markdown fences if present."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None

    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    parsed = None
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start_idx = cleaned.find("{")
        end_idx = cleaned.rfind("}")
        if start_idx != -1 and end_idx > start_idx:
            try:
                parsed = json.loads(cleaned[start_idx : end_idx + 1])
            except json.JSONDecodeError:
                return None

    if not isinstance(parsed, dict):
        return None

    raw_status = str(parsed.get("status", "")).strip().upper()
    if raw_status not in VALID_STATUSES:
        return None

    raw_accurate = parsed.get("is_accurate")
    if raw_status == "INSUFFICIENT_DATA":
        is_accurate = None if raw_accurate is None else bool(raw_accurate)
    elif isinstance(raw_accurate, bool):
        is_accurate = raw_accurate
    else:
        is_accurate = raw_status == "ACCURATE"

    raw_rating = parsed.get("corrected_rating")
    corrected_rating = None
    if isinstance(raw_rating, (int, float)) and not isinstance(raw_rating, bool):
        corrected_rating = round(max(1.0, min(10.0, float(raw_rating))), 1)
    elif raw_status != "INSUFFICIENT_DATA":
        return None

    reasoning = parsed.get("reasoning")
    reasoning_str = str(reasoning).strip() if reasoning is not None else ""

    return {
        "is_accurate": is_accurate,
        "corrected_rating": corrected_rating,
        "status": raw_status,
        "reasoning": reasoning_str,
    }


def _stream_judge_completion(prompt: str, timeout: float = 30.0) -> str:
    """Invoke LiteLLM streaming completion with response_format fallback support."""
    kwargs = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "fallbacks": JUDGE_FALLBACKS,
        "stream": True,
        "timeout": timeout,
    }
    try:
        response = completion(**kwargs, response_format={"type": "json_object"})
    except Exception:
        response = completion(**kwargs)

    full_response = ""
    print("\n[Judge Reasoning]: ", end="", flush=True)
    for chunk in response:
        choices = getattr(chunk, "choices", None)
        if not choices:
            continue
        delta = getattr(choices[0], "delta", None)
        content = getattr(delta, "content", None) if delta is not None else None
        if content:
            print(content, end="", flush=True)
            full_response += content
    print()
    return full_response


def evaluate_traffic_truth(
    google_report: dict,
    start_gt: GroundTruth,
    end_gt: GroundTruth,
    segment_miles: float = 0.0,
    midpoint_flow: Optional[dict] = None,
    timeout: float = 30.0,
) -> Optional[dict]:
    """Evaluate Google Maps predictions against real-world ground truth and parse JSON output."""
    google_rating = google_report["congestion_rating"]
    google_semantic = get_traffic_rubric(google_rating)
    worst_segment = google_report.get("worst_segment_status", "NORMAL")
    delay_minutes = google_report.get("delay_minutes", 0.0)
    raw_summary = google_report.get("raw_data_summary", "")

    holiday_note = (
        " (Note: TODAY IS A US HOLIDAY - Traffic patterns may be unusual)"
        if start_gt.is_holiday
        else ""
    )

    if midpoint_flow is not None:
        midpoint_block = (
            f"\n    MIDPOINT SENSOR CHECK (Route is {segment_miles:.2f} miles):\n"
            f"    - Midpoint Sensor: {midpoint_flow['congestion_percentage']}% Congestion "
            f"(Confidence: {int(midpoint_flow['confidence'] * 100)}%)\n"
        )
    elif segment_miles > MIDPOINT_SENSOR_MIN_MILES:
        midpoint_block = (
            f"\n    MIDPOINT COVERAGE NOTE:\n"
            f"    - Route spans {segment_miles:.2f} miles; midpoint sensor data was unavailable.\n"
        )
    else:
        midpoint_block = ""

    prompt = f"""
    You are a Traffic Auditor. Compare the Google Maps route prediction against real-world ground truth.{holiday_note}

    PREDICTION (ROUTE-WIDE, {segment_miles:.2f} miles):
    - Google Maps Rating: {google_semantic}
    - Worst Segment Status: {worst_segment}
    - Delay vs. Ideal: {delay_minutes} min
    - Summary: {raw_summary}

    GROUND TRUTH (START POINT):
    {_format_point_gt(start_gt)}

    GROUND TRUTH (END POINT):
    {_format_point_gt(end_gt)}
    {midpoint_block}
    JUDGING RULES:
    1. DO NOT FABRICATE VERDICTS WITHOUT EVIDENCE: If BOTH cameras are unavailable AND all sensors are unavailable or low confidence (<50%), return status "INSUFFICIENT_DATA" with is_accurate=null and corrected_rating=null.
    2. FACTOR IN CONFIDENCE & FROZEN CAMERAS: If sensor confidence is <50% or unavailable, prioritize non-frozen Camera analysis and Backup ML. Ignore camera frames flagged as identical/frozen when judging jams.
    3. SPATIAL COVERAGE CHECK: Cameras and sensors only inspect sampled points (not the entire route). On routes > 0.5 miles, if Google shows delays or worst_segment=TRAFFIC_JAM while endpoints look clear, consider whether congestion lies between endpoints before declaring GHOST_JAM.
    4. HOLIDAY AWARENESS: Holidays usually mean lighter urban traffic unless major hubs are backed up.
    5. GHOST_JAM: Google reports significant congestion/jam, while available high-confidence sensors (including midpoint if present) and nearby live cameras show clear roads.
    6. BLIND_SPOT: Nearby cameras or high-confidence sensors show heavy congestion/jam that is missing from Google's rating/worst segment.

    Respond ONLY with a valid JSON object matching:
    {{
        "is_accurate": boolean or null,
        "corrected_rating": number (1-10) or null,
        "status": "ACCURATE" | "GHOST_JAM" | "BLIND_SPOT" | "INSUFFICIENT_DATA",
        "reasoning": "short explanation considering cameras, sensors, spatial coverage, holiday status, and backup ML"
    }}
    """

    try:
        full_response = _stream_judge_completion(prompt, timeout=timeout)
    except Exception as e:
        print(f"❌ Judge LLM Error: {e}")
        return None

    parsed = parse_judge_response(full_response)
    if parsed is None:
        print("❌ Judge LLM returned invalid or unparseable JSON.")
    return parsed


def init_db(db_path: str = DEFAULT_DB_PATH, schema_path: str = DEFAULT_SCHEMA_PATH) -> None:
    """Initialize the SQLite database schema idempotently (WAL mode) and migrate missing columns."""
    conn = None
    try:
        conn = sqlite3.connect(db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        cursor = conn.cursor()
        if os.path.exists(schema_path):
            with open(schema_path, "r", encoding="utf-8") as f:
                cursor.executescript(f.read())

        existing_cols = {
            row[1] for row in cursor.execute("PRAGMA table_info(traffic_audits)").fetchall()
        }
        migrations = {
            "start_sensor_congestion": "REAL",
            "start_sensor_confidence": "REAL",
            "end_sensor_congestion": "REAL",
            "end_sensor_confidence": "REAL",
            "start_camera_distance_miles": "REAL",
            "end_camera_distance_miles": "REAL",
        }
        for col_name, col_type in migrations.items():
            if col_name not in existing_cols:
                cursor.execute(f"ALTER TABLE traffic_audits ADD COLUMN {col_name} {col_type}")

        conn.commit()
    except Exception as e:
        print(f"⚠️ Database Initialization Warning: {e}")
    finally:
        if conn is not None:
            conn.close()


def save_to_db(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    google_val: float,
    start_gt: GroundTruth,
    end_gt: GroundTruth,
    judge_data: dict,
    fetch_time: str,
    db_path: str = DEFAULT_DB_PATH,
    predictor=backup_predictor,
) -> bool:
    """Save a validated audit result to SQLite and trigger ML retraining when appropriate."""
    conn = None
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        combined_cam = f"START: {start_gt.camera_desc} | END: {end_gt.camera_desc}"
        valid_sensors = [
            gt.sensor_val
            for gt in (start_gt, end_gt)
            if gt.sensor_available and gt.sensor_val is not None
        ]
        avg_sensor = round(sum(valid_sensors) / len(valid_sensors), 1) if valid_sensors else None

        cursor.execute(
            """
            INSERT INTO traffic_audits (
                timestamp, my_lat, my_lon, dest_lat, dest_lon,
                google_rating, sensor_congestion,
                start_sensor_congestion, start_sensor_confidence,
                end_sensor_congestion, end_sensor_confidence,
                start_camera_distance_miles, end_camera_distance_miles,
                is_holiday, camera_description,
                is_accurate, corrected_rating, status, reasoning
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fetch_time,
                start_lat,
                start_lon,
                end_lat,
                end_lon,
                google_val,
                avg_sensor,
                start_gt.sensor_val if start_gt.sensor_available else None,
                start_gt.sensor_confidence if start_gt.sensor_available else None,
                end_gt.sensor_val if end_gt.sensor_available else None,
                end_gt.sensor_confidence if end_gt.sensor_available else None,
                start_gt.camera_distance_miles,
                end_gt.camera_distance_miles,
                int(start_gt.is_holiday),
                combined_cam,
                judge_data.get("is_accurate"),
                judge_data.get("corrected_rating"),
                judge_data.get("status"),
                judge_data.get("reasoning"),
            ),
        )
        conn.commit()
        print(f"✅ Result saved to database (Status: {judge_data.get('status')}, Holiday: {start_gt.is_holiday})")
    except Exception as e:
        print(f"❌ Database Error: {e}")
        return False
    finally:
        if conn is not None:
            conn.close()

    if predictor is not None and any(
        gt.sensor_available and gt.sensor_confidence >= 0.5 for gt in (start_gt, end_gt)
    ):
        predictor.retrain()
    return True


def fetch_google_maps(my_lat: float, my_lon: float, dest_lat: float, dest_lon: float) -> Optional[dict]:
    print("Fetching Google Maps Congestion Report...")
    try:
        route_report = get_congestion_report(
            Coords(latitude=my_lat, longitude=my_lon),
            Coords(latitude=dest_lat, longitude=dest_lon),
        )
        return route_report["google_maps_report"]
    except Exception as e:
        print(f"Error fetching route report: {e}")
        return None


def fetch_camera_data(lat: float, lon: float, label: str = "") -> dict:
    print(f"Fetching Camera Description for {label}...")
    try:
        cam_info = get_closest_camera(lat, lon)
        if not cam_info:
            return {
                "available": False,
                "desc": "No nearby 511NY camera within range.",
                "distance_miles": None,
                "is_frozen": False,
            }
        vision = analyze_camera_truth(cam_info)
        if not vision["ok"]:
            return {
                "available": False,
                "desc": f"[{cam_info['name']}] {vision['description']}",
                "distance_miles": cam_info.get("distance_miles"),
                "is_frozen": vision.get("is_frozen_feed", False),
            }
        return {
            "available": True,
            "desc": f"[{cam_info['name']}] {vision['description']}",
            "distance_miles": cam_info.get("distance_miles"),
            "is_frozen": vision.get("is_frozen_feed", False),
        }
    except Exception as e:
        print(f"Error fetching camera data for {label}: {e}")
        return {
            "available": False,
            "desc": "No visual data available.",
            "distance_miles": None,
            "is_frozen": False,
        }


def fetch_flow_data(lat: float, lon: float, label: str = "") -> Optional[dict]:
    print(f"Fetching Real-time Road Congestion for {label}...")
    try:
        return get_realtime_congestion(lat, lon)
    except Exception as e:
        print(f"Error fetching flow data for {label}: {e}")
        return None


def _build_ground_truth(cam_result: dict, flow_result: Optional[dict], ml_val: float, is_holiday: bool) -> GroundTruth:
    """Assemble GroundTruth cleanly without inventing fake sensor percentages."""
    sensor_available = (
        isinstance(flow_result, dict)
        and flow_result.get("congestion_percentage") is not None
    )
    return GroundTruth(
        camera_desc=cam_result["desc"],
        camera_available=bool(cam_result["available"]),
        camera_distance_miles=cam_result.get("distance_miles"),
        camera_is_frozen=bool(cam_result.get("is_frozen", False)),
        sensor_val=flow_result["congestion_percentage"] if sensor_available else None,
        sensor_confidence=float(flow_result.get("confidence", 0.0)) if sensor_available else 0.0,
        sensor_available=sensor_available,
        ml_backup_val=ml_val,
        is_holiday=is_holiday,
    )


def run_audit_segment(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    fetch_time: Optional[str] = None,
    db_path: str = DEFAULT_DB_PATH,
    point_cache: Optional[Dict[Tuple[float, float], GroundTruth]] = None,
) -> Optional[dict]:
    """Execute a single audit segment from start to end coordinates."""
    print(f"\n--- AUDITING SEGMENT: ({start_lat}, {start_lon}) -> ({end_lat}, {end_lon}) ---")

    segment_time = fetch_time or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    us_holidays = holidays.US()
    is_holiday = datetime.now() in us_holidays
    segment_miles = haversine_miles(start_lat, start_lon, end_lat, end_lon)

    start_key = (round(start_lat, 6), round(start_lon, 6))
    end_key = (round(end_lat, 6), round(end_lon, 6))
    cached_start = point_cache.get(start_key) if point_cache is not None else None
    cached_end = point_cache.get(end_key) if point_cache is not None else None

    with concurrent.futures.ThreadPoolExecutor() as executor:
        f_google = executor.submit(fetch_google_maps, start_lat, start_lon, end_lat, end_lon)
        f_start_cam = None if cached_start else executor.submit(fetch_camera_data, start_lat, start_lon, "START")
        f_start_flow = None if cached_start else executor.submit(fetch_flow_data, start_lat, start_lon, "START")
        f_end_cam = None if cached_end else executor.submit(fetch_camera_data, end_lat, end_lon, "END")
        f_end_flow = None if cached_end else executor.submit(fetch_flow_data, end_lat, end_lon, "END")

        f_mid_flow = None
        if segment_miles > MIDPOINT_SENSOR_MIN_MILES:
            mid_lat = (start_lat + end_lat) / 2.0
            mid_lon = (start_lon + end_lon) / 2.0
            f_mid_flow = executor.submit(fetch_flow_data, mid_lat, mid_lon, "MIDPOINT")

        google_report = f_google.result()

        if cached_start is not None:
            start_gt = cached_start
        else:
            start_gt = _build_ground_truth(
                cam_result=f_start_cam.result(),
                flow_result=f_start_flow.result(),
                ml_val=backup_predictor.predict(start_lat, start_lon),
                is_holiday=is_holiday,
            )
            if point_cache is not None:
                point_cache[start_key] = start_gt

        if cached_end is not None:
            end_gt = cached_end
        else:
            end_gt = _build_ground_truth(
                cam_result=f_end_cam.result(),
                flow_result=f_end_flow.result(),
                ml_val=backup_predictor.predict(end_lat, end_lon),
                is_holiday=is_holiday,
            )
            if point_cache is not None:
                point_cache[end_key] = end_gt

        midpoint_flow = f_mid_flow.result() if f_mid_flow is not None else None

    if google_report is None:
        print("❌ Google Maps route lookup failed; skipping audit for this segment.")
        return None

    google_val = google_report["congestion_rating"]
    print("\nData Collected:")
    print(f" - Google Maps: {google_val}/10 ({google_report.get('worst_segment_status', 'NORMAL')})")
    print(f" - START GT: {start_gt.sensor_val if start_gt.sensor_available else 'N/A'}% | ML: {start_gt.ml_backup_val:.1f}% | Camera: {start_gt.camera_desc}")
    print(f" - END GT: {end_gt.sensor_val if end_gt.sensor_available else 'N/A'}% | ML: {end_gt.ml_backup_val:.1f}% | Camera: {end_gt.camera_desc}")
    if midpoint_flow is not None:
        print(f" - MIDPOINT Sensor: {midpoint_flow['congestion_percentage']}% (Conf: {int(midpoint_flow['confidence'] * 100)}%)")

    judge_data = evaluate_traffic_truth(
        google_report=google_report,
        start_gt=start_gt,
        end_gt=end_gt,
        segment_miles=segment_miles,
        midpoint_flow=midpoint_flow,
    )
    if judge_data is None:
        print("❌ Skipping database save because Judge LLM did not return valid JSON.")
        return None

    save_to_db(
        start_lat,
        start_lon,
        end_lat,
        end_lon,
        google_val,
        start_gt,
        end_gt,
        judge_data,
        segment_time,
        db_path=db_path,
    )
    return judge_data


def _validate_points(points) -> list:
    """Validate --coords JSON is a list of >= 2 valid [lat, lon] numeric pairs."""
    if not isinstance(points, list) or len(points) < 2:
        raise ValueError("--coords must be a JSON list with at least two [lat, lon] pairs.")

    validated = []
    for idx, pt in enumerate(points):
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValueError(f"Point at index {idx} must be a [lat, lon] pair.")
        lat, lon = pt
        if isinstance(lat, bool) or isinstance(lon, bool) or not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
            raise ValueError(f"Point at index {idx} has non-numeric coordinates.")
        if not (-90.0 <= float(lat) <= 90.0) or not (-180.0 <= float(lon) <= 180.0):
            raise ValueError(f"Point at index {idx} has out-of-range latitude/longitude.")
        validated.append((float(lat), float(lon)))
    return validated


def run_coordinate_stream(points, db_path: str = DEFAULT_DB_PATH) -> list:
    """Audit each consecutive segment in a validated coordinate stream, caching shared points."""
    validated = _validate_points(points)
    point_cache: Dict[Tuple[float, float], GroundTruth] = {}
    results = []
    for i in range(len(validated) - 1):
        res = run_audit_segment(
            validated[i][0],
            validated[i][1],
            validated[i + 1][0],
            validated[i + 1][1],
            db_path=db_path,
            point_cache=point_cache,
        )
        results.append(res)
    return results


if __name__ == "__main__":
    init_db()
    parser = argparse.ArgumentParser(
        description="Evaluate traffic truth using Google Maps, CCTV, and Sensors for a coordinate stream."
    )
    parser.add_argument(
        "--coords",
        type=str,
        required=True,
        help="Stream of coordinates as JSON list of pairs: '[[lat1,lon1],[lat2,lon2],...]'",
    )

    args = parser.parse_args()
    try:
        raw_points = json.loads(args.coords)
        run_coordinate_stream(raw_points)
    except Exception as e:
        print(f"Error parsing or running coordinate stream: {e}")
