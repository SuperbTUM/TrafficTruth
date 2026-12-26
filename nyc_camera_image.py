import base64
import hashlib
import math
import os
import threading
import time
from typing import Optional

import litellm
import requests
from dotenv import load_dotenv
from coords import haversine_miles as haversine
from models import VISION_MODEL

load_dotenv()
API_KEY = os.getenv("NY511_API_KEY")

CAMERA_CACHE_TTL_SECONDS = 300.0
DEFAULT_MAX_CAMERA_DISTANCE_MILES = 2.0

_cache_lock = threading.Lock()
_camera_cache = {"timestamp": 0.0, "cameras": None}


def clear_camera_cache() -> None:
    """Clear the cached 511NY camera catalog."""
    with _cache_lock:
        _camera_cache["timestamp"] = 0.0
        _camera_cache["cameras"] = None


def _fetch_camera_catalog(
    api_key: str,
    timeout: float = 10.0,
    use_cache: bool = True,
    session=None,
) -> list:
    """Fetch and cache the 511NY camera list."""
    now = time.monotonic()
    if use_cache:
        with _cache_lock:
            cached = _camera_cache["cameras"]
            age = now - _camera_cache["timestamp"]
            if cached is not None and age < CAMERA_CACHE_TTL_SECONDS:
                return cached

    url = "https://511ny.org/api/getcameras"
    requester = session or requests
    response = requester.get(url, params={"key": api_key, "format": "json"}, timeout=timeout)
    response.raise_for_status()
    cameras = response.json()
    if not isinstance(cameras, list):
        raise ValueError("511NY camera API returned a non-list response.")

    if use_cache:
        with _cache_lock:
            _camera_cache["timestamp"] = time.monotonic()
            _camera_cache["cameras"] = cameras

    return cameras


def _iter_active_cameras(cameras: list):
    """Yield (cam_dict, lat, lon, image_url) for active 511NY cameras with valid coordinates/URLs."""
    for cam in cameras:
        if not isinstance(cam, dict):
            continue
        if cam.get("Disabled") or cam.get("Blocked"):
            continue
        image_url = cam.get("Url")
        if not isinstance(image_url, str) or not image_url.strip():
            continue
        try:
            cam_lat = float(cam["Latitude"])
            cam_lon = float(cam["Longitude"])
        except (KeyError, TypeError, ValueError):
            continue
        yield cam, cam_lat, cam_lon, image_url.strip()


def _format_camera_dict(cam: dict, cam_lat: float, cam_lon: float, image_url: str, distance_miles: float, **extra) -> dict:
    """Build normalized camera metadata dict."""
    result = {
        "image_url": image_url,
        "video_url": cam.get("VideoUrl"),
        "name": cam.get("Name") or "Unknown Camera",
        "roadway": cam.get("RoadwayName"),
        "direction": cam.get("DirectionOfTravel"),
        "latitude": cam_lat,
        "longitude": cam_lon,
        "distance_miles": round(distance_miles, 3),
    }
    result.update(extra)
    return result


def get_closest_camera(
    my_lat: float,
    my_lon: float,
    max_distance_miles: Optional[float] = DEFAULT_MAX_CAMERA_DISTANCE_MILES,
    timeout: float = 10.0,
    use_cache: bool = True,
    session=None,
) -> Optional[dict]:
    """Find the nearest active 511NY camera within max_distance_miles of the coordinates."""
    api_key = os.getenv("NY511_API_KEY") or API_KEY
    if not api_key:
        print("Error fetching camera list: NY511_API_KEY is not configured.")
        return None

    try:
        cameras = _fetch_camera_catalog(api_key, timeout=timeout, use_cache=use_cache, session=session)
        candidates = [
            (haversine(my_lat, my_lon, cam_lat, cam_lon), cam, cam_lat, cam_lon, image_url)
            for cam, cam_lat, cam_lon, image_url in _iter_active_cameras(cameras)
        ]

        if not candidates:
            print("No active 511NY cameras with valid coordinates/URLs found.")
            return None

        distance, closest, cam_lat, cam_lon, image_url = min(candidates, key=lambda item: item[0])
        cam_name = closest.get("Name") or "Unknown Camera"

        if max_distance_miles is not None and distance > max_distance_miles:
            print(
                f"Closest camera '{cam_name}' is {distance:.2f} miles away "
                f"(exceeds {max_distance_miles:.2f} mi limit); skipping visual check."
            )
            return None

        print(f"Closest Camera found: {cam_name} ({distance:.2f} miles away)")
        return _format_camera_dict(closest, cam_lat, cam_lon, image_url, distance)
    except Exception as e:
        print(f"Error fetching camera list: {e}")
        return None


def get_corridor_cameras(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    max_corridor_distance_miles: float = 0.5,
    max_cameras: int = 3,
    preferred_roadway: Optional[str] = None,
    timeout: float = 10.0,
    use_cache: bool = True,
    session=None,
) -> list:
    """
    Find up to max_cameras active 511NY cameras distributed along the corridor segment [start -> end].
    Covers start, mid-corridor, and end segments instead of monitoring only one endpoint.
    """
    api_key = os.getenv("NY511_API_KEY") or API_KEY
    if not api_key:
        print("Error fetching camera list: NY511_API_KEY is not configured.")
        return []

    try:
        cameras = _fetch_camera_catalog(api_key, timeout=timeout, use_cache=use_cache, session=session)
    except Exception as e:
        print(f"Error fetching camera list: {e}")
        return []

    mid_lat_rad = math.radians((start_lat + end_lat) / 2.0)
    miles_per_deg_lat = math.radians(1.0) * 3958.8
    miles_per_deg_lon = miles_per_deg_lat * math.cos(mid_lat_rad)
    ab_lat = (end_lat - start_lat) * miles_per_deg_lat
    ab_lon = (end_lon - start_lon) * miles_per_deg_lon
    len_sq = ab_lat * ab_lat + ab_lon * ab_lon

    matched = []
    roadway_query = preferred_roadway.strip().lower() if isinstance(preferred_roadway, str) else None

    for cam, cam_lat, cam_lon, image_url in _iter_active_cameras(cameras):
        if len_sq <= 1e-12:
            t = 0.0
            proj_lat, proj_lon = start_lat, start_lon
        else:
            ac_lat = (cam_lat - start_lat) * miles_per_deg_lat
            ac_lon = (cam_lon - start_lon) * miles_per_deg_lon
            t = max(0.0, min(1.0, (ac_lat * ab_lat + ac_lon * ab_lon) / len_sq))
            proj_lat = start_lat + t * (end_lat - start_lat)
            proj_lon = start_lon + t * (end_lon - start_lon)

        offset_miles = haversine(cam_lat, cam_lon, proj_lat, proj_lon)
        if offset_miles > max_corridor_distance_miles:
            continue

        roadway_str = str(cam.get("RoadwayName") or "").lower()
        roadway_rank = 0 if (roadway_query and roadway_query in roadway_str) else 1
        matched.append((roadway_rank, offset_miles, t, cam, cam_lat, cam_lon, image_url))

    if not matched:
        return []

    # Distribute selections across progress_fraction buckets [0..1] for start/mid/end coverage.
    selected = []
    used_urls = set()
    if max_cameras <= 1:
        best = min(matched, key=lambda item: (item[0], item[1]))
        selected.append(best)
    else:
        for bucket_idx in range(max_cameras):
            lo = bucket_idx / max_cameras
            hi = (bucket_idx + 1) / max_cameras
            in_bucket = [
                m for m in matched
                if m[6] not in used_urls and (lo <= m[2] <= hi if bucket_idx == max_cameras - 1 else lo <= m[2] < hi)
            ]
            if in_bucket:
                best = min(in_bucket, key=lambda item: (item[0], item[1]))
                selected.append(best)
                used_urls.add(best[6])

        if len(selected) < max_cameras:
            remaining = sorted(
                (m for m in matched if m[6] not in used_urls),
                key=lambda item: (item[0], item[1]),
            )
            for m in remaining[: max_cameras - len(selected)]:
                selected.append(m)
                used_urls.add(m[6])

    selected.sort(key=lambda item: item[2])
    return [
        _format_camera_dict(
            cam,
            cam_lat,
            cam_lon,
            image_url,
            offset_miles,
            progress_fraction=round(t, 3),
        )
        for _, offset_miles, t, cam, cam_lat, cam_lon, image_url in selected
    ]


def _fetch_image_data_uri(image_url: str, timeout: float = 10.0, session=None) -> tuple:
    """Download a snapshot from image_url at capture time and return (data_uri, sha256_hex)."""
    separator = "&" if "?" in image_url else "?"
    timestamped_url = f"{image_url}{separator}t={time.time()}"

    requester = session or requests
    response = requester.get(timestamped_url, timeout=timeout)
    response.raise_for_status()

    if not response.content:
        raise ValueError("Empty image response from camera URL.")

    content_type = response.headers.get("Content-Type", "image/jpeg").split(";")[0].strip().lower()
    if not content_type.startswith("image/"):
        raise ValueError(f"Expected image Content-Type, got {content_type!r}.")

    digest = hashlib.sha256(response.content).hexdigest()
    b64_payload = base64.b64encode(response.content).decode("ascii")
    return f"data:{content_type};base64,{b64_payload}", digest


def analyze_camera_truth(
    camera_data: Optional[dict],
    frames: int = 3,
    interval: float = 30.0,
    timeout: float = 15.0,
    session=None,
) -> dict:
    """
    Capture sequential snapshots over time, base64-encode each captured frame at capture time,
    and run Vision LLM temporal analysis to distinguish signal lights from traffic jams.
    """
    if not camera_data or not isinstance(camera_data, dict):
        return {
            "ok": False,
            "description": "No nearby camera data available.",
            "frames_captured": 0,
            "unique_frames": 0,
            "is_frozen_feed": False,
        }

    image_url = camera_data.get("image_url")
    if not isinstance(image_url, str) or not image_url.strip():
        return {
            "ok": False,
            "description": "Camera missing valid snapshot URL.",
            "frames_captured": 0,
            "unique_frames": 0,
            "is_frozen_feed": False,
        }

    if frames < 1:
        raise ValueError("frames must be >= 1")

    video_url = camera_data.get("video_url")
    if video_url:
        print(f"Video Stream available at: {video_url}")

    total_window = max(0, interval * (frames - 1))
    print(f"Capturing {frames} frames over {total_window:.0f}s to account for signal cycles...")

    captured_uris = []
    digests = []
    for i in range(frames):
        try:
            data_uri, digest = _fetch_image_data_uri(image_url.strip(), timeout=timeout, session=session)
            captured_uris.append(data_uri)
            digests.append(digest)
        except Exception as e:
            print(f"Frame {i + 1}/{frames} capture error: {e}")

        if i < frames - 1 and interval > 0:
            time.sleep(interval)

    if not captured_uris:
        return {
            "ok": False,
            "description": "Failed to fetch any camera snapshots.",
            "frames_captured": 0,
            "unique_frames": 0,
            "is_frozen_feed": False,
        }

    unique_frames = len(set(digests))
    is_frozen_feed = len(digests) > 1 and unique_frames == 1

    frozen_note = (
        "\n            WARNING: All captured frames were byte-identical, indicating a frozen or slow-refreshing "
        "camera feed. State low temporal confidence if vehicles look static."
        if is_frozen_feed
        else ""
    )

    prompt_text = f"""Analyze these {len(captured_uris)} sequential images captured ~{interval:.0f}s apart.
            Your goal is to distinguish between a RED LIGHT and a TRAFFIC JAM in the TRAVEL LANES.

            DIRECTIONS:
            1. IDENTIFY THE CYCLE: If vehicles are stationary in early frames but clear or shift significantly in later frames, it was a SIGNAL LIGHT (Status: CLEAR/FLOWING).
            2. LOOK FOR PLATOONS: If the exact same vehicles remain in the exact same spot across distinct frames, it is likely a TRAFFIC JAM (Status: JAMMED).
            3. IGNORE PARKED CARS: Vehicles at the curb edge that never move are parked; ignore them.
            4. CROSS-TRAFFIC CUE: Moving perpendicular cross-street traffic suggests the main road had a red light.{frozen_note}

            Provide a one-sentence summary in the format: 'View shows [counts] in travel lanes, flow is [Status] (Logic: [Signal vs Jam reasoning]).'"""

    message_content = [{"type": "text", "text": prompt_text}]
    for uri in captured_uris:
        message_content.append({"type": "image_url", "image_url": {"url": uri}})

    try:
        response = litellm.completion(
            model=VISION_MODEL,
            messages=[{"role": "user", "content": message_content}],
            timeout=timeout,
        )
        content = response.choices[0].message.content
        if not content or not isinstance(content, str):
            raise ValueError("Empty response from Vision LLM.")
        return {
            "ok": True,
            "description": content.strip(),
            "frames_captured": len(captured_uris),
            "unique_frames": unique_frames,
            "is_frozen_feed": is_frozen_feed,
        }
    except Exception as e:
        print(f"Vision LLM Error: {e}")
        return {
            "ok": False,
            "description": "Error analyzing visual traffic data.",
            "frames_captured": len(captured_uris),
            "unique_frames": unique_frames,
            "is_frozen_feed": is_frozen_feed,
        }


def get_visual_truth(
    camera_data: Optional[dict],
    frames: int = 3,
    interval: float = 30.0,
    timeout: float = 15.0,
) -> Optional[str]:
    """Convenience wrapper returning the visual summary text or None on failure."""
    result = analyze_camera_truth(camera_data, frames=frames, interval=interval, timeout=timeout)
    return result["description"] if result["ok"] else None


if __name__ == "__main__":
    camera_info = get_closest_camera(40.75, -73.98)
    if camera_info:
        description = get_visual_truth(camera_info)
        if description:
            print(f"\n[Vision Result]: {description}")
        else:
            print("\n[Vision Result]: Camera analysis unavailable.")
