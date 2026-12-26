import os
import requests
from dotenv import load_dotenv
from coords import Coords

# Load environment variables from .env file
load_dotenv()

API_KEY = os.getenv("GOOGLE_MAPS_API_KEY")


def _parse_duration_seconds(duration_str: str) -> float:
    """Parse a Google Routes protobuf duration string (e.g. '123s' or '123.4s') into seconds."""
    if not isinstance(duration_str, str) or not duration_str.endswith("s"):
        raise ValueError(f"Invalid duration format from Google Routes API: {duration_str!r}")
    return float(duration_str[:-1])


def _summarize_speed_intervals(intervals) -> dict:
    """Summarize speedReadingIntervals into severity counts and worst segment status."""
    if not isinstance(intervals, list):
        intervals = []

    jam_count = 0
    slow_count = 0
    normal_count = 0

    for item in intervals:
        if not isinstance(item, dict):
            continue
        speed = item.get("speed")
        if speed == "TRAFFIC_JAM":
            jam_count += 1
        elif speed == "SLOW":
            slow_count += 1
        elif speed == "NORMAL":
            normal_count += 1

    if jam_count > 0:
        worst_segment = "TRAFFIC_JAM"
    elif slow_count > 0:
        worst_segment = "SLOW"
    else:
        worst_segment = "NORMAL"

    return {
        "worst_segment_status": worst_segment,
        "jam_count": jam_count,
        "slow_count": slow_count,
        "normal_count": normal_count,
        "total_count": jam_count + slow_count + normal_count,
    }


def get_congestion_report(origin: Coords, dest: Coords, timeout: float = 10.0, session=None) -> dict:
    """Fetch route congestion metrics from Google Routes API on a calibrated 1-10 scale."""
    api_key = os.getenv("GOOGLE_MAPS_API_KEY") or API_KEY
    if not api_key:
        raise ValueError("GOOGLE_MAPS_API_KEY is not configured.")

    url = "https://routes.googleapis.com/directions/v2:computeRoutes"
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": api_key,
        "X-Goog-FieldMask": "routes.duration,routes.staticDuration,routes.legs.travelAdvisory.speedReadingIntervals",
    }
    payload = {
        "origin": {"location": {"latLng": {"latitude": origin.latitude, "longitude": origin.longitude}}},
        "destination": {"location": {"latLng": {"latitude": dest.latitude, "longitude": dest.longitude}}},
        "travelMode": "DRIVE",
        "routingPreference": "TRAFFIC_AWARE_OPTIMAL",
        "extraComputations": ["TRAFFIC_ON_POLYLINE"],
    }

    requester = session or requests
    response = requester.post(url, json=payload, headers=headers, timeout=timeout)
    response.raise_for_status()
    data = response.json()

    routes = data.get("routes")
    if not isinstance(routes, list) or not routes:
        error_detail = data.get("error", "No routes returned")
        raise ValueError(f"Google Routes API returned no routes: {error_detail}")

    route = routes[0]
    actual_sec = _parse_duration_seconds(route.get("duration"))
    static_sec = _parse_duration_seconds(route.get("staticDuration"))
    if static_sec <= 0:
        raise ValueError(f"Invalid non-positive staticDuration: {static_sec}")

    # Speed-reduction congestion index aligns with TomTom (1 - v/v0) and ML (rating - 1) / 9 * 100.
    congestion_index = max(0.0, min(1.0, 1.0 - (static_sec / actual_sec))) if actual_sec > 0 else 0.0
    implied_congestion_pct = round(congestion_index * 100.0, 1)
    rating = round(1.0 + 9.0 * congestion_index, 1)

    legs = route.get("legs") or []
    intervals = []
    if isinstance(legs, list) and legs and isinstance(legs[0], dict):
        advisory = legs[0].get("travelAdvisory") or {}
        if isinstance(advisory, dict):
            intervals = advisory.get("speedReadingIntervals") or []

    summary = _summarize_speed_intervals(intervals)

    return {
        "google_maps_report": {
            "congestion_rating": rating,
            "implied_congestion_pct": implied_congestion_pct,
            "worst_segment_status": summary["worst_segment_status"],
            "jam_interval_count": summary["jam_count"],
            "slow_interval_count": summary["slow_count"],
            "total_interval_count": summary["total_count"],
            "delay_minutes": round((actual_sec - static_sec) / 60.0, 1),
            "actual_seconds": round(actual_sec, 1),
            "static_seconds": round(static_sec, 1),
            "raw_data_summary": (
                f"Trip takes {round(actual_sec)}s vs ideal {round(static_sec)}s "
                f"({implied_congestion_pct}% speed reduction; worst segment: {summary['worst_segment_status']})"
            ),
        }
    }


# Example usage:
# report = get_congestion_report(Coords(40.75, -73.98), Coords(40.76, -73.99))
