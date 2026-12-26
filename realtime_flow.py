import os
import requests
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("TOMTOM_API_KEY")


def get_realtime_congestion(lat: float, lon: float, timeout: float = 10.0, session=None):
    """
    Fetches real-time traffic flow for a specific coordinate from TomTom.
    Returns a dict with congestion_percentage (0% = Free Flow, 100% = Standstill),
    or None if the sensor query failed or returned invalid data.
    """
    api_key = os.getenv("TOMTOM_API_KEY") or API_KEY
    if not api_key:
        print("Error fetching TomTom Flow: TOMTOM_API_KEY is not configured.")
        return None

    url = "https://api.tomtom.com/traffic/services/4/flowSegmentData/relative-speed/10/json"
    params = {"key": api_key, "point": f"{lat},{lon}"}

    try:
        requester = session or requests
        response = requester.get(url, params=params, timeout=timeout)
        response.raise_for_status()
        data = response.json()

        flow = data.get("flowSegmentData")
        if not isinstance(flow, dict) or not flow:
            print("Error fetching TomTom Flow: missing flowSegmentData in response.")
            return None

        current_speed = flow.get("currentSpeed")
        free_flow_speed = flow.get("freeFlowSpeed")
        if (
            not isinstance(current_speed, (int, float))
            or not isinstance(free_flow_speed, (int, float))
            or free_flow_speed <= 0
            or current_speed < 0
        ):
            print(
                f"Error fetching TomTom Flow: invalid speed values "
                f"(current={current_speed}, free_flow={free_flow_speed})."
            )
            return None

        congestion_index = max(0.0, min(1.0, 1.0 - (current_speed / free_flow_speed)))
        congestion_percentage = round(congestion_index * 100.0, 1)

        raw_confidence = flow.get("confidence")
        confidence = (
            max(0.0, min(1.0, float(raw_confidence)))
            if isinstance(raw_confidence, (int, float))
            else 0.0
        )

        return {
            "current_speed": current_speed,
            "free_flow_speed": free_flow_speed,
            "congestion_percentage": congestion_percentage,
            "confidence": confidence,
        }
    except Exception as e:
        print(f"Error fetching TomTom Flow: {e}")
        return None


if __name__ == "__main__":
    result = get_realtime_congestion(40.75, -73.98)
    if result:
        print(
            f"Real-time Congestion: {result['congestion_percentage']}% "
            f"(Speed: {result['current_speed']} vs Free: {result['free_flow_speed']}, "
            f"Confidence: {int(result['confidence'] * 100)}%)"
        )
    else:
        print("Real-time Congestion unavailable.")
