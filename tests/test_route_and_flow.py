import os
import sqlite3
import unittest
from unittest.mock import MagicMock, patch

from tests.stubs import install_missing_stubs

install_missing_stubs()

from coords import Coords, haversine_miles
import realtime_flow
import route_api


class TestCoordsAndSchema(unittest.TestCase):
    def test_haversine_identical_and_known_distance(self):
        self.assertEqual(haversine_miles(40.75, -73.98, 40.75, -73.98), 0.0)
        # Times Square to Central Park South (~0.8 miles)
        dist = haversine_miles(40.7580, -73.9855, 40.7678, -73.9815)
        self.assertTrue(0.5 < dist < 1.0)

    def test_schema_is_idempotent(self):
        schema_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "schema.sql")
        with open(schema_path, "r", encoding="utf-8") as f:
            sql = f.read()

        conn = sqlite3.connect(":memory:")
        try:
            conn.executescript(sql)
            conn.executescript(sql)
            cols = {row[1] for row in conn.execute("PRAGMA table_info(traffic_audits)").fetchall()}
            self.assertIn("start_sensor_confidence", cols)
            self.assertIn("end_sensor_confidence", cols)
            self.assertIn("start_camera_distance_miles", cols)
        finally:
            conn.close()


class TestRouteApi(unittest.TestCase):
    def _mock_post_response(self, payload, status_code=200):
        resp = MagicMock()
        resp.status_code = status_code
        resp.json.return_value = payload
        if status_code >= 400:
            resp.raise_for_status.side_effect = Exception(f"HTTP {status_code}")
        return resp

    def test_calibrated_ratings_and_interval_summary(self):
        origin = Coords(40.75, -73.98)
        dest = Coords(40.76, -73.99)

        # Free flow (actual == static -> 1.0/10, 0% speed drop)
        resp_clear = self._mock_post_response(
            {
                "routes": [
                    {
                        "duration": "300s",
                        "staticDuration": "300s",
                        "legs": [{"travelAdvisory": {"speedReadingIntervals": [{"speed": "NORMAL"}]}}],
                    }
                ]
            }
        )
        with patch.dict(os.environ, {"GOOGLE_MAPS_API_KEY": "test-key"}), patch(
            "route_api.requests.post", return_value=resp_clear
        ) as mock_post:
            report = route_api.get_congestion_report(origin, dest)["google_maps_report"]
            self.assertEqual(report["congestion_rating"], 1.0)
            self.assertEqual(report["implied_congestion_pct"], 0.0)
            self.assertEqual(report["worst_segment_status"], "NORMAL")
            self.assertEqual(mock_post.call_args.kwargs["timeout"], 10.0)

        # 2x duration delay (50% speed reduction -> 5.5/10)
        resp_jam = self._mock_post_response(
            {
                "routes": [
                    {
                        "duration": "600.5s",
                        "staticDuration": "300s",
                        "legs": [
                            {
                                "travelAdvisory": {
                                    "speedReadingIntervals": [
                                        {"speed": "SLOW"},
                                        {"speed": "TRAFFIC_JAM"},
                                    ]
                                }
                            }
                        ],
                    }
                ]
            }
        )
        with patch.dict(os.environ, {"GOOGLE_MAPS_API_KEY": "test-key"}), patch(
            "route_api.requests.post", return_value=resp_jam
        ):
            report = route_api.get_congestion_report(origin, dest)["google_maps_report"]
            self.assertEqual(report["congestion_rating"], 5.5)
            self.assertEqual(report["implied_congestion_pct"], 50.0)
            self.assertEqual(report["worst_segment_status"], "TRAFFIC_JAM")
            self.assertEqual(report["jam_interval_count"], 1)
            self.assertEqual(report["slow_interval_count"], 1)

    def test_missing_travel_advisory_and_error_handling(self):
        origin = Coords(40.75, -73.98)
        dest = Coords(40.76, -73.99)

        resp_no_adv = self._mock_post_response(
            {"routes": [{"duration": "120s", "staticDuration": "120s", "legs": [{}]}]}
        )
        with patch.dict(os.environ, {"GOOGLE_MAPS_API_KEY": "test-key"}), patch(
            "route_api.requests.post", return_value=resp_no_adv
        ):
            report = route_api.get_congestion_report(origin, dest)["google_maps_report"]
            self.assertEqual(report["worst_segment_status"], "NORMAL")

        resp_empty = self._mock_post_response({"routes": []})
        with patch.dict(os.environ, {"GOOGLE_MAPS_API_KEY": "test-key"}), patch(
            "route_api.requests.post", return_value=resp_empty
        ):
            with self.assertRaises(ValueError):
                route_api.get_congestion_report(origin, dest)


class TestRealtimeFlow(unittest.TestCase):
    def test_valid_flow_calculation(self):
        resp = MagicMock()
        resp.json.return_value = {
            "flowSegmentData": {
                "currentSpeed": 15,
                "freeFlowSpeed": 30,
                "confidence": 0.92,
            }
        }
        with patch.dict(os.environ, {"TOMTOM_API_KEY": "test-key"}), patch(
            "realtime_flow.requests.get", return_value=resp
        ) as mock_get:
            result = realtime_flow.get_realtime_congestion(40.75, -73.98)
            self.assertEqual(result["congestion_percentage"], 50.0)
            self.assertEqual(result["confidence"], 0.92)
            self.assertEqual(mock_get.call_args.kwargs["timeout"], 10.0)

    def test_error_payload_returns_none_not_100_percent(self):
        resp = MagicMock()
        resp.json.return_value = {"detailedError": {"message": "Forbidden"}}
        with patch.dict(os.environ, {"TOMTOM_API_KEY": "test-key"}), patch(
            "realtime_flow.requests.get", return_value=resp
        ):
            self.assertIsNone(realtime_flow.get_realtime_congestion(40.75, -73.98))

    def test_http_failure_returns_none(self):
        resp = MagicMock()
        resp.raise_for_status.side_effect = Exception("HTTP 429")
        with patch.dict(os.environ, {"TOMTOM_API_KEY": "test-key"}), patch(
            "realtime_flow.requests.get", return_value=resp
        ):
            self.assertIsNone(realtime_flow.get_realtime_congestion(40.75, -73.98))

    def test_missing_api_key_returns_none(self):
        with patch.object(realtime_flow, "API_KEY", None), patch.dict(
            os.environ, {}, clear=True
        ):
            self.assertIsNone(realtime_flow.get_realtime_congestion(40.75, -73.98))


if __name__ == "__main__":
    unittest.main()
