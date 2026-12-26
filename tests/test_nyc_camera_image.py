import base64
import os
import unittest
from unittest.mock import MagicMock, patch

from tests.stubs import install_missing_stubs

install_missing_stubs()

import nyc_camera_image


class TestNycCameraImage(unittest.TestCase):
    def setUp(self):
        nyc_camera_image.clear_camera_cache()

    def test_get_closest_camera_respects_distance_limit_disabled_and_cache(self):
        catalog = [
            {
                "Name": "Disabled Cam",
                "Latitude": 40.7501,
                "Longitude": -73.9801,
                "Url": "https://example.com/disabled.jpg",
                "Disabled": True,
            },
            {
                "Name": "Missing Url Cam",
                "Latitude": 40.7501,
                "Longitude": -73.9801,
                "Url": None,
            },
            {
                "Name": "Midtown Cam",
                "Latitude": 40.7510,
                "Longitude": -73.9810,
                "Url": "https://example.com/midtown.jpg",
                "RoadwayName": "5th Ave",
                "DirectionOfTravel": "NB",
            },
        ]
        resp = MagicMock()
        resp.json.return_value = catalog

        with patch.dict(os.environ, {"NY511_API_KEY": "test-key"}), patch(
            "nyc_camera_image.requests.get", return_value=resp
        ) as mock_get:
            cam = nyc_camera_image.get_closest_camera(40.75, -73.98)
            self.assertIsNotNone(cam)
            self.assertEqual(cam["name"], "Midtown Cam")
            self.assertEqual(cam["roadway"], "5th Ave")
            self.assertLess(cam["distance_miles"], 0.2)

            # Second call hits TTL cache instead of downloading catalog again
            cam2 = nyc_camera_image.get_closest_camera(40.75, -73.98)
            self.assertEqual(cam2["name"], "Midtown Cam")
            self.assertEqual(mock_get.call_count, 1)

            # Coordinates far outside NYC (e.g. Los Angeles) should return None
            far_cam = nyc_camera_image.get_closest_camera(34.05, -118.24)
            self.assertIsNone(far_cam)

    def test_analyze_camera_truth_captures_base64_frames_over_time(self):
        frame_bytes = [b"frame-zero", b"frame-thirty", b"frame-sixty"]
        responses = []
        for payload in frame_bytes:
            r = MagicMock()
            r.content = payload
            r.headers = {"Content-Type": "image/jpeg"}
            responses.append(r)

        llm_msg = MagicMock()
        llm_msg.content = "View shows 3 cars moving in travel lanes, flow is FLOWING (Logic: Signal cleared)."
        llm_choice = MagicMock()
        llm_choice.message = llm_msg
        llm_resp = MagicMock()
        llm_resp.choices = [llm_choice]

        camera_data = {"name": "Midtown Cam", "image_url": "https://example.com/cam.jpg"}

        with patch("nyc_camera_image.requests.get", side_effect=responses) as mock_get, patch(
            "nyc_camera_image.time.sleep"
        ) as mock_sleep, patch("nyc_camera_image.litellm.completion", return_value=llm_resp) as mock_llm:
            result = nyc_camera_image.analyze_camera_truth(camera_data, frames=3, interval=30.0)

        self.assertTrue(result["ok"])
        self.assertEqual(result["frames_captured"], 3)
        self.assertEqual(result["unique_frames"], 3)
        self.assertFalse(result["is_frozen_feed"])
        self.assertEqual(mock_get.call_count, 3)
        self.assertEqual(mock_sleep.call_count, 2)

        # Verify actual base64-encoded snapshots were sent (not raw URLs!)
        sent_content = mock_llm.call_args.kwargs["messages"][0]["content"]
        image_parts = [item["image_url"]["url"] for item in sent_content if item["type"] == "image_url"]
        self.assertEqual(len(image_parts), 3)
        for raw, uri in zip(frame_bytes, image_parts):
            expected_prefix = "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
            self.assertEqual(uri, expected_prefix)

    def test_analyze_camera_truth_detects_frozen_feed_and_rejects_html(self):
        frozen_resp = MagicMock()
        frozen_resp.content = b"identical-jpeg-bytes"
        frozen_resp.headers = {"Content-Type": "image/jpeg"}

        llm_msg = MagicMock()
        llm_msg.content = "View shows static scene, flow is UNKNOWN (Logic: Identical frozen frames)."
        llm_resp = MagicMock()
        llm_resp.choices = [MagicMock(message=llm_msg)]

        camera_data = {"name": "Frozen Cam", "image_url": "https://example.com/frozen.jpg"}
        with patch("nyc_camera_image.requests.get", return_value=frozen_resp), patch(
            "nyc_camera_image.time.sleep"
        ), patch("nyc_camera_image.litellm.completion", return_value=llm_resp) as mock_llm:
            result = nyc_camera_image.analyze_camera_truth(camera_data, frames=3, interval=0)

        self.assertTrue(result["ok"])
        self.assertTrue(result["is_frozen_feed"])
        prompt_text = mock_llm.call_args.kwargs["messages"][0]["content"][0]["text"]
        self.assertIn("byte-identical", prompt_text)

        # Non-image Content-Type should fail cleanly instead of forwarding HTML to Vision LLM
        html_resp = MagicMock()
        html_resp.content = b"<html>error</html>"
        html_resp.headers = {"Content-Type": "text/html"}
        with patch("nyc_camera_image.requests.get", return_value=html_resp), patch(
            "nyc_camera_image.time.sleep"
        ):
            failed = nyc_camera_image.analyze_camera_truth(camera_data, frames=2, interval=0)
            self.assertFalse(failed["ok"])
            self.assertEqual(failed["frames_captured"], 0)

    def test_get_corridor_cameras_covers_start_mid_end_and_prefers_roadway(self):
        catalog = [
            {
                "Name": "Start FDR",
                "Latitude": 40.7100,
                "Longitude": -73.9800,
                "Url": "https://example.com/start.jpg",
                "RoadwayName": "FDR Dr",
            },
            {
                "Name": "Mid Cross Street",
                "Latitude": 40.7300,
                "Longitude": -73.9805,
                "Url": "https://example.com/cross.jpg",
                "RoadwayName": "E 14th St",
            },
            {
                "Name": "Mid FDR",
                "Latitude": 40.7300,
                "Longitude": -73.9810,
                "Url": "https://example.com/mid.jpg",
                "RoadwayName": "FDR Dr",
            },
            {
                "Name": "End FDR",
                "Latitude": 40.7500,
                "Longitude": -73.9800,
                "Url": "https://example.com/end.jpg",
                "RoadwayName": "FDR Dr",
            },
            {
                "Name": "Far Off Corridor",
                "Latitude": 40.7300,
                "Longitude": -74.0300,
                "Url": "https://example.com/far.jpg",
                "RoadwayName": "West St",
            },
        ]
        resp = MagicMock()
        resp.json.return_value = catalog

        with patch.dict(os.environ, {"NY511_API_KEY": "test-key"}), patch(
            "nyc_camera_image.requests.get", return_value=resp
        ):
            cams = nyc_camera_image.get_corridor_cameras(
                40.7100,
                -73.9800,
                40.7500,
                -73.9800,
                max_corridor_distance_miles=0.5,
                max_cameras=3,
                preferred_roadway="FDR",
            )

        self.assertEqual([c["name"] for c in cams], ["Start FDR", "Mid FDR", "End FDR"])
        self.assertLess(cams[0]["progress_fraction"], cams[1]["progress_fraction"])
        self.assertLess(cams[1]["progress_fraction"], cams[2]["progress_fraction"])


if __name__ == "__main__":
    unittest.main()
