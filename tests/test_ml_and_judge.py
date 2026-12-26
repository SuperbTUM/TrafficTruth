import os
import sqlite3
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from tests.stubs import install_missing_stubs

install_missing_stubs()

import llm_judge
from ml_model import BackupCongestionPredictor


class TestMlModel(unittest.TestCase):
    def test_lazy_init_missing_db_and_high_confidence_filtering(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            predictor = BackupCongestionPredictor(db_path=db_path, min_samples=2, min_confidence=0.5)
            # Does not fail when DB doesn't exist yet
            val = predictor.predict(40.75, -73.98)
            self.assertIn(val, {10.0, 15.0, 50.0})
            self.assertFalse(predictor.is_trained)

            llm_judge.init_db(db_path=db_path)
            conn = sqlite3.connect(db_path)
            try:
                # Row 1: low confidence start (0.1) + NULL end -> must be excluded
                conn.execute(
                    """
                    INSERT INTO traffic_audits (
                        timestamp, my_lat, my_lon, dest_lat, dest_lon,
                        start_sensor_congestion, start_sensor_confidence,
                        end_sensor_congestion, end_sensor_confidence,
                        is_holiday, corrected_rating, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    ("2026-12-24 09:00:00", 40.75, -73.98, 40.76, -73.99, 95.0, 0.1, None, None, 0, 9.0, "GHOST_JAM"),
                )
                # Row 2: high confidence start (0.9 -> 20%) + high confidence end (0.8 -> 40%)
                conn.execute(
                    """
                    INSERT INTO traffic_audits (
                        timestamp, my_lat, my_lon, dest_lat, dest_lon,
                        start_sensor_congestion, start_sensor_confidence,
                        end_sensor_congestion, end_sensor_confidence,
                        is_holiday, corrected_rating, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    ("2026-12-24 12:00:00", 40.75, -73.98, 40.76, -73.99, 20.0, 0.9, 40.0, 0.8, 0, 4.0, "ACCURATE"),
                )
                conn.commit()
            finally:
                conn.close()

            predictor.retrain()
            self.assertTrue(predictor.is_trained)
            # Verified sample count must be 2 (both endpoints from Row 2), excluding Row 1's 95.0%
            self.assertEqual(len(predictor._training_coords), 2)

            # Nearby NYC query uses trained model
            nyc_pred = predictor.predict(40.751, -73.981)
            self.assertTrue(0.0 <= nyc_pred <= 100.0)
            self.assertNotEqual(nyc_pred, 95.0)

            # Far-away query (>25 miles from NYC training points) falls back to heuristic
            la_pred = predictor.predict(34.05, -118.24)
            self.assertIn(la_pred, {10.0, 15.0, 50.0})

    def test_legacy_schema_without_confidence_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "legacy.db")
            conn = sqlite3.connect(db_path)
            conn.execute(
                "CREATE TABLE traffic_audits (id INTEGER PRIMARY KEY, my_lat REAL, my_lon REAL, sensor_congestion REAL, corrected_rating REAL, status TEXT, timestamp TEXT, is_holiday BOOLEAN)"
            )
            conn.execute(
                "INSERT INTO traffic_audits (my_lat, my_lon, sensor_congestion, corrected_rating, status, timestamp, is_holiday) VALUES (40.75, -73.98, 15.0, 5.0, 'ACCURATE', '2026-12-24 12:00:00', 0)"
            )
            conn.commit()
            conn.close()

            predictor = BackupCongestionPredictor(db_path=db_path, min_samples=1)
            predictor.retrain()
            self.assertFalse(predictor.is_trained)


class TestLlmJudge(unittest.TestCase):
    def test_import_does_not_crash_without_llm_keys(self):
        # Verified by successful module import with no API keys set in env
        self.assertTrue(hasattr(llm_judge, "evaluate_traffic_truth"))

    def test_parse_judge_response_handles_fences_clamping_and_insufficient_data(self):
        fenced = """```json
        {"is_accurate": false, "corrected_rating": 14, "status": "ghost_jam", "reasoning": "Clear everywhere"}
        ```"""
        parsed = llm_judge.parse_judge_response(fenced)
        self.assertEqual(parsed["status"], "GHOST_JAM")
        self.assertFalse(parsed["is_accurate"])
        self.assertEqual(parsed["corrected_rating"], 10.0)

        insufficient = '{"is_accurate": null, "corrected_rating": null, "status": "INSUFFICIENT_DATA", "reasoning": "All sensors offline"}'
        parsed_insuff = llm_judge.parse_judge_response(insufficient)
        self.assertEqual(parsed_insuff["status"], "INSUFFICIENT_DATA")
        self.assertIsNone(parsed_insuff["is_accurate"])
        self.assertIsNone(parsed_insuff["corrected_rating"])

        self.assertIsNone(llm_judge.parse_judge_response("not json at all"))
        self.assertIsNone(llm_judge.parse_judge_response('{"status": "UNKNOWN_STATUS"}'))

    def test_init_db_migrates_legacy_table_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "migrate.db")
            conn = sqlite3.connect(db_path)
            conn.execute(
                """
                CREATE TABLE traffic_audits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    my_lat REAL, my_lon REAL, dest_lat REAL, dest_lon REAL,
                    google_rating REAL, sensor_congestion REAL, is_holiday BOOLEAN,
                    camera_description TEXT, is_accurate BOOLEAN, corrected_rating REAL,
                    status TEXT, reasoning TEXT
                )
                """
            )
            conn.commit()
            conn.close()

            llm_judge.init_db(db_path=db_path)
            llm_judge.init_db(db_path=db_path)

            conn = sqlite3.connect(db_path)
            cols = {row[1] for row in conn.execute("PRAGMA table_info(traffic_audits)").fetchall()}
            conn.close()
            self.assertIn("start_sensor_congestion", cols)
            self.assertIn("end_camera_distance_miles", cols)

    def test_stream_completion_handles_empty_choices_chunks(self):
        chunk1 = MagicMock()
        chunk1.choices = [MagicMock(delta=MagicMock(content='{"is_accurate": true, "corrected_rating": 2.0,'))]
        chunk2 = MagicMock()
        chunk2.choices = []  # Trailing usage chunk
        chunk3 = MagicMock()
        chunk3.choices = [MagicMock(delta=MagicMock(content=' "status": "ACCURATE", "reasoning": "Matches"}'))]

        gt = llm_judge.GroundTruth(
            camera_desc="Clear traffic",
            camera_available=True,
            camera_distance_miles=0.1,
            camera_is_frozen=False,
            sensor_val=10.0,
            sensor_confidence=0.9,
            sensor_available=True,
            ml_backup_val=15.0,
            is_holiday=False,
        )
        google_report = {
            "congestion_rating": 1.8,
            "worst_segment_status": "NORMAL",
            "delay_minutes": 0.5,
            "raw_data_summary": "Trip takes 120s vs ideal 110s",
        }

        with patch("llm_judge.completion", return_value=[chunk1, chunk2, chunk3]):
            res = llm_judge.evaluate_traffic_truth(google_report, gt, gt, segment_miles=0.8)
        self.assertEqual(res["status"], "ACCURATE")
        self.assertEqual(res["corrected_rating"], 2.0)

    def test_stream_caches_shared_points_and_skips_save_on_google_failure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "stream.db")
            llm_judge.init_db(db_path=db_path)

            fake_cam = {"available": True, "desc": "Clear", "distance_miles": 0.2, "is_frozen": False}
            fake_flow = {"congestion_percentage": 12.0, "confidence": 0.95}
            fake_google = {
                "congestion_rating": 1.5,
                "worst_segment_status": "NORMAL",
                "delay_minutes": 0.0,
                "raw_data_summary": "Clear",
            }
            fake_verdict = {
                "is_accurate": True,
                "corrected_rating": 1.5,
                "status": "ACCURATE",
                "reasoning": "Consistent",
            }

            with patch("llm_judge.fetch_camera_data", return_value=fake_cam) as mock_cam, patch(
                "llm_judge.fetch_flow_data", return_value=fake_flow
            ), patch("llm_judge.fetch_google_maps", side_effect=[fake_google, None]), patch(
                "llm_judge.evaluate_traffic_truth", return_value=fake_verdict
            ), patch("llm_judge.backup_predictor.retrain"):
                results = llm_judge.run_coordinate_stream(
                    [[40.75, -73.98], [40.752, -73.982], [40.754, -73.984]],
                    db_path=db_path,
                )

            # 3 unique points -> camera fetched 3 times (not 4), second segment skipped on Google failure
            self.assertEqual(mock_cam.call_count, 3)
            self.assertEqual(len(results), 2)
            self.assertIsNotNone(results[0])
            self.assertIsNone(results[1])

            conn = sqlite3.connect(db_path)
            count = conn.execute("SELECT COUNT(*) FROM traffic_audits").fetchone()[0]
            conn.close()
            self.assertEqual(count, 1)

    def test_validate_points_and_no_retrain_when_sensors_unavailable(self):
        with self.assertRaises(ValueError):
            llm_judge._validate_points([[40.75, -73.98]])
        with self.assertRaises(ValueError):
            llm_judge._validate_points([[95.0, -73.98], [40.75, -73.98]])
        with self.assertRaises(ValueError):
            llm_judge._validate_points([[True, -73.98], [40.75, -73.98]])

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "unavail.db")
            llm_judge.init_db(db_path=db_path)

            unavail_cam = {"available": False, "desc": "No nearby 511NY camera within range.", "distance_miles": None, "is_frozen": False}
            fake_google = {
                "congestion_rating": 3.0,
                "worst_segment_status": "NORMAL",
                "delay_minutes": 1.0,
                "raw_data_summary": "Slight delay",
            }
            insuff_verdict = {
                "is_accurate": None,
                "corrected_rating": None,
                "status": "INSUFFICIENT_DATA",
                "reasoning": "No sensors or cameras available",
            }

            with patch("llm_judge.fetch_camera_data", return_value=unavail_cam), patch(
                "llm_judge.fetch_flow_data", return_value=None
            ), patch("llm_judge.fetch_google_maps", return_value=fake_google), patch(
                "llm_judge.evaluate_traffic_truth", return_value=insuff_verdict
            ), patch("llm_judge.backup_predictor.retrain") as mock_retrain:
                res = llm_judge.run_audit_segment(40.75, -73.98, 40.752, -73.982, db_path=db_path)

            self.assertEqual(res["status"], "INSUFFICIENT_DATA")
            mock_retrain.assert_not_called()

            conn = sqlite3.connect(db_path)
            row = conn.execute(
                "SELECT sensor_congestion, start_sensor_congestion, status FROM traffic_audits"
            ).fetchone()
            conn.close()
            self.assertIsNone(row[0])
            self.assertIsNone(row[1])
            self.assertEqual(row[2], "INSUFFICIENT_DATA")


if __name__ == "__main__":
    unittest.main()
