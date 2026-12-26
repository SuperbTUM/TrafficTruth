import os
import sqlite3
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from tests.stubs import install_missing_stubs

install_missing_stubs()

from coords import Coords
import benchmark_lag
from stream_probes import (
    ConditionalSnapshotPoller,
    CusumCongestionDetector,
    inspect_hls_live_edge,
)


class TestStreamProbes(unittest.TestCase):
    def test_publish_anchored_phase_lock_and_304_handling(self):
        session = MagicMock()
        # Server publishes at :00 and :30, even though client polls late at :08 and :38!
        r1 = MagicMock(
            status_code=200,
            content=b"jpeg-frame-1",
            headers={
                "Content-Type": "image/jpeg",
                "ETag": '"v1"',
                "Last-Modified": "Sat, 26 Dec 2026 21:00:00 GMT",
            },
        )
        r2 = MagicMock(status_code=304, headers={"ETag": '"v1"'})
        r3 = MagicMock(
            status_code=200,
            content=b"jpeg-frame-2",
            headers={
                "Content-Type": "image/jpeg",
                "ETag": '"v2"',
                "Last-Modified": "Sat, 26 Dec 2026 21:00:30 GMT",
            },
        )
        r4 = MagicMock(status_code=200, content=b"jpeg-frame-2", headers={"Content-Type": "image/jpeg"})

        session.get.side_effect = [r1, r2, r3, r4]
        poller = ConditionalSnapshotPoller(max_history=5, session=session)

        # Poll arrival times deliberately offset by +8s from Last-Modified (:08, :15, :38, :40)
        with patch("stream_probes.time.time", side_effect=[1798318808.0, 1798318815.0, 1798318838.0, 1798318840.0]):
            s1 = poller.poll("https://example.com/cam.jpg")
            # After 1 change, next_poll_delay uses brisk calibration_interval (2.0s)
            self.assertEqual(poller.next_poll_delay(default_interval=15.0, calibration_interval=2.0), 2.0)
            s2 = poller.poll("https://example.com/cam.jpg")
            s3 = poller.poll("https://example.com/cam.jpg")
            s4 = poller.poll("https://example.com/cam.jpg")

        self.assertTrue(s1.changed)
        self.assertTrue(s2.not_modified)
        self.assertTrue(s3.changed)
        self.assertFalse(s4.changed)
        self.assertEqual(poller.estimate_refresh_cadence(), 30.0)

        # At :42 (:12 after Last-Modified :30), target next publish is :60 + 0.5 = :60.5 -> 18.5s (not capped to 15s!)
        with patch("stream_probes.time.time", return_value=1798318842.0):
            self.assertEqual(poller.next_poll_delay(default_interval=15.0), 18.5)

    def test_inspect_hls_live_edge_resolves_master_and_tail_segment(self):
        session = MagicMock()
        master = MagicMock(text="#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=800000\nsub/chunklist.m3u8\n")
        media = MagicMock(
            text=(
                "#EXTM3U\n"
                "#EXT-X-TARGETDURATION:4\n"
                "#EXT-X-MEDIA-SEQUENCE:101\n"
                "#EXTINF:4.0,\n"
                "seg101.ts\n"
                "#EXT-X-PROGRAM-DATE-TIME:2026-12-26T21:00:04Z\n"
                "#EXTINF:4.0,\n"
                "seg102.ts\n"
            )
        )
        session.get.side_effect = [master, media]

        info = inspect_hls_live_edge("https://cdn.example.com/live/master.m3u8", session=session)
        self.assertIsNotNone(info)
        self.assertEqual(info["live_edge_segment_url"], "https://cdn.example.com/live/sub/seg102.ts")
        self.assertEqual(info["segment_count"], 2)
        self.assertIsNone(inspect_hls_live_edge("rtsp://cam.example.com/stream"))

    def test_cusum_adaptive_warmup_avoids_rush_hour_false_alarms(self):
        # Rush-hour corridor starts at ~45% congestion; fixed baseline=20% would false-alarm,
        # whereas adaptive warmup=3 learns ~45% baseline cleanly.
        det = CusumCongestionDetector(warmup_samples=3, threshold=25.0, clear_threshold=20.0, drift=5.0)
        self.assertEqual(det.update(44.0)["state"], "CLEAR")
        self.assertEqual(det.update(46.0)["state"], "CLEAR")
        self.assertEqual(det.update(45.0)["state"], "CLEAR")
        self.assertAlmostEqual(det.baseline, 45.0, places=1)

        # Normal rush-hour oscillation (+5%) stays CLEAR
        self.assertEqual(det.update(50.0)["state"], "CLEAR")

        # Sudden severe jam (80% -> +35 above 45 baseline - 5 drift = +30 >= 25) fires immediately
        res_shock = det.update(80.0)
        self.assertEqual(res_shock["state"], "ALERT")

        # Gradual recovery to 30% requires 2 samples to clear (45.25 - 30 - 5 = 10.25 < 20 -> 20.5 >= 20)
        self.assertEqual(det.update(30.0)["state"], "ALERT")
        self.assertEqual(det.update(30.0)["state"], "CLEAR")


class TestLagBenchmark(unittest.TestCase):
    def test_multirate_adaptive_scheduler_escalates_google_and_samples_corridor(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "lag.db")

            fake_cams = [
                {
                    "name": "Lincoln Start",
                    "image_url": "https://example.com/cam_start.jpg",
                    "video_url": "https://example.com/cam_start.m3u8",
                },
                {
                    "name": "Lincoln Mid",
                    "image_url": "https://example.com/cam_mid.jpg",
                    "video_url": None,
                },
            ]

            # Simulates 0.0 -> 30.0s with camera_interval=5s, tomtom_interval=10s,
            # google_steady_interval=60s, google_escalation_interval=10s.
            # At t=10s, tomtom_start & camera_cv jump -> Google escalates immediately instead of waiting for t=60s!
            clock = [0.0]

            def fake_monotonic():
                return clock[0]

            def fake_sleep(dt):
                clock[0] += dt

            def fake_utc_now():
                sec = int(clock[0])
                ms = int((clock[0] - sec) * 1000000)
                return f"2026-12-26T21:00:{sec:02d}.{ms:06d}Z"

            def fake_tt(lat, lon, session=None):
                t = clock[0]
                if abs(lat - 40.75) < 0.0005:  # start
                    val = 14.0 if t < 10.0 else 80.0
                elif abs(lat - 40.755) < 0.0005:  # midpoint
                    val = 18.0 if t < 20.0 else 70.0
                else:  # end
                    val = 15.0
                return {"current_speed": 10, "free_flow_speed": 35, "congestion_percentage": val, "confidence": 0.9}

            google_calls = []

            def fake_google(start, end, session=None):
                t = clock[0]
                google_calls.append(t)
                pct = 12.0 if t < 20.0 else 75.0
                status = "NORMAL" if t < 20.0 else "TRAFFIC_JAM"
                return {"google_maps_report": {"implied_congestion_pct": pct, "worst_segment_status": status}}

            def fake_session_get(url, headers=None, **kwargs):
                t = clock[0]
                if url.endswith(".m3u8"):
                    return MagicMock(text="#EXTM3U\n#EXT-X-TARGETDURATION:4\n#EXTINF:4.0,\nseg1.ts\n")
                if "cam_start" in url:
                    # Changes every 10s
                    bucket = int(t // 10)
                    etag = f'"s{bucket}"'
                    if headers and headers.get("If-None-Match") == etag:
                        return MagicMock(status_code=304, headers={"ETag": etag})
                    payload = b"clear" if bucket == 0 else f"jam-{bucket}".encode()
                    return MagicMock(status_code=200, content=payload, headers={"Content-Type": "image/jpeg", "ETag": etag})
                # cam_mid changes every 10s
                bucket = int(t // 10)
                return MagicMock(status_code=200, content=f"mid-{bucket}".encode(), headers={"Content-Type": "image/jpeg"})

            session = MagicMock()
            session.get.side_effect = fake_session_get

            def fake_scorer(curr_bytes, prev_bytes):
                return 82.0 if b"jam" in curr_bytes else 12.0

            with patch("benchmark_lag.build_pooled_session", return_value=session), patch(
                "benchmark_lag.get_corridor_cameras", return_value=fake_cams
            ), patch("benchmark_lag.get_realtime_congestion", side_effect=fake_tt), patch(
                "benchmark_lag.get_congestion_report", side_effect=fake_google
            ), patch("benchmark_lag._utc_iso_now", side_effect=fake_utc_now), patch(
                "benchmark_lag.time.monotonic", side_effect=fake_monotonic
            ), patch("benchmark_lag.time.sleep", side_effect=fake_sleep), patch(
                "stream_probes.time.monotonic", side_effect=fake_monotonic
            ), patch("stream_probes.time.time", side_effect=lambda: 1798318800.0 + clock[0]):
                summary = benchmark_lag.run_lag_benchmark(
                    start=Coords(40.75, -73.98),
                    end=Coords(40.76, -73.99),
                    corridor_id="lincoln-multi",
                    camera_interval=5.0,
                    tomtom_interval=10.0,
                    google_steady_interval=60.0,
                    google_escalation_interval=10.0,
                    iterations=4,
                    db_path=db_path,
                    cusum_warmup_samples=1,
                    frame_scorer=fake_scorer,
                )

            # Google started at t=0, escalated immediately at t=10 when fast sources tripped, and polled at t=20
            self.assertIn(0.0, google_calls)
            self.assertIn(10.0, google_calls)
            self.assertIn(20.0, google_calls)

            # Multiple corridor cameras & midpoint sensor recorded
            self.assertIn("Lincoln Start", summary["cameras_by_name"])
            self.assertIn("Lincoln Mid", summary["cameras_by_name"])
            self.assertIn("tomtom_midpoint", summary["sources"])
            self.assertIn("camera_cv:Lincoln Start", summary["sources"])

            # Fast sources alerted at t=10s while Google flipped at t=20s -> +10s lead time!
            self.assertEqual(summary["sources"]["tomtom_start"]["lead_seconds_vs_google"], 10.0)
            self.assertEqual(summary["sources"]["camera_cv:Lincoln Start"]["lead_seconds_vs_google"], 10.0)

            conn = sqlite3.connect(db_path)
            wal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            conn.close()
            self.assertEqual(wal_mode.lower(), "wal")


if __name__ == "__main__":
    unittest.main()
