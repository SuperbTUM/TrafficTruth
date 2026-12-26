import ctypes
from ctypes import wintypes
import os
import struct
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from tests.stubs import install_missing_stubs

install_missing_stubs()

import benchmark_lag
from coords import Coords
from cv_decoder import (
    RollingTrafficCVScorer,
    _ensure_gdiplus,
    _release_com_stream,
    decode_image_luma,
)
from stream_probes import compute_optional_luma_motion_congestion


def _encode_rgb_bmp(rgb: np.ndarray) -> bytes:
    """Encode an (H, W, 3) uint8 RGB NumPy array into uncompressed 24-bit BMP bytes."""
    h, w, _ = rgb.shape
    bgr = rgb[:, :, ::-1]
    row_size = (w * 3 + 3) & ~3
    pad = row_size - w * 3
    # BMP stores rows bottom-up
    rows = []
    for y in range(h - 1, -1, -1):
        row_bytes = bgr[y].tobytes()
        if pad:
            row_bytes += b"\x00" * pad
        rows.append(row_bytes)
    px = b"".join(rows)
    file_size = 54 + len(px)
    header = b"BM" + struct.pack("<IHHI", file_size, 0, 0, 54)
    dib = struct.pack("<IIIHHIIIIII", 40, w, h, 1, 24, 0, len(px), 2835, 2835, 0, 0)
    return header + dib + px


def _bmp_to_jpeg_via_gdiplus(bmp_bytes: bytes) -> bytes:
    """Re-encode BMP bytes into real JPEG (ffd8ff) using Windows GDI+ for testing."""
    gdiplus, ole32, kernel32 = _ensure_gdiplus()
    kernel32.GlobalSize.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalSize.restype = ctypes.c_size_t
    ole32.GetHGlobalFromStream.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.HGLOBAL)]
    ole32.GetHGlobalFromStream.restype = ctypes.c_long

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", ctypes.c_uint32),
            ("Data2", ctypes.c_uint16),
            ("Data3", ctypes.c_uint16),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class _CodecInfo(ctypes.Structure):
        _fields_ = [
            ("Clsid", _GUID),
            ("FormatID", _GUID),
            ("CodecName", ctypes.c_wchar_p),
            ("DllName", ctypes.c_wchar_p),
            ("FormatDescription", ctypes.c_wchar_p),
            ("FilenameExtension", ctypes.c_wchar_p),
            ("MimeType", ctypes.c_wchar_p),
            ("Flags", ctypes.c_uint32),
            ("Version", ctypes.c_uint32),
            ("SigCount", ctypes.c_uint32),
            ("SigSize", ctypes.c_uint32),
            ("SigPattern", ctypes.c_void_p),
            ("SigMask", ctypes.c_void_p),
        ]

    num_enc = ctypes.c_uint32()
    size_enc = ctypes.c_uint32()
    gdiplus.GdipGetImageEncodersSize(ctypes.byref(num_enc), ctypes.byref(size_enc))
    buf = ctypes.create_string_buffer(size_enc.value)
    gdiplus.GdipGetImageEncoders(num_enc.value, size_enc.value, buf)
    jpeg_clsid = next(
        c.Clsid for c in (_CodecInfo * num_enc.value).from_buffer(buf) if c.MimeType == "image/jpeg"
    )

    hg_in = kernel32.GlobalAlloc(0x0002, len(bmp_bytes))
    ptr_in = kernel32.GlobalLock(hg_in)
    ctypes.memmove(ptr_in, bmp_bytes, len(bmp_bytes))
    kernel32.GlobalUnlock(hg_in)
    s_in = ctypes.c_void_p()
    ole32.CreateStreamOnHGlobal(hg_in, True, ctypes.byref(s_in))

    img = ctypes.c_void_p()
    gdiplus.GdipCreateBitmapFromStream(s_in, ctypes.byref(img))
    s_out = ctypes.c_void_p()
    ole32.CreateStreamOnHGlobal(None, True, ctypes.byref(s_out))
    gdiplus.GdipSaveImageToStream(img, s_out, ctypes.byref(jpeg_clsid), None)

    hg_out = wintypes.HGLOBAL()
    ole32.GetHGlobalFromStream(s_out, ctypes.byref(hg_out))
    sz = kernel32.GlobalSize(hg_out)
    p_out = kernel32.GlobalLock(hg_out)
    jpeg_bytes = ctypes.string_at(p_out, sz)
    kernel32.GlobalUnlock(hg_out)

    gdiplus.GdipDisposeImage(img)
    _release_com_stream(s_in)
    _release_com_stream(s_out)
    return jpeg_bytes


def _make_road_scene(cars: list, bg_luma: int = 75) -> np.ndarray:
    """Create a 90x160 RGB road frame with lane divider and optional (y, x, h, w, val) car blocks."""
    img = np.full((90, 160, 3), bg_luma, dtype=np.uint8)
    # Subtle lane dashes in center
    for x in range(15, 145, 25):
        img[52:54, x : x + 10] = min(255, bg_luma + 30)
    for y, x, ch, cw, val in cars:
        img[y : y + ch, x : x + cw] = val
    return img


@unittest.skipUnless(sys.platform == "win32", "Built-in GDI+ tests require Windows")
class TestCvDecoder(unittest.TestCase):
    def test_decode_real_jpeg_and_bmp_via_gdiplus(self):
        rgb = _make_road_scene([(40, 30, 12, 20, 220)])
        bmp = _encode_rgb_bmp(rgb)
        jpeg = _bmp_to_jpeg_via_gdiplus(bmp)
        self.assertTrue(jpeg.startswith(b"\xff\xd8\xff"))

        luma_bmp, backend_bmp = decode_image_luma(bmp, target_size=(160, 90))
        luma_jpg, backend_jpg = decode_image_luma(jpeg, target_size=(160, 90))

        self.assertEqual(backend_bmp, "gdiplus")
        self.assertEqual(backend_jpg, "gdiplus")
        self.assertEqual(luma_bmp.shape, (90, 160))
        self.assertEqual(luma_jpg.shape, (90, 160))
        # Bright car pixel at (45, 40) vs road asphalt at (70, 40)
        self.assertGreater(float(luma_jpg[45, 40]), 180.0)
        self.assertLess(float(luma_jpg[70, 40]), 110.0)

    def test_rolling_scorer_distinguishes_empty_flowing_and_jammed_regimes(self):
        # 1) Empty clear road with cloud/exposure shift (+30 gray levels) -> EMPTY_CLEAR, low congestion
        scorer_empty = RollingTrafficCVScorer()
        f_empty_1 = _bmp_to_jpeg_via_gdiplus(_encode_rgb_bmp(_make_road_scene([], bg_luma=70)))
        f_empty_2 = _bmp_to_jpeg_via_gdiplus(_encode_rgb_bmp(_make_road_scene([], bg_luma=100)))
        warm = scorer_empty.score_bytes(f_empty_1)
        self.assertEqual(warm["regime"], "WARMUP")
        res_empty = scorer_empty.score_bytes(f_empty_2)
        self.assertEqual(res_empty["regime"], "EMPTY_CLEAR")
        self.assertLessEqual(res_empty["congestion_pct"], 18.0)

        # 2) Flowing traffic: vehicles advance significantly down lanes -> FLOWING, low congestion
        scorer_flow = RollingTrafficCVScorer()
        cars_t0 = [(32, 20, 12, 24, 225), (32, 85, 12, 24, 30), (60, 35, 12, 24, 235)]
        cars_t1 = [(32, 50, 12, 24, 225), (32, 115, 12, 24, 30), (60, 70, 12, 24, 235)]
        f_flow_0 = _bmp_to_jpeg_via_gdiplus(_encode_rgb_bmp(_make_road_scene(cars_t0)))
        f_flow_1 = _bmp_to_jpeg_via_gdiplus(_encode_rgb_bmp(_make_road_scene(cars_t1)))
        scorer_flow.score_bytes(f_flow_0)
        res_flow = scorer_flow.score_bytes(f_flow_1)
        self.assertEqual(res_flow["regime"], "FLOWING")
        self.assertGreaterEqual(res_flow["motion_score"], 0.35)
        self.assertLessEqual(res_flow["congestion_pct"], 35.0)

        # 3) Stationary jam: packed dense vehicles frozen in place across frames -> STATIONARY_JAM
        packed_cars = []
        for y in (28, 44, 62):
            for x in range(16, 136, 20):
                packed_cars.append((y, x, 11, 14, 230 if (x // 20) % 2 == 0 else 20))
        scorer_jam = RollingTrafficCVScorer()
        f_jam_0 = _bmp_to_jpeg_via_gdiplus(_encode_rgb_bmp(_make_road_scene(packed_cars, bg_luma=75)))
        f_jam_1 = _bmp_to_jpeg_via_gdiplus(_encode_rgb_bmp(_make_road_scene(packed_cars, bg_luma=78)))
        scorer_jam.score_bytes(f_jam_0)
        res_jam = scorer_jam.score_bytes(f_jam_1)
        self.assertEqual(res_jam["regime"], "STATIONARY_JAM")
        self.assertGreaterEqual(res_jam["congestion_pct"], 70.0)

        # Stateless helper works out of the box too
        stateless_jam = compute_optional_luma_motion_congestion(f_jam_1, f_jam_0)
        self.assertIsNotNone(stateless_jam)
        self.assertGreaterEqual(stateless_jam, 70.0)

    def test_benchmark_lag_uses_builtin_cv_scorer_without_custom_callback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "cv_lag.db")
            fake_cam = [
                {"name": "FDR Test Cam", "image_url": "https://example.com/fdr.jpg", "video_url": None}
            ]

            packed = [(y, x, 11, 14, 230 if (x // 20) % 2 == 0 else 20) for y in (28, 44, 62) for x in range(16, 136, 20)]
            img_empty = _bmp_to_jpeg_via_gdiplus(_encode_rgb_bmp(_make_road_scene([], bg_luma=75)))
            img_jam_a = _bmp_to_jpeg_via_gdiplus(_encode_rgb_bmp(_make_road_scene(packed, bg_luma=75)))
            img_jam_b = _bmp_to_jpeg_via_gdiplus(_encode_rgb_bmp(_make_road_scene(packed, bg_luma=78)))

            clock = [0.0]
            cam_frames = [img_empty, img_jam_a, img_jam_b]

            def fake_session_get(url, **kwargs):
                payload = cam_frames.pop(0) if cam_frames else img_jam_b
                return MagicMock(status_code=200, content=payload, headers={"Content-Type": "image/jpeg"})

            session = MagicMock()
            session.get.side_effect = fake_session_get

            def fake_tt(lat, lon, session=None):
                return {"current_speed": 30, "free_flow_speed": 35, "congestion_percentage": 14.0, "confidence": 0.9}

            def fake_google(start, end, session=None):
                return {"google_maps_report": {"implied_congestion_pct": 12.0, "worst_segment_status": "NORMAL"}}

            with patch("benchmark_lag.build_pooled_session", return_value=session), patch(
                "benchmark_lag.get_corridor_cameras", return_value=fake_cam
            ), patch("benchmark_lag.get_realtime_congestion", side_effect=fake_tt), patch(
                "benchmark_lag.get_congestion_report", side_effect=fake_google
            ), patch("benchmark_lag.time.monotonic", side_effect=lambda: clock[0]), patch(
                "benchmark_lag.time.sleep", side_effect=lambda dt: clock.__setitem__(0, clock[0] + dt)
            ), patch("stream_probes.time.monotonic", side_effect=lambda: clock[0]):
                summary = benchmark_lag.run_lag_benchmark(
                    start=Coords(40.75, -73.98),
                    end=Coords(40.76, -73.99),
                    corridor_id="cv-auto",
                    camera_interval=5.0,
                    tomtom_interval=15.0,
                    iterations=2,
                    db_path=db_path,
                    cusum_warmup_samples=1,
                )

            self.assertIn("camera_cv:FDR Test Cam", summary["sources"])
            self.assertGreaterEqual(summary["sources"]["camera_cv:FDR Test Cam"]["samples"], 1)


if __name__ == "__main__":
    unittest.main()
