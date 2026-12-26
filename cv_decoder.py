import atexit
from collections import deque
import ctypes
from ctypes import wintypes
from io import BytesIO
import sys
import threading
from typing import Deque, Dict, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Built-in Windows GDI+ image decoder fallback (zero extra dependencies)
# ---------------------------------------------------------------------------

_gdi_lock = threading.Lock()
_gdi_state = {"initialized": False, "token": None, "gdiplus": None, "ole32": None, "kernel32": None}


class _GdiplusStartupInput(ctypes.Structure):
    _fields_ = [
        ("GdiplusVersion", ctypes.c_uint32),
        ("DebugEventCallback", ctypes.c_void_p),
        ("SuppressBackgroundThread", ctypes.c_int),
        ("SuppressExternalCodecs", ctypes.c_int),
    ]


class _Rect(ctypes.Structure):
    _fields_ = [
        ("X", ctypes.c_int),
        ("Y", ctypes.c_int),
        ("Width", ctypes.c_int),
        ("Height", ctypes.c_int),
    ]


class _BitmapData(ctypes.Structure):
    _fields_ = [
        ("Width", ctypes.c_uint32),
        ("Height", ctypes.c_uint32),
        ("Stride", ctypes.c_int32),
        ("PixelFormat", ctypes.c_int32),
        ("Scan0", ctypes.c_void_p),
        ("Reserved", ctypes.c_void_p),
    ]


def _shutdown_gdiplus() -> None:
    with _gdi_lock:
        if _gdi_state["initialized"] and _gdi_state["gdiplus"] is not None:
            try:
                _gdi_state["gdiplus"].GdiplusShutdown(_gdi_state["token"])
            except Exception:
                pass
            _gdi_state["initialized"] = False


def _ensure_gdiplus():
    """Lazily initialize Windows GDI+ once per process."""
    if sys.platform != "win32":
        raise RuntimeError("GDI+ decoder is only available on Windows.")

    if _gdi_state["initialized"]:
        return _gdi_state["gdiplus"], _gdi_state["ole32"], _gdi_state["kernel32"]

    gdiplus = ctypes.WinDLL("gdiplus")
    ole32 = ctypes.WinDLL("ole32")
    kernel32 = ctypes.WinDLL("kernel32")

    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
    kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalFree.restype = wintypes.HGLOBAL
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalUnlock.restype = wintypes.BOOL

    ole32.CreateStreamOnHGlobal.argtypes = [
        wintypes.HGLOBAL,
        wintypes.BOOL,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    ole32.CreateStreamOnHGlobal.restype = ctypes.c_long

    gdiplus.GdiplusStartup.argtypes = [
        ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.POINTER(_GdiplusStartupInput),
        ctypes.c_void_p,
    ]
    gdiplus.GdiplusStartup.restype = ctypes.c_int
    gdiplus.GdiplusShutdown.argtypes = [ctypes.c_ulonglong]
    gdiplus.GdiplusShutdown.restype = None
    gdiplus.GdipCreateBitmapFromStream.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    gdiplus.GdipCreateBitmapFromStream.restype = ctypes.c_int
    gdiplus.GdipGetImageWidth.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    gdiplus.GdipGetImageWidth.restype = ctypes.c_int
    gdiplus.GdipGetImageHeight.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    gdiplus.GdipGetImageHeight.restype = ctypes.c_int
    gdiplus.GdipBitmapLockBits.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_Rect),
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.POINTER(_BitmapData),
    ]
    gdiplus.GdipBitmapLockBits.restype = ctypes.c_int
    gdiplus.GdipBitmapUnlockBits.argtypes = [ctypes.c_void_p, ctypes.POINTER(_BitmapData)]
    gdiplus.GdipBitmapUnlockBits.restype = ctypes.c_int
    gdiplus.GdipDisposeImage.argtypes = [ctypes.c_void_p]
    gdiplus.GdipDisposeImage.restype = ctypes.c_int

    token = ctypes.c_ulonglong(0)
    startup_input = _GdiplusStartupInput(1, None, 0, 0)
    status = gdiplus.GdiplusStartup(ctypes.byref(token), ctypes.byref(startup_input), None)
    if status != 0:
        raise RuntimeError(f"GdiplusStartup failed with status {status}")

    _gdi_state["initialized"] = True
    _gdi_state["token"] = token
    _gdi_state["gdiplus"] = gdiplus
    _gdi_state["ole32"] = ole32
    _gdi_state["kernel32"] = kernel32
    atexit.register(_shutdown_gdiplus)
    return gdiplus, ole32, kernel32


def _release_com_stream(stream_ptr: ctypes.c_void_p) -> None:
    if stream_ptr and stream_ptr.value:
        vtable = ctypes.cast(stream_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        release_fn = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])
        release_fn(stream_ptr)


def _decode_via_gdiplus(image_bytes: bytes) -> np.ndarray:
    """Decode JPEG/PNG/BMP/GIF bytes to float32 grayscale (H, W) using Windows GDI+."""
    GMEM_MOVEABLE = 0x0002
    IMAGE_LOCK_READ = 1
    PIXEL_FORMAT_24BPP_RGB = 0x21808  # Memory byte order is B, G, R

    with _gdi_lock:
        gdiplus, ole32, kernel32 = _ensure_gdiplus()
        hglob = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(image_bytes))
        if not hglob:
            raise MemoryError("GlobalAlloc failed for image buffer.")

        ptr = kernel32.GlobalLock(hglob)
        if not ptr:
            kernel32.GlobalFree(hglob)
            raise MemoryError("GlobalLock failed for image buffer.")
        ctypes.memmove(ptr, image_bytes, len(image_bytes))
        kernel32.GlobalUnlock(hglob)

        stream = ctypes.c_void_p()
        hr = ole32.CreateStreamOnHGlobal(hglob, True, ctypes.byref(stream))
        if hr != 0:
            kernel32.GlobalFree(hglob)
            raise ValueError(f"CreateStreamOnHGlobal failed: {hr}")

        bitmap = ctypes.c_void_p()
        locked = False
        bdata = _BitmapData()
        try:
            st = gdiplus.GdipCreateBitmapFromStream(stream, ctypes.byref(bitmap))
            if st != 0 or not bitmap.value:
                raise ValueError(f"Failed to decode image bytes via GDI+ (status={st}).")

            bw = ctypes.c_uint32()
            bh = ctypes.c_uint32()
            gdiplus.GdipGetImageWidth(bitmap, ctypes.byref(bw))
            gdiplus.GdipGetImageHeight(bitmap, ctypes.byref(bh))
            width, height = int(bw.value), int(bh.value)
            if width <= 0 or height <= 0:
                raise ValueError(f"Invalid decoded image dimensions: {width}x{height}")

            rect = _Rect(0, 0, width, height)
            st_lock = gdiplus.GdipBitmapLockBits(
                bitmap, ctypes.byref(rect), IMAGE_LOCK_READ, PIXEL_FORMAT_24BPP_RGB, ctypes.byref(bdata)
            )
            if st_lock != 0 or not bdata.Scan0:
                raise ValueError(f"GdipBitmapLockBits failed (status={st_lock}).")
            locked = True

            stride = abs(int(bdata.Stride))
            raw_buf = (ctypes.c_ubyte * (stride * height)).from_address(bdata.Scan0)
            arr_2d = np.ctypeslib.as_array(raw_buf).reshape(height, stride)
            bgr = arr_2d[:, : width * 3].reshape(height, width, 3).astype(np.float32)
            if bdata.Stride < 0:
                bgr = bgr[::-1]

            # ITU-R BT.601 luma from BGR channels
            luma = 0.114 * bgr[:, :, 0] + 0.587 * bgr[:, :, 1] + 0.299 * bgr[:, :, 2]
            return np.ascontiguousarray(luma, dtype=np.float32)
        finally:
            if locked and bitmap.value:
                gdiplus.GdipBitmapUnlockBits(bitmap, ctypes.byref(bdata))
            if bitmap.value:
                gdiplus.GdipDisposeImage(bitmap)
            _release_com_stream(stream)


def _resize_luma_numpy(luma: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """Fast vectorized nearest/grid resize to (target_w, target_h) in pure NumPy."""
    target_w, target_h = target_size
    src_h, src_w = luma.shape
    if src_w == target_w and src_h == target_h:
        return luma
    row_idx = np.linspace(0, src_h - 1, target_h).astype(np.int32)
    col_idx = np.linspace(0, src_w - 1, target_w).astype(np.int32)
    return luma[np.ix_(row_idx, col_idx)]


def decode_image_luma(
    image_bytes: bytes,
    target_size: Tuple[int, int] = (160, 90),
) -> Tuple[np.ndarray, str]:
    """
    Decode encoded image bytes (JPEG, PNG, BMP, GIF) to a resized float32 grayscale array (H, W).
    Tries OpenCV -> Pillow -> built-in Windows GDI+.
    """
    if not isinstance(image_bytes, (bytes, bytearray)) or not image_bytes:
        raise ValueError("image_bytes must be non-empty bytes.")

    # 1. OpenCV if installed
    try:
        import cv2  # type: ignore

        buf = np.frombuffer(image_bytes, dtype=np.uint8)
        gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("cv2.imdecode returned None")
        resized = cv2.resize(gray, target_size, interpolation=cv2.INTER_AREA).astype(np.float32)
        return resized, "cv2"
    except ImportError:
        pass

    # 2. Pillow if installed
    try:
        from PIL import Image  # type: ignore

        img = Image.open(BytesIO(image_bytes)).convert("L").resize(target_size)
        return np.asarray(img, dtype=np.float32), "pillow"
    except ImportError:
        pass

    # 3. Built-in Windows GDI+ fallback
    if sys.platform == "win32":
        luma = _decode_via_gdiplus(bytes(image_bytes))
        return _resize_luma_numpy(luma, target_size), "gdiplus"

    raise RuntimeError(
        "No image decoder available. Install 'pillow' or 'opencv-python' on non-Windows platforms."
    )


class RollingTrafficCVScorer:
    """
    Lightweight, lighting-normalized CV traffic scorer operating over a rolling frame buffer.
    Combines temporal pixel displacement, spatial edge occupancy, and median background
    foreground ratios to distinguish EMPTY_CLEAR vs. FLOWING vs. STATIONARY_JAM.
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (160, 90),
        roi: Tuple[float, float, float, float] = (0.25, 0.92, 0.08, 0.92),
        history_len: int = 8,
        motion_pixel_thresh: float = 12.0,
        edge_thresh: float = 14.0,
        fg_thresh: float = 15.0,
    ):
        self.target_size = target_size
        self.roi = roi
        self.history: Deque[np.ndarray] = deque(maxlen=max(2, history_len))
        self.motion_pixel_thresh = motion_pixel_thresh
        self.edge_thresh = edge_thresh
        self.fg_thresh = fg_thresh
        self._lock = threading.Lock()

    def _extract_roi(self, luma: np.ndarray) -> np.ndarray:
        h, w = luma.shape
        y0 = max(0, min(h - 2, int(h * self.roi[0])))
        y1 = max(y0 + 2, min(h, int(h * self.roi[1])))
        x0 = max(0, min(w - 2, int(w * self.roi[2])))
        x1 = max(x0 + 2, min(w, int(w * self.roi[3])))
        return luma[y0:y1, x0:x1]

    def _compute_edge_occupancy(self, roi_arr: np.ndarray) -> float:
        dx = np.abs(np.diff(roi_arr, axis=1, prepend=roi_arr[:, :1]))
        dy = np.abs(np.diff(roi_arr, axis=0, prepend=roi_arr[:1, :]))
        grad = 0.5 * (dx + dy)
        edge_fraction = float(np.mean(grad > self.edge_thresh))
        # Empty asphalt + lane markers typically yield <0.05; packed cars yield >=0.18..0.40
        return round(min(1.0, edge_fraction / 0.35), 3)

    def score_bytes(self, image_bytes: bytes) -> Optional[Dict[str, object]]:
        """Decode image_bytes and return congestion metrics, or None on the very first warmup frame."""
        luma, backend = decode_image_luma(image_bytes, target_size=self.target_size)
        roi_arr = self._extract_roi(luma)
        # Zero-center luma to normalize global exposure/cloud lighting shifts
        roi_norm = roi_arr - float(np.median(roi_arr))
        texture_occ = self._compute_edge_occupancy(roi_arr)

        with self._lock:
            prev_norm = self.history[-1] if self.history else None
            self.history.append(roi_norm)
            frames = list(self.history)

        if prev_norm is None:
            return {
                "congestion_pct": None,
                "motion_score": None,
                "texture_occupancy": texture_occ,
                "foreground_ratio": None,
                "regime": "WARMUP",
                "decoder_backend": backend,
            }

        abs_diff = np.abs(roi_norm - prev_norm)
        changed_frac = float(np.mean(abs_diff > self.motion_pixel_thresh))
        mean_diff_norm = min(1.0, float(np.mean(abs_diff)) / 18.0)
        motion_score = round(min(1.0, 0.65 * changed_frac / 0.25 + 0.35 * mean_diff_norm), 3)

        fg_ratio = None
        if len(frames) >= 3:
            bg = np.median(np.stack(frames, axis=0), axis=0)
            fg_ratio = round(float(np.mean(np.abs(roi_norm - bg) > self.fg_thresh)), 3)

        # Regime & congestion mapping:
        # 1) Active motion -> Flowing (even if many cars are present, traffic is moving)
        # 2) Low motion + low texture -> Empty clear road (avoid 3 AM false jams!)
        # 3) Low motion + high texture -> Stationary packed jam
        # 4) Moderate motion + high texture -> Slow/stop-and-go congestion
        if motion_score >= 0.35:
            regime = "FLOWING"
            congestion_pct = round(max(5.0, min(35.0, (1.0 - motion_score) * 35.0 + texture_occ * 15.0)), 1)
        elif texture_occ < 0.22 and motion_score < 0.20:
            regime = "EMPTY_CLEAR"
            congestion_pct = round(max(0.0, min(18.0, texture_occ * 40.0 + (fg_ratio or 0.0) * 20.0)), 1)
        elif motion_score < 0.15 and texture_occ >= 0.22:
            regime = "STATIONARY_JAM"
            density_boost = min(1.0, (texture_occ - 0.22) / 0.45)
            congestion_pct = round(70.0 + 30.0 * (0.6 * density_boost + 0.4 * (1.0 - motion_score / 0.15)), 1)
        else:
            regime = "CONGESTED_SLOW"
            congestion_pct = round(40.0 + 35.0 * max(0.0, 1.0 - motion_score / 0.35) * min(1.0, texture_occ + 0.3), 1)

        return {
            "congestion_pct": max(0.0, min(100.0, congestion_pct)),
            "motion_score": motion_score,
            "texture_occupancy": texture_occ,
            "foreground_ratio": fg_ratio,
            "regime": regime,
            "decoder_backend": backend,
        }


def score_image_pair(curr_bytes: Optional[bytes], prev_bytes: Optional[bytes]) -> Optional[float]:
    """Stateless convenience helper returning 0-100% congestion from two consecutive image payloads."""
    if not curr_bytes or not prev_bytes:
        return None
    scorer = RollingTrafficCVScorer()
    scorer.score_bytes(prev_bytes)
    res = scorer.score_bytes(curr_bytes)
    return res["congestion_pct"] if res else None
