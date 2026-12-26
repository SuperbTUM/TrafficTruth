from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import statistics
import threading
import time
from typing import Callable, Deque, Dict, List, Optional
from urllib.parse import urljoin, urlparse

import requests
from requests.adapters import HTTPAdapter


def build_pooled_session(pool_size: int = 16) -> requests.Session:
    """Create a requests.Session configured with persistent HTTP keep-alive pools."""
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _parse_http_datetime(header_val: Optional[str]) -> Optional[float]:
    """Parse an HTTP-date header (RFC 7231 / Last-Modified) into UTC epoch seconds."""
    if not header_val or not isinstance(header_val, str):
        return None
    try:
        dt = parsedate_to_datetime(header_val.strip())
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except (TypeError, ValueError):
        return None


@dataclass
class FrameSnapshot:
    """Captured camera snapshot metadata and optional bytes for rolling ring buffers."""

    observed_at: float
    event_time: str
    publish_timestamp: Optional[float]
    http_status: int
    not_modified: bool
    changed: bool
    sha256: Optional[str]
    byte_size: int
    etag: Optional[str]
    last_modified: Optional[str]
    content_type: Optional[str]
    fetch_ms: float
    image_bytes: Optional[bytes] = None


class ConditionalSnapshotPoller:
    """
    HTTP conditional poller (ETag / If-Modified-Since) with SHA-256 frame-change tracking,
    bounded in-memory ring buffer, and publish-time anchored phase-locked cadence estimation.
    """

    def __init__(self, max_history: int = 12, session: Optional[requests.Session] = None):
        self.max_history = max_history
        self.session = session or build_pooled_session()
        self._lock = threading.Lock()
        self._ring_buffer: Deque[FrameSnapshot] = deque(maxlen=max_history)
        self._anchor_times: Deque[float] = deque(maxlen=32)
        self._last_publish_ts: Optional[float] = None
        self._last_etag: Optional[str] = None
        self._last_modified: Optional[str] = None
        self._last_sha256: Optional[str] = None
        self.total_polls = 0
        self.not_modified_count = 0
        self.change_count = 0

    def poll(self, image_url: str, timeout: float = 10.0) -> FrameSnapshot:
        """Fetch a snapshot conditionally and update publish-time cadence and ring buffer."""
        headers = {"Cache-Control": "no-cache"}
        with self._lock:
            if self._last_etag:
                headers["If-None-Match"] = self._last_etag
            if self._last_modified:
                headers["If-Modified-Since"] = self._last_modified
            prev_sha = self._last_sha256
            prev_pub = self._last_publish_ts

        t0 = time.monotonic()
        resp = self.session.get(image_url, headers=headers, timeout=timeout)
        fetch_ms = round((time.monotonic() - t0) * 1000.0, 2)
        now = time.time()
        fallback_event_time = datetime.fromtimestamp(now, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        )

        if resp.status_code == 304:
            etag = resp.headers.get("ETag") or self._last_etag
            last_mod = resp.headers.get("Last-Modified") or self._last_modified
            pub_ts = _parse_http_datetime(last_mod)
            event_time = (
                datetime.fromtimestamp(pub_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
                if pub_ts is not None
                else fallback_event_time
            )
            snap = FrameSnapshot(
                observed_at=now,
                event_time=event_time,
                publish_timestamp=pub_ts,
                http_status=304,
                not_modified=True,
                changed=False,
                sha256=prev_sha,
                byte_size=0,
                etag=etag,
                last_modified=last_mod,
                content_type=None,
                fetch_ms=fetch_ms,
                image_bytes=None,
            )
            with self._lock:
                self.total_polls += 1
                self.not_modified_count += 1
                self._last_etag = etag
                self._last_modified = last_mod
            return snap

        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "image/jpeg").split(";")[0].strip().lower()
        if not content_type.startswith("image/"):
            raise ValueError(f"Expected image Content-Type, got {content_type!r}")
        if not resp.content:
            raise ValueError("Empty snapshot response body.")

        sha256 = hashlib.sha256(resp.content).hexdigest()
        etag = resp.headers.get("ETag")
        last_mod = resp.headers.get("Last-Modified")
        pub_ts = _parse_http_datetime(last_mod)
        event_time = (
            datetime.fromtimestamp(pub_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            if pub_ts is not None
            else fallback_event_time
        )
        changed = sha256 != prev_sha

        snap = FrameSnapshot(
            observed_at=now,
            event_time=event_time,
            publish_timestamp=pub_ts,
            http_status=resp.status_code,
            not_modified=False,
            changed=changed,
            sha256=sha256,
            byte_size=len(resp.content),
            etag=etag,
            last_modified=last_mod,
            content_type=content_type,
            fetch_ms=fetch_ms,
            image_bytes=resp.content if changed else None,
        )

        with self._lock:
            self.total_polls += 1
            if etag:
                self._last_etag = etag
            if last_mod:
                self._last_modified = last_mod
            if changed:
                self._last_sha256 = sha256
                self.change_count += 1
                # Anchor phase to monotonic server Last-Modified when available; else local poll time.
                anchor = (
                    pub_ts
                    if (pub_ts is not None and (prev_pub is None or pub_ts > prev_pub))
                    else now
                )
                if pub_ts is not None:
                    self._last_publish_ts = pub_ts
                self._anchor_times.append(anchor)
                self._ring_buffer.append(snap)

        return snap

    def estimate_refresh_cadence(self) -> Optional[float]:
        """Estimate median seconds between genuine frame publishes."""
        with self._lock:
            times = list(self._anchor_times)
        if len(times) < 2:
            return None
        deltas = [t2 - t1 for t1, t2 in zip(times, times[1:]) if t2 > t1]
        if not deltas:
            return None
        return round(float(statistics.median(deltas)), 2)

    def next_poll_delay(
        self,
        default_interval: float = 15.0,
        calibration_interval: float = 2.0,
        phase_offset: float = 0.5,
        min_delay: float = 1.0,
        max_delay: float = 120.0,
    ) -> float:
        """
        Compute phase-locked sleep seconds until the next expected publish window.
        Uses brisk calibration_interval until at least 2 frame updates reveal cadence,
        then projects forward from the publish anchor without truncating long cadences.
        """
        cadence = self.estimate_refresh_cadence()
        with self._lock:
            last_anchor = self._anchor_times[-1] if self._anchor_times else None
            num_anchors = len(self._anchor_times)

        if cadence is None or last_anchor is None or num_anchors < 2:
            return min(default_interval, calibration_interval) if num_anchors >= 1 else default_interval

        now = time.time()
        next_target = last_anchor + cadence + phase_offset
        while next_target < now + min_delay:
            next_target += cadence

        delay = next_target - now
        return round(max(min_delay, min(max_delay, delay)), 2)

    def get_recent_frames(self, limit: Optional[int] = None) -> List[FrameSnapshot]:
        """Return newest changed frames from the in-memory rolling ring buffer."""
        with self._lock:
            frames = list(self._ring_buffer)
        if limit is not None:
            return frames[-limit:]
        return frames


def compute_optional_luma_motion_congestion(
    curr_bytes: Optional[bytes],
    prev_bytes: Optional[bytes],
    scorer: Optional[Callable[[bytes, Optional[bytes]], Optional[float]]] = None,
) -> Optional[float]:
    """
    Compute a 0-100% camera congestion/stall indicator using a custom CV scorer or cv_decoder
    (OpenCV -> Pillow -> built-in Windows GDI+ fallback). Returns None if decoding fails.
    """
    if curr_bytes is None:
        return None
    if scorer is not None:
        val = scorer(curr_bytes, prev_bytes)
        return None if val is None else round(max(0.0, min(100.0, float(val))), 1)

    if prev_bytes is None:
        return None

    try:
        from cv_decoder import score_image_pair

        return score_image_pair(curr_bytes, prev_bytes)
    except Exception:
        return None


def inspect_hls_live_edge(
    video_url: Optional[str],
    session: Optional[requests.Session] = None,
    timeout: float = 5.0,
    max_hops: int = 2,
) -> Optional[dict]:
    """
    Inspect an HLS (.m3u8) playlist and identify the live-edge media segment without
    downloading buffered segments. Returns None for non-HLS URLs or failures.
    """
    if not isinstance(video_url, str) or not video_url.strip():
        return None
    parsed = urlparse(video_url.strip())
    if parsed.scheme not in {"http", "https"} or ".m3u8" not in parsed.path.lower():
        return None

    requester = session or requests
    current_url = video_url.strip()

    try:
        for _ in range(max_hops):
            resp = requester.get(current_url, timeout=timeout)
            resp.raise_for_status()
            lines = [line.strip() for line in resp.text.splitlines() if line.strip()]

            variant_url = None
            for idx, line in enumerate(lines):
                if line.startswith("#EXT-X-STREAM-INF"):
                    for next_line in lines[idx + 1 :]:
                        if not next_line.startswith("#"):
                            variant_url = urljoin(current_url, next_line)
                            break
                    if variant_url:
                        break
            if variant_url:
                current_url = variant_url
                continue

            target_duration = None
            media_sequence = None
            pending_duration = None
            pending_pdt = None
            segments = []

            for line in lines:
                if line.startswith("#EXT-X-TARGETDURATION:"):
                    try:
                        target_duration = float(line.split(":", 1)[1])
                    except ValueError:
                        pass
                elif line.startswith("#EXT-X-MEDIA-SEQUENCE:"):
                    try:
                        media_sequence = int(line.split(":", 1)[1])
                    except ValueError:
                        pass
                elif line.startswith("#EXT-X-PROGRAM-DATE-TIME:"):
                    pending_pdt = line.split(":", 1)[1].strip()
                elif line.startswith("#EXTINF:"):
                    dur_part = line.split(":", 1)[1].split(",", 1)[0].strip()
                    try:
                        pending_duration = float(dur_part)
                    except ValueError:
                        pending_duration = None
                elif not line.startswith("#"):
                    segments.append(
                        {
                            "uri": urljoin(current_url, line),
                            "duration": pending_duration,
                            "program_date_time": pending_pdt,
                        }
                    )
                    pending_duration = None
                    pending_pdt = None

            if not segments:
                return None

            live_seg = segments[-1]
            return {
                "playlist_url": current_url,
                "target_duration": target_duration,
                "media_sequence": media_sequence,
                "segment_count": len(segments),
                "live_edge_segment_url": live_seg["uri"],
                "live_edge_duration": live_seg["duration"],
                "live_edge_program_date_time": live_seg["program_date_time"],
            }
    except Exception:
        return None

    return None


class CusumCongestionDetector:
    """
    Online two-sided CUSUM + EWMA change-point detector with optional warmup baseline
    calibration and slow clear-regime tracking so rush hour and overnight baselines adapt.
    """

    def __init__(
        self,
        baseline: Optional[float] = None,
        threshold: float = 25.0,
        clear_threshold: float = 20.0,
        drift: float = 5.0,
        ewma_alpha: float = 0.4,
        warmup_samples: Optional[int] = None,
        baseline_alpha: float = 0.05,
    ):
        self.fixed_baseline = baseline is not None
        self.baseline = float(baseline) if baseline is not None else None
        self.threshold = threshold
        self.clear_threshold = clear_threshold
        self.drift = drift
        self.ewma_alpha = ewma_alpha
        self.warmup_samples = (0 if baseline is not None else 3) if warmup_samples is None else warmup_samples
        self.baseline_alpha = baseline_alpha
        self._warmup_values: List[float] = []
        self.ewma: Optional[float] = None
        self.cusum_high = 0.0
        self.cusum_low = 0.0
        self.state = "CLEAR"

    def update(self, value: Optional[float]) -> Dict[str, object]:
        """Ingest one congestion observation (0-100%) and return updated CUSUM state."""
        if value is None:
            return {
                "state": self.state,
                "baseline": round(self.baseline, 2) if self.baseline is not None else None,
                "cusum_high": round(self.cusum_high, 2),
                "cusum_low": round(self.cusum_low, 2),
                "ewma": round(self.ewma, 2) if self.ewma is not None else None,
                "updated": False,
            }

        val = float(value)
        if self.ewma is None:
            self.ewma = val
        else:
            self.ewma = self.ewma_alpha * val + (1.0 - self.ewma_alpha) * self.ewma

        if self.baseline is None or len(self._warmup_values) < self.warmup_samples:
            self._warmup_values.append(val)
            self.baseline = float(statistics.median(self._warmup_values))
            if len(self._warmup_values) < self.warmup_samples:
                return {
                    "state": self.state,
                    "baseline": round(self.baseline, 2),
                    "cusum_high": 0.0,
                    "cusum_low": 0.0,
                    "ewma": round(self.ewma, 2),
                    "updated": True,
                }

        if self.state == "CLEAR":
            self.cusum_high = max(0.0, self.cusum_high + (val - self.baseline) - self.drift)
            if self.cusum_high >= self.threshold:
                self.state = "ALERT"
                self.cusum_low = 0.0
            elif not self.fixed_baseline and abs(val - self.baseline) <= self.drift * 2.0:
                self.baseline = (1.0 - self.baseline_alpha) * self.baseline + self.baseline_alpha * val
        else:
            self.cusum_low = max(0.0, self.cusum_low + (self.baseline - val) - self.drift)
            if self.cusum_low >= self.clear_threshold:
                self.state = "CLEAR"
                self.cusum_high = 0.0

        return {
            "state": self.state,
            "baseline": round(self.baseline, 2),
            "cusum_high": round(self.cusum_high, 2),
            "cusum_low": round(self.cusum_low, 2),
            "ewma": round(self.ewma, 2),
            "updated": True,
        }
