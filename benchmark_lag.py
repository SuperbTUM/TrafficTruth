import argparse
import concurrent.futures
from datetime import datetime, timezone
import json
import sqlite3
import statistics
import time
from typing import Callable, Dict, List, Optional, Tuple

from coords import Coords, haversine_miles
from cv_decoder import RollingTrafficCVScorer
from llm_judge import DEFAULT_DB_PATH, _validate_points, init_db
from nyc_camera_image import get_closest_camera, get_corridor_cameras
from realtime_flow import get_realtime_congestion
from route_api import get_congestion_report
from stream_probes import (
    ConditionalSnapshotPoller,
    CusumCongestionDetector,
    build_pooled_session,
    compute_optional_luma_motion_congestion,
    inspect_hls_live_edge,
)

MIDPOINT_SENSOR_MIN_MILES = 0.5


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_iso_epoch(ts: Optional[str]) -> Optional[float]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _measure_tomtom(lat: float, lon: float, session) -> Tuple[Optional[dict], float, str]:
    t0 = time.monotonic()
    data = get_realtime_congestion(lat, lon, session=session)
    fetch_ms = round((time.monotonic() - t0) * 1000.0, 2)
    return data, fetch_ms, _utc_iso_now()


def _measure_google(start: Coords, end: Coords, session) -> Tuple[Optional[dict], float, str]:
    t0 = time.monotonic()
    try:
        report = get_congestion_report(start, end, session=session)["google_maps_report"]
    except Exception as e:
        print(f"Benchmark Google Routes error: {e}")
        report = None
    fetch_ms = round((time.monotonic() - t0) * 1000.0, 2)
    return report, fetch_ms, _utc_iso_now()


def _measure_camera(
    cam_info: dict,
    poller: ConditionalSnapshotPoller,
    session,
    frame_scorer: Optional[Callable[[bytes, Optional[bytes]], Optional[float]]] = None,
    cv_scorer: Optional[RollingTrafficCVScorer] = None,
) -> Tuple[Optional[dict], Optional[dict], Optional[float], Optional[str], str]:
    """Poll one camera snapshot + HLS edge and score visual congestion via CV."""
    image_url = cam_info.get("image_url")
    if not image_url:
        return None, None, None, None, ""

    prev_frames = poller.get_recent_frames(limit=1)
    prev_bytes = prev_frames[-1].image_bytes if prev_frames else None

    try:
        snap = poller.poll(image_url)
    except Exception as e:
        print(f"Benchmark camera snapshot error ({cam_info.get('name')}): {e}")
        snap = None

    hls_info = inspect_hls_live_edge(cam_info.get("video_url"), session=session)
    if snap is None:
        return None, hls_info, None, None, ""

    cv_congestion = None
    cv_detail = f"sha={snap.sha256[:8] if snap.sha256 else 'none'}"
    if snap.changed and snap.image_bytes is not None:
        if frame_scorer is not None:
            cv_congestion = compute_optional_luma_motion_congestion(
                snap.image_bytes, prev_bytes, scorer=frame_scorer
            )
        elif cv_scorer is not None:
            try:
                cv_res = cv_scorer.score_bytes(snap.image_bytes)
                if cv_res is not None:
                    cv_congestion = cv_res.get("congestion_pct")
                    cv_detail = (
                        f"regime={cv_res.get('regime')}|"
                        f"motion={cv_res.get('motion_score')}|"
                        f"tex={cv_res.get('texture_occupancy')}|"
                        f"backend={cv_res.get('decoder_backend')}"
                    )
            except Exception as e:
                print(f"CV decode/score warning ({cam_info.get('name')}): {e}")

    probe = {
        "camera_name": cam_info.get("name"),
        "image_url": image_url,
        "video_url": cam_info.get("video_url"),
        "observed_at": datetime.fromtimestamp(snap.observed_at, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        ),
        "event_time": snap.event_time,
        "http_status": snap.http_status,
        "not_modified": int(snap.not_modified),
        "etag": snap.etag,
        "last_modified": snap.last_modified,
        "frame_sha256": snap.sha256,
        "byte_size": snap.byte_size,
        "changed": int(snap.changed),
        "fetch_ms": snap.fetch_ms,
        "hls_target_duration": hls_info["target_duration"] if hls_info else None,
        "hls_segment_count": hls_info["segment_count"] if hls_info else None,
    }
    return probe, hls_info, cv_congestion, snap.event_time, cv_detail


def _build_lag_row(
    corridor_id: str,
    tick_index: int,
    source: str,
    event_time: str,
    observed_at: str,
    available: bool,
    congestion_pct: Optional[float],
    confidence: Optional[float],
    detector: CusumCongestionDetector,
    fetch_ms: float,
    detail: str,
) -> Tuple[tuple, bool]:
    prev_state = detector.state
    cusum = detector.update(congestion_pct if available else None)
    newly_alerted = prev_state != "ALERT" and cusum["state"] == "ALERT"
    row = (
        corridor_id,
        tick_index,
        observed_at,
        event_time,
        source,
        int(available),
        congestion_pct,
        confidence,
        cusum["cusum_high"],
        cusum["state"],
        fetch_ms,
        detail,
    )
    return row, newly_alerted


def _discover_corridor_cameras(start: Coords, end: Coords, session, max_cameras: int = 3) -> List[dict]:
    """Find distributed corridor cameras, falling back to endpoint cameras if none lie close to the line."""
    cameras = get_corridor_cameras(
        start.latitude,
        start.longitude,
        end.latitude,
        end.longitude,
        max_corridor_distance_miles=0.5,
        max_cameras=max_cameras,
        session=session,
    )
    if cameras:
        return cameras

    fallback = []
    seen_urls = set()
    for pt in (start, end):
        cam = get_closest_camera(pt.latitude, pt.longitude, session=session)
        if cam and cam.get("image_url") not in seen_urls:
            fallback.append(cam)
            seen_urls.add(cam.get("image_url"))
    return fallback


def run_lag_benchmark(
    start: Coords,
    end: Coords,
    corridor_id: Optional[str] = None,
    interval: Optional[float] = None,
    camera_interval: float = 5.0,
    tomtom_interval: Optional[float] = None,
    google_steady_interval: float = 60.0,
    google_escalation_interval: float = 15.0,
    escalation_window_seconds: float = 300.0,
    iterations: Optional[int] = 10,
    duration_seconds: Optional[float] = None,
    db_path: str = DEFAULT_DB_PATH,
    phase_lock: bool = False,
    max_cameras: int = 3,
    cusum_warmup_samples: Optional[int] = None,
    frame_scorer: Optional[Callable[[bytes, Optional[bytes]], Optional[float]]] = None,
) -> dict:
    """
    Decoupled multi-rate benchmark poller:
    - Polls corridor cameras briskly (or publish-anchored phase-locked cadence).
    - Polls TomTom Flow at start, midpoint (when >0.5 mi), and end at tomtom_interval.
    - Polls Google Routes at google_steady_interval, escalating to google_escalation_interval
      immediately whenever a fast source trips its adaptive CUSUM detector.
    """
    tt_interval = (
        tomtom_interval
        if tomtom_interval is not None
        else (interval if interval is not None else 15.0)
    )
    if iterations is not None and iterations < 1:
        raise ValueError("iterations must be >= 1")
    if duration_seconds is not None and duration_seconds < 0:
        raise ValueError("duration_seconds must be >= 0")

    cid = corridor_id or f"{start.latitude:.4f},{start.longitude:.4f}->{end.latitude:.4f},{end.longitude:.4f}"
    init_db(db_path=db_path)

    warmup = (
        cusum_warmup_samples
        if cusum_warmup_samples is not None
        else min(3, max(1, (iterations or 12) // 4))
    )

    session = build_pooled_session()
    cameras = _discover_corridor_cameras(start, end, session=session, max_cameras=max_cameras)
    segment_miles = haversine_miles(start.latitude, start.longitude, end.latitude, end.longitude)
    include_midpoint = segment_miles > MIDPOINT_SENSOR_MIN_MILES
    mid_lat = (start.latitude + end.latitude) / 2.0
    mid_lon = (start.longitude + end.longitude) / 2.0

    pollers: Dict[str, ConditionalSnapshotPoller] = {}
    cv_scorers: Dict[str, RollingTrafficCVScorer] = {}
    detectors: Dict[str, CusumCongestionDetector] = {
        "google_routes": CusumCongestionDetector(warmup_samples=warmup),
        "tomtom_start": CusumCongestionDetector(warmup_samples=warmup),
        "tomtom_end": CusumCongestionDetector(warmup_samples=warmup),
    }
    if include_midpoint:
        detectors["tomtom_midpoint"] = CusumCongestionDetector(warmup_samples=warmup)

    for idx, cam in enumerate(cameras):
        cam_key = cam.get("name") or f"cam_{idx}"
        pollers[cam_key] = ConditionalSnapshotPoller(max_history=16, session=session)
        cv_scorers[cam_key] = RollingTrafficCVScorer()
        detectors[f"camera_cv:{cam_key}"] = CusumCongestionDetector(warmup_samples=warmup)

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")

    start_mono = time.monotonic()
    effective_duration = (
        duration_seconds
        if duration_seconds is not None
        else ((iterations - 1) * tt_interval if iterations is not None else 300.0)
    )
    end_mono = start_mono + effective_duration

    cam_due = {cam.get("name") or f"cam_{idx}": start_mono for idx, cam in enumerate(cameras)}
    tomtom_due = start_mono
    google_due = start_mono
    google_escalation_until = start_mono - 1.0
    tomtom_cycles = 0
    tick = 0

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(4, len(cameras) + 4)) as executor:
            while True:
                now_mono = time.monotonic()
                due_cams = [
                    (idx, cam, cam.get("name") or f"cam_{idx}")
                    for idx, cam in enumerate(cameras)
                    if cam_due[cam.get("name") or f"cam_{idx}"] <= now_mono + 1e-6
                ]
                run_tomtom = tomtom_due <= now_mono + 1e-6
                run_google = google_due <= now_mono + 1e-6

                # Ensure tick 0 executes all sources cleanly, and stop when target cycles/duration reached
                if not due_cams and not run_tomtom and not run_google:
                    next_wake = min([tomtom_due, google_due, *cam_due.values()])
                    if iterations is not None and tomtom_cycles >= iterations and duration_seconds is None:
                        break
                    if next_wake > end_mono + 1e-6:
                        break
                    sleep_for = max(0.0, next_wake - now_mono)
                    if sleep_for > 0:
                        time.sleep(sleep_for)
                    continue

                tick_observed_at = _utc_iso_now()
                cam_futures = {}
                for _, cam, cam_key in due_cams:
                    cam_futures[cam_key] = executor.submit(
                        _measure_camera,
                        cam,
                        pollers[cam_key],
                        session,
                        frame_scorer,
                        cv_scorers[cam_key],
                    )

                f_tt_start = f_tt_mid = f_tt_end = f_google = None
                if run_tomtom:
                    f_tt_start = executor.submit(_measure_tomtom, start.latitude, start.longitude, session)
                    f_tt_end = executor.submit(_measure_tomtom, end.latitude, end.longitude, session)
                    if include_midpoint:
                        f_tt_mid = executor.submit(_measure_tomtom, mid_lat, mid_lon, session)
                if run_google:
                    f_google = executor.submit(_measure_google, start, end, session)

                lag_rows: List[tuple] = []
                fast_source_alerted = False

                for _, cam, cam_key in due_cams:
                    cam_probe, hls_info, cv_cong, cam_event_ts, cv_detail = cam_futures[cam_key].result()
                    if cam_probe is not None:
                        conn.execute(
                            """
                            INSERT INTO camera_refresh_probes (
                                corridor_id, camera_name, image_url, video_url, observed_at,
                                http_status, not_modified, etag, last_modified, frame_sha256,
                                byte_size, changed, fetch_ms, hls_target_duration, hls_segment_count
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                cid,
                                cam_probe["camera_name"],
                                cam_probe["image_url"],
                                cam_probe["video_url"],
                                cam_probe["observed_at"],
                                cam_probe["http_status"],
                                cam_probe["not_modified"],
                                cam_probe["etag"],
                                cam_probe["last_modified"],
                                cam_probe["frame_sha256"],
                                cam_probe["byte_size"],
                                cam_probe["changed"],
                                cam_probe["fetch_ms"],
                                cam_probe["hls_target_duration"],
                                cam_probe["hls_segment_count"],
                            ),
                        )
                        if cv_cong is not None:
                            row, alerted = _build_lag_row(
                                corridor_id=cid,
                                tick_index=tick,
                                source=f"camera_cv:{cam_key}",
                                event_time=cam_event_ts or tick_observed_at,
                                observed_at=tick_observed_at,
                                available=True,
                                congestion_pct=cv_cong,
                                confidence=1.0,
                                detector=detectors[f"camera_cv:{cam_key}"],
                                fetch_ms=cam_probe["fetch_ms"],
                                detail=cv_detail,
                            )
                            lag_rows.append(row)
                            fast_source_alerted = fast_source_alerted or alerted

                    if hls_info:
                        print(
                            f"[Tick {tick} | {cam_key}] HLS live-edge ready "
                            f"(segments={hls_info['segment_count']}, target={hls_info['target_duration']}s)"
                        )

                    next_cam_delay = (
                        pollers[cam_key].next_poll_delay(default_interval=camera_interval)
                        if phase_lock
                        else camera_interval
                    )
                    cam_due[cam_key] = now_mono + next_cam_delay

                if run_tomtom:
                    tomtom_cycles += 1
                    tomtom_due = now_mono + tt_interval
                    tt_entries = [
                        ("tomtom_start", f_tt_start.result()),
                        ("tomtom_end", f_tt_end.result()),
                    ]
                    if f_tt_mid is not None:
                        tt_entries.append(("tomtom_midpoint", f_tt_mid.result()))

                    for src_name, (tt_data, tt_ms, tt_ts) in tt_entries:
                        row, alerted = _build_lag_row(
                            corridor_id=cid,
                            tick_index=tick,
                            source=src_name,
                            event_time=tt_ts,
                            observed_at=tick_observed_at,
                            available=tt_data is not None,
                            congestion_pct=tt_data["congestion_percentage"] if tt_data else None,
                            confidence=tt_data["confidence"] if tt_data else 0.0,
                            detector=detectors[src_name],
                            fetch_ms=tt_ms,
                            detail=f"speed={tt_data['current_speed']}/{tt_data['free_flow_speed']}"
                            if tt_data
                            else "UNAVAILABLE",
                        )
                        lag_rows.append(row)
                        fast_source_alerted = fast_source_alerted or alerted

                if run_google:
                    g_report, g_ms, g_ts = f_google.result()
                    row, _ = _build_lag_row(
                        corridor_id=cid,
                        tick_index=tick,
                        source="google_routes",
                        event_time=g_ts,
                        observed_at=tick_observed_at,
                        available=g_report is not None,
                        congestion_pct=g_report["implied_congestion_pct"] if g_report else None,
                        confidence=1.0 if g_report else 0.0,
                        detector=detectors["google_routes"],
                        fetch_ms=g_ms,
                        detail=g_report.get("worst_segment_status", "UNKNOWN") if g_report else "UNAVAILABLE",
                    )
                    lag_rows.append(row)
                    g_cadence = (
                        google_escalation_interval
                        if now_mono < google_escalation_until
                        else google_steady_interval
                    )
                    google_due = now_mono + g_cadence

                # Escalate Google polling immediately when any fast source flips to ALERT
                if fast_source_alerted:
                    google_escalation_until = now_mono + escalation_window_seconds
                    if not run_google:
                        google_due = min(google_due, now_mono)
                    else:
                        google_due = min(google_due, now_mono + google_escalation_interval)

                if lag_rows:
                    conn.executemany(
                        """
                        INSERT INTO lag_observations (
                            corridor_id, tick_index, observed_at, event_time, source,
                            available, congestion_pct, confidence, cusum_score,
                            alert_state, fetch_ms, detail
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        lag_rows,
                    )
                conn.commit()
                tick += 1

                if iterations is not None and tomtom_cycles >= iterations and duration_seconds is None:
                    # Allow one escalated Google check if an alert fired on the final TomTom cycle
                    if google_due > now_mono + 1e-6:
                        break
    finally:
        conn.close()
        session.close()

    return summarize_lag_benchmark(db_path=db_path, corridor_id=cid)


def _summarize_camera_rows(rows: list) -> dict:
    change_epochs = []
    fetch_times = []
    not_mod_count = 0
    hls_targets = []
    for obs_at, _, not_mod, changed, fetch_ms, hls_dur, _ in rows:
        if not_mod:
            not_mod_count += 1
        if fetch_ms is not None:
            fetch_times.append(float(fetch_ms))
        if hls_dur is not None:
            hls_targets.append(float(hls_dur))
        if changed:
            ep = _parse_iso_epoch(obs_at)
            if ep is not None:
                change_epochs.append(ep)

    cadence_deltas = [t2 - t1 for t1, t2 in zip(change_epochs, change_epochs[1:]) if t2 > t1]
    return {
        "total_polls": len(rows),
        "http_304_count": not_mod_count,
        "frame_changes": len(change_epochs),
        "median_refresh_seconds": round(float(statistics.median(cadence_deltas)), 2) if cadence_deltas else None,
        "avg_fetch_ms": round(float(statistics.mean(fetch_times)), 2) if fetch_times else None,
        "hls_target_duration": hls_targets[-1] if hls_targets else None,
    }


def summarize_lag_benchmark(db_path: str = DEFAULT_DB_PATH, corridor_id: Optional[str] = None) -> dict:
    """Compute camera refresh cadence, HTTP fetch latency, and CUSUM alert lead-time statistics."""
    conn = sqlite3.connect(db_path)
    try:
        cam_filter = "WHERE corridor_id = ?" if corridor_id else ""
        params = (corridor_id,) if corridor_id else ()

        cam_rows = conn.execute(
            f"""
            SELECT camera_name, observed_at, http_status, not_modified, changed, fetch_ms, hls_target_duration, hls_segment_count
            FROM camera_refresh_probes
            {cam_filter}
            ORDER BY id ASC
            """,
            params,
        ).fetchall()

        all_cam_tuples = [r[1:] for r in cam_rows]
        by_name: Dict[str, list] = {}
        for row in cam_rows:
            name = row[0] or "Unknown Camera"
            by_name.setdefault(name, []).append(row[1:])

        camera_summary = _summarize_camera_rows(all_cam_tuples)
        cameras_by_name = {name: _summarize_camera_rows(rows) for name, rows in by_name.items()}

        obs_rows = conn.execute(
            f"""
            SELECT source, tick_index, observed_at, event_time, available, alert_state, fetch_ms
            FROM lag_observations
            {cam_filter}
            ORDER BY tick_index ASC, id ASC
            """,
            params,
        ).fetchall()

        sources: Dict[str, dict] = {}
        for src, tick_idx, obs_at, event_ts, avail, state, fetch_ms in obs_rows:
            entry = sources.setdefault(
                src,
                {
                    "samples": 0,
                    "available_samples": 0,
                    "fetch_ms_values": [],
                    "first_alert_tick": None,
                    "first_alert_time": None,
                },
            )
            entry["samples"] += 1
            if avail:
                entry["available_samples"] += 1
            if fetch_ms is not None:
                entry["fetch_ms_values"].append(float(fetch_ms))
            if state == "ALERT" and entry["first_alert_tick"] is None:
                entry["first_alert_tick"] = tick_idx
                entry["first_alert_time"] = event_ts or obs_at

        google_alert_epoch = _parse_iso_epoch(
            sources.get("google_routes", {}).get("first_alert_time")
        )
        source_summary = {}
        for src, entry in sources.items():
            src_epoch = _parse_iso_epoch(entry["first_alert_time"])
            lead_vs_google = (
                round(google_alert_epoch - src_epoch, 2)
                if (google_alert_epoch is not None and src_epoch is not None and src != "google_routes")
                else None
            )
            vals = entry["fetch_ms_values"]
            source_summary[src] = {
                "samples": entry["samples"],
                "available_samples": entry["available_samples"],
                "avg_fetch_ms": round(float(statistics.mean(vals)), 2) if vals else None,
                "first_alert_tick": entry["first_alert_tick"],
                "first_alert_time": entry["first_alert_time"],
                "lead_seconds_vs_google": lead_vs_google,
            }

        return {
            "corridor_id": corridor_id,
            "camera": camera_summary,
            "cameras_by_name": cameras_by_name,
            "sources": source_summary,
        }
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-rate corridor lag benchmark against Google Routes."
    )
    parser.add_argument("--coords", type=str, help="Two [lat, lon] points as JSON: '[[lat1,lon1],[lat2,lon2]]'")
    parser.add_argument("--corridor-id", type=str, default=None, help="Label for this corridor in SQLite.")
    parser.add_argument("--camera-interval", type=float, default=5.0, help="Base seconds between camera polls.")
    parser.add_argument("--tomtom-interval", type=float, default=15.0, help="Seconds between TomTom Flow polls.")
    parser.add_argument("--google-interval", type=float, default=60.0, help="Steady-state seconds between Google polls.")
    parser.add_argument("--google-escalation-interval", type=float, default=15.0, help="Escalated Google poll seconds on ALERT.")
    parser.add_argument("--iterations", type=int, default=None, help="Optional max TomTom cycles (default runs --duration).")
    parser.add_argument("--duration", type=float, default=180.0, help="Total benchmark seconds when --iterations is omitted.")
    parser.add_argument("--phase-lock", action="store_true", help="Anchor camera polls to server publish cadence.")
    parser.add_argument("--summarize-only", action="store_true", help="Print summary from existing DB rows.")
    parser.add_argument("--db", type=str, default=DEFAULT_DB_PATH, help="SQLite DB path.")

    args = parser.parse_args()
    if args.summarize_only:
        init_db(db_path=args.db)
        print(json.dumps(summarize_lag_benchmark(db_path=args.db, corridor_id=args.corridor_id), indent=2))
    else:
        if not args.coords:
            parser.error("--coords is required unless --summarize-only is specified.")
        pts = _validate_points(json.loads(args.coords))
        if len(pts) != 2:
            parser.error("--coords for benchmark_lag.py must contain exactly two [lat, lon] points.")
        summary = run_lag_benchmark(
            start=Coords(pts[0][0], pts[0][1]),
            end=Coords(pts[1][0], pts[1][1]),
            corridor_id=args.corridor_id,
            camera_interval=args.camera_interval,
            tomtom_interval=args.tomtom_interval,
            google_steady_interval=args.google_interval,
            google_escalation_interval=args.google_escalation_interval,
            iterations=args.iterations,
            duration_seconds=None if args.iterations is not None else args.duration,
            db_path=args.db,
            phase_lock=args.phase_lock,
        )
        print(json.dumps(summary, indent=2))
