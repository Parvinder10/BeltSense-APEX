from __future__ import annotations

import cv2
import numpy as np

from calibration.geometry import CalibrationModel
from core.config import InstallationProfile
from core.types import (
    AnomalySeverity,
    BehaviorState,
    FrameTelemetrySnapshot,
    TrackLifecycle,
    ValidityStatus,
)


_STATUS_COLORS = {
    ValidityStatus.VALID: (60, 210, 90),
    ValidityStatus.LOW_CONFIDENCE: (40, 190, 255),
    ValidityStatus.UNKNOWN: (140, 140, 140),
    ValidityStatus.TRACK_AMBIGUOUS: (0, 165, 255),
    ValidityStatus.CAMERA_MOVED: (50, 50, 240),
    ValidityStatus.CALIBRATION_INVALID: (50, 50, 240),
    ValidityStatus.TRACK_LOST: (80, 120, 255),
}


def render_overlay(
    frame_bgr: np.ndarray,
    snap: FrameTelemetrySnapshot,
    cal: CalibrationModel,
    profile: InstallationProfile,
    mode: str = "engineer",
) -> np.ndarray:
    """Render readable industrial visual overlay (operator or engineer mode)."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    # 1. Conveyor ROI outline
    roi_pts = np.round(cal.belt_roi_px).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(vis, [roi_pts], True, (180, 180, 60), 1 if mode == "operator" else 2)

    # 2. Counting lines projected into image
    for line in profile.conveyor.counting_lines:
        pts_px = cal.project_conveyor_to_pixel(np.array([line.p1_c, line.p2_c]))
        p1 = tuple(np.round(pts_px[0]).astype(int))
        p2 = tuple(np.round(pts_px[1]).astype(int))
        cv2.line(vis, p1, p2, (0, 230, 255), 2)
        cnt = snap.total_counts_by_line.get(line.line_id, 0)
        mid = ((p1[0] + p2[0]) // 2, max(20, min(p1[1], p2[1]) - 8))
        cv2.putText(
            vis,
            f"{line.line_id}: {cnt}",
            mid,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 230, 255),
            2,
            cv2.LINE_AA,
        )

    # 3. Engineer-only motion vectors & static ROI hints
    if mode == "engineer":
        for x0, y0, x1, y1 in snap.belt_motion.flow_vectors_px:
            p0 = (int(round(x0)), int(round(y0)))
            p1 = (int(round(x0 + (x1 - x0) * 3.0)), int(round(y0 + (y1 - y0) * 3.0)))
            cv2.arrowedLine(vis, p0, p1, (255, 210, 40), 1, tipLength=0.35)

    # 4. Tracked objects & trajectories
    for trk in snap.tracks:
        if trk.lifecycle == TrackLifecycle.TENTATIVE and mode == "operator":
            continue
        bx, by, bw, bh = trk.last_bbox_px
        col = _STATUS_COLORS.get(trk.validity, (200, 200, 200))
        if trk.behavior_state != BehaviorState.NORMAL:
            col = (40, 70, 250)

        if bw > 0 and bh > 0:
            cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), col, 2)

        # Trajectory trail projected back from F_C
        if mode == "engineer" and len(trk.trajectory_c) >= 2:
            trail_c = np.array([[p[1], p[2]] for p in trk.trajectory_c[-20:]], dtype=np.float64)
            trail_px = np.round(cal.project_conveyor_to_pixel(trail_c)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [trail_px], False, col, 1, cv2.LINE_AA)

        # Label
        rel_txt = f" | rel {trk.relative_speed_mps:.2f}" if (mode == "engineer" and trk.relative_speed_mps is not None) else ""
        beh_txt = f" [{trk.behavior_state.value}]" if trk.behavior_state != BehaviorState.NORMAL else ""
        amb_txt = f" AMBIG{trk.ambiguous_group_ids}" if trk.lifecycle == TrackLifecycle.AMBIGUOUS else ""
        label = f"ID:{trk.track_id} {trk.speed_mps:.2f}m/s{rel_txt}{beh_txt}{amb_txt}"
        ty = max(18, by - 6)
        cv2.putText(vis, label, (bx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2, cv2.LINE_AA)

    # 5. Clean Top Telemetry Banner
    cv2.rectangle(vis, (0, 0), (w, 54), (18, 22, 28), -1)
    overall_col = _STATUS_COLORS.get(snap.diagnostics.overall_status, (220, 220, 220))
    belt_str = (
        f"{snap.belt_motion.speed_mps:.3f} m/s ({snap.belt_motion.validity.value})"
        if snap.belt_motion.validity != ValidityStatus.UNKNOWN
        else "UNKNOWN"
    )
    total_cnt = sum(snap.total_counts_by_line.values())
    hdr = f"BELT: {belt_str}  |  COUNT: {total_cnt}  |  OPM: {snap.throughput_opm:.1f}  |  STATUS: {snap.diagnostics.overall_status.value}"
    cv2.putText(vis, hdr, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, overall_col, 2, cv2.LINE_AA)

    if mode == "engineer":
        sub = (
            f"FPS:{snap.diagnostics.fps:.1f} | Lat:{snap.diagnostics.latency_ms:.1f}ms | "
            f"CamShift:{snap.camera_motion.cumulative_shift_px:.1f}px | "
            f"Obs:{snap.belt_motion.observability_score:.2f} | "
            f"Tracks:{len(snap.tracks)} | Mode:{snap.belt_motion.method}"
        )
    else:
        alerts = [b for b in snap.behavior_events if b.severity == AnomalySeverity.MEASURED]
        sub = f"Active Alerts: {len(alerts)} | System Health: {snap.diagnostics.overall_status.value}"
    cv2.putText(vis, sub, (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (205, 215, 225), 1, cv2.LINE_AA)
    return vis
