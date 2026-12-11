from __future__ import annotations

from pathlib import Path
import time

import cv2
from fastapi.testclient import TestClient
import numpy as np

from adapters.sources import OpenCVCameraSource
from app.pipeline import BeltSensePipeline
from app.server import create_app
from calibration.geometry import CalibrationModel
from core.config import (
    CameraSourceConfig,
    ConveyorConfig,
    CountingLineConfig,
    InstallationProfile,
    LaneConfig,
    MotionEstimatorConfig,
    RuntimeConfig,
    TrackingConfig,
)
from core.types import FramePacket


def _oblique_cal(w: int = 640, h: int = 360) -> CalibrationModel:
    K = np.array([[520.0, 0.0, w * 0.5], [0.0, 520.0, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)
    cam_pos = np.array([-0.35, 0.0, 0.85], dtype=np.float64)
    target = np.array([0.50, 0.0, 0.0], dtype=np.float64)
    z_cam = target - cam_pos
    z_cam /= np.linalg.norm(z_cam)
    x_cam = np.cross(z_cam, np.array([0.0, 0.0, 1.0]))
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    R = np.vstack([x_cam, y_cam, z_cam])
    t = -R @ cam_pos.reshape(3, 1)
    roi_c = np.array([[0.05, 0.24], [0.95, 0.24], [0.95, -0.24], [0.05, -0.24]], dtype=np.float64)
    tmp = CalibrationModel((w, h), K, dist, R, t, np.zeros((4, 2), dtype=np.float32))
    roi_px = tmp.project_conveyor_to_pixel(roi_c).astype(np.float32)
    return CalibrationModel((w, h), K, dist, R, t, roi_px, calibration_version="test-scale-v1")


def test_calibration_scaled_invariance() -> None:
    cal = _oblique_cal(640, 360)
    cal_half = cal.scaled(0.5)
    assert cal_half.image_size == (320, 180)
    pts_c = np.array([[0.25, 0.10], [0.65, -0.12]], dtype=np.float64)
    px_full = cal.project_conveyor_to_pixel(pts_c)
    px_half = cal_half.project_conveyor_to_pixel(pts_c)
    assert np.max(np.linalg.norm(px_half - 0.5 * px_full, axis=1)) < 1e-4

    rec_c, ok = cal_half.pixel_to_conveyor(px_half)
    assert np.all(ok)
    assert np.max(np.linalg.norm(rec_c - pts_c, axis=1)) < 1e-4


def test_video_file_background_pipeline_websocket_and_scaling(tmp_path: Path) -> None:
    cal = _oblique_cal(640, 360)
    w, h = cal.image_size
    rng = np.random.default_rng(77)
    belt_bgr = cv2.cvtColor(
        cv2.GaussianBlur(rng.integers(45, 130, size=(700, 3500), dtype=np.uint8), (3, 3), 0.7),
        cv2.COLOR_GRAY2BGR,
    )
    bg_tex = cv2.cvtColor(
        cv2.GaussianBlur(rng.integers(30, 180, size=(h, w), dtype=np.uint8), (3, 3), 0.7),
        cv2.COLOR_GRAY2BGR,
    )
    belt_mask = cal.build_belt_mask((h, w))
    H_c_to_px = cal.belt_plane_homography_c_to_px()

    video_path = tmp_path / "conveyor_test.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (w, h))
    dt = 1.0 / 30.0
    belt_shift = 0.0
    obj_x = 0.14
    for k in range(40):
        if k >= 4:
            belt_shift += 0.50 * dt
            obj_x += 0.50 * dt
        A = np.array([[0.001, 0.0, -2.0 + belt_shift], [0.0, -0.001, 0.35], [0.0, 0.0, 1.0]])
        warped = cv2.warpPerspective(belt_bgr, H_c_to_px @ A, (w, h))
        frame = bg_tex.copy()
        frame[belt_mask > 0] = warped[belt_mask > 0]
        if k >= 4:
            pts = np.array([[obj_x - 0.05, -0.04], [obj_x + 0.05, -0.04], [obj_x + 0.05, 0.04], [obj_x - 0.05, 0.04]])
            cv2.fillPoly(frame, [np.round(cal.project_conveyor_to_pixel(pts)).astype(np.int32)], (210, 160, 40))
        writer.write(frame)
    writer.release()
    del belt_bgr, bg_tex

    # 1. Verify OpenCVCameraSource reads the video cleanly
    src = OpenCVCameraSource(CameraSourceConfig(kind="video", source=str(video_path), realtime_throttle=False))
    src.open()
    pkt1 = src.read()
    assert pkt1 is not None and pkt1.image.shape == (h, w, 3)
    src.close()

    # 2. Verify background thread execution + processing_scale=0.65 + WebSocket telemetry stream
    profile = InstallationProfile(
        profile_name="bg_ws_test",
        camera=CameraSourceConfig(kind="video", source=str(video_path), width=w, height=h, target_fps=20.0, realtime_throttle=True),
        conveyor=ConveyorConfig(
            lanes=[LaneConfig(lane_id="main", y_min_m=-0.25, y_max_m=0.25)],
            counting_lines=[CountingLineConfig(line_id="gate", lane_id="main", p1_c=(0.45, -0.25), p2_c=(0.45, 0.25))],
        ),
        motion=MotionEstimatorConfig(method="multi_region_lk"),
        tracking=TrackingConfig(min_hits_confirm=3),
        runtime=RuntimeConfig(processing_scale=0.65, drop_stale_frames=False, queue_maxsize=8, enable_ui=True),
    )
    pipe = BeltSensePipeline(profile, calibration=cal)
    app = create_app(pipe, auto_start_pipeline=True)

    with TestClient(app) as client:
        # Wait briefly for background threads to process frames
        deadline = time.monotonic() + 5.0
        snap = None
        while time.monotonic() < deadline:
            snap = pipe.get_latest_snapshot()
            if snap is not None and snap.frame_id >= 35:
                break
            time.sleep(0.05)

        assert snap is not None and snap.frame_id >= 30
        assert snap.total_counts_by_line["gate"] == 1

        with client.websocket_connect("/ws/telemetry") as ws:
            msg = ws.receive_json()
            assert "belt" in msg and "diagnostics" in msg
            assert msg["counts"]["by_line"]["gate"] == 1


def test_rolling_surface_flow_cue_vs_translation() -> None:
    cal = _oblique_cal(640, 360)
    w, h = cal.image_size
    rng = np.random.default_rng(5)
    belt_bgr = cv2.cvtColor(
        cv2.GaussianBlur(rng.integers(50, 90, size=(700, 3000), dtype=np.uint8), (3, 3), 0.7),
        cv2.COLOR_GRAY2BGR,
    )
    belt_mask = cal.build_belt_mask((h, w))
    H_c_to_px = cal.belt_plane_homography_c_to_px()

    prof = InstallationProfile(
        motion=MotionEstimatorConfig(method="multi_region_lk"),
        tracking=TrackingConfig(min_hits_confirm=2),
    )
    pipe = BeltSensePipeline(prof, calibration=cal)

    dt = 1.0 / 30.0
    # Warm up empty belt
    for k in range(5):
        A = np.array([[0.001, 0.0, -2.0], [0.0, -0.001, 0.35], [0.0, 0.0, 1.0]])
        f = cv2.warpPerspective(belt_bgr, H_c_to_px @ A, (w, h))
        pipe.process_frame(FramePacket(k + 1, int((k + 1) * dt * 1e9), f), render_ui_frame=False)

    # Render a cylinder translating at 0.30 m/s while its top surface markers roll backward relative to center
    last_snap = None
    for k in range(5, 14):
        t = (k - 5) * dt
        cx = 0.25 + 0.30 * t
        A = np.array([[0.001, 0.0, -2.0 + 0.30 * t], [0.0, -0.001, 0.35], [0.0, 0.0, 1.0]])
        f = cv2.warpPerspective(belt_bgr, H_c_to_px @ A, (w, h))
        # Draw rolling cylinder body (20 cm long)
        pts_c = np.array([[cx - 0.10, -0.06], [cx + 0.10, -0.06], [cx + 0.10, 0.06], [cx - 0.10, 0.06]])
        pts_px = np.round(cal.project_conveyor_to_pixel(pts_c)).astype(np.int32)
        cv2.fillPoly(f, [pts_px], (210, 170, 50))
        # Draw surface texture dots rolling backward on cylinder top at -0.35 m/s relative to cx (net -0.05 m/s)
        for dx0, dy0 in [(0.05, -0.025), (0.07, 0.0), (0.05, 0.025), (0.02, -0.015), (0.03, 0.02)]:
            mx = cx + dx0 - 0.35 * t
            if cx - 0.085 <= mx <= cx + 0.085:
                mp = np.round(cal.project_conveyor_to_pixel(np.array([[mx, dy0]]))).astype(np.int32)[0]
                cv2.circle(f, (int(mp[0]), int(mp[1])), 3, (20, 20, 20), -1)

        last_snap = pipe.process_frame(FramePacket(k + 1, int((k + 1) * dt * 1e9), f), render_ui_frame=False)

    assert last_snap is not None and len(last_snap.tracks) == 1
    trk = last_snap.tracks[0]
    assert trk.evidence.get("surface_roll_diff_mps") is not None
    assert trk.evidence.get("rolling_or_spinning_cue") is True
