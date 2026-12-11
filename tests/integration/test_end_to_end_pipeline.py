from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
from fastapi.testclient import TestClient
import numpy as np

from adapters.sources import DatasetRecorder, ReplaySource
from app.pipeline import BeltSensePipeline
from app.server import create_app
from calibration.geometry import CalibrationModel
from core.config import (
    AnalyticsConfig,
    ConveyorConfig,
    CountingLineConfig,
    InstallationProfile,
    LaneConfig,
    MotionEstimatorConfig,
    PerceptionConfig,
    RuntimeConfig,
    TrackingConfig,
)
from core.types import BehaviorState, FramePacket


@dataclass
class _SimObject:
    obj_id: int
    x: float
    y: float
    vx: float
    shape: str  # "circle", "rect", "poly"
    size: tuple[float, float]
    color: tuple[int, int, int]
    yaw: float = 0.0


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
    return CalibrationModel((w, h), K, dist, R, t, roi_px, calibration_version="sim-oblique-v1")


def _draw_sim_object(img: np.ndarray, cal: CalibrationModel, obj: _SimObject) -> None:
    if obj.shape == "circle":
        ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        r = obj.size[0] * 0.5
        pts_c = np.column_stack([obj.x + r * np.cos(ang), obj.y + r * np.sin(ang)])
    elif obj.shape == "poly":
        l, w = obj.size[0] * 0.5, obj.size[1] * 0.5
        pts_c = np.array(
            [
                [obj.x - l, obj.y - w * 0.7],
                [obj.x + l * 0.8, obj.y - w],
                [obj.x + l, obj.y + w * 0.6],
                [obj.x - l * 0.6, obj.y + w],
            ]
        )
    else:
        l, w = obj.size[0] * 0.5, obj.size[1] * 0.5
        c, s = np.cos(obj.yaw), np.sin(obj.yaw)
        local = np.array([[-l, -w], [l, -w], [l, w], [-l, w]])
        rot = np.array([[c, -s], [s, c]])
        pts_c = (rot @ local.T).T + np.array([obj.x, obj.y])

    pts_px = np.round(cal.project_conveyor_to_pixel(pts_c)).astype(np.int32)
    cv2.fillPoly(img, [pts_px], obj.color)
    cv2.polylines(img, [pts_px], True, (25, 25, 25), 1)


def test_end_to_end_pipeline_replay_and_api(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    cal = _oblique_cal()
    w, h = cal.image_size
    tex_mpp = 0.001
    belt_tex_gray = cv2.GaussianBlur(rng.integers(45, 130, size=(700, 3200), dtype=np.uint8), (3, 3), 0.7)
    belt_tex_bgr = cv2.cvtColor(belt_tex_gray, cv2.COLOR_GRAY2BGR)
    bg_tex = cv2.cvtColor(
        cv2.GaussianBlur(rng.integers(30, 180, size=(h, w), dtype=np.uint8), (3, 3), 0.7),
        cv2.COLOR_GRAY2BGR,
    )
    belt_mask = cal.build_belt_mask((h, w))
    H_c_to_px = cal.belt_plane_homography_c_to_px()

    dataset_dir = tmp_path / "sim_dataset"
    rec = DatasetRecorder(dataset_dir)
    rec.open()

    dt = 1.0 / 30.0
    belt_speed = 0.50
    belt_shift = 0.0
    objs = [
        _SimObject(1, 0.14, 0.08, 0.50, "circle", (0.09, 0.09), (210, 175, 50)),
        _SimObject(2, 0.12, -0.10, 0.50, "poly", (0.12, 0.09), (55, 135, 230)),
        _SimObject(3, 0.42, 0.00, 0.00, "rect", (0.10, 0.08), (185, 80, 180), yaw=0.35),  # stalled!
    ]

    for k in range(48):
        if k >= 5:
            belt_shift += belt_speed * dt
            for o in objs:
                o.x += o.vx * dt
        A_tex_to_c = np.array(
            [[tex_mpp, 0.0, -0.5 + belt_shift], [0.0, -tex_mpp, 0.35], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        warped = cv2.warpPerspective(belt_tex_bgr, H_c_to_px @ A_tex_to_c, (w, h))
        frame = bg_tex.copy()
        frame[belt_mask > 0] = warped[belt_mask > 0]
        if k >= 5:
            for o in objs:
                if 0.05 <= o.x <= 0.92:
                    _draw_sim_object(frame, cal, o)
        # Mild 1px camera shake
        sx = 1.0 * np.sin(k * 0.5)
        sy = 0.8 * np.cos(k * 0.4)
        frame = cv2.warpAffine(frame, np.float32([[1, 0, sx], [0, 1, sy]]), (w, h), borderMode=cv2.BORDER_REFLECT)
        pkt = FramePacket(frame_id=k + 1, timestamp_ns=int((k + 1) * dt * 1e9), image=frame)
        rec.write(pkt)
    rec.close()

    profile = InstallationProfile(
        profile_name="e2e_test",
        conveyor=ConveyorConfig(
            lanes=[LaneConfig(lane_id="main", y_min_m=-0.25, y_max_m=0.25)],
            counting_lines=[
                CountingLineConfig(
                    line_id="gate_mid",
                    lane_id="main",
                    p1_c=(0.55, -0.25),
                    p2_c=(0.55, 0.25),
                    permitted_direction="positive_x",
                )
            ],
        ),
        motion=MotionEstimatorConfig(method="hybrid_consensus", temporal_ema_alpha=0.6),
        perception=PerceptionConfig(method="hybrid_classical", shadow_suppression=True),
        tracking=TrackingConfig(min_hits_confirm=3),
        analytics=AnalyticsConfig(persistence_frames=4),
        runtime=RuntimeConfig(audit_log_path=str(tmp_path / "audit.jsonl")),
    )

    pipeline = BeltSensePipeline(profile, calibration=cal)
    replayer = ReplaySource(dataset_dir, realtime_throttle=False)
    replayer.open()

    snaps = []
    while True:
        pkt = replayer.read()
        if pkt is None:
            break
        snaps.append(pipeline.process_frame(pkt, render_ui_frame=True))
    replayer.close()

    final = snaps[-1]
    # Objects 1 & 2 crossed x=0.55 moving at 0.50 m/s; object 3 stalled at x=0.42
    assert final.total_counts_by_line["gate_mid"] == 2
    assert abs(final.belt_motion.speed_mps - 0.50) < 0.06
    assert any(
        b.behavior == BehaviorState.STALLED for s in snaps for b in s.behavior_events
    )
    assert (tmp_path / "audit.jsonl").exists()

    # FastAPI endpoints verification
    app = create_app(pipeline, auto_start_pipeline=False)
    client = TestClient(app)
    assert client.get("/").status_code == 200
    tel = client.get("/api/telemetry").json()
    assert tel["counts"]["by_line"]["gate_mid"] == 2
    corr = client.post(
        "/api/counts/correct",
        json={"line_id": "gate_mid", "lane_id": "main", "delta": 1, "reason": "manual audit check"},
    )
    assert corr.status_code == 200
    assert corr.json()["counts_by_line"]["gate_mid"] == 3
    pipeline.stop()
