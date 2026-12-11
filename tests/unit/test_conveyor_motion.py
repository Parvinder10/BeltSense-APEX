from __future__ import annotations

import cv2
import numpy as np

from calibration.geometry import CalibrationModel
from core.config import ConveyorConfig, MotionEstimatorConfig
from core.types import ConveyorType, ValidityStatus
from motion.camera_compensation import CameraMotionCompensator
from motion.conveyor_estimator import MarkerlessConveyorEstimator
from motion.conveyor_models import MechanismAwareConveyorEstimator


def _oblique_cal(w: int = 640, h: int = 360) -> CalibrationModel:
    K = np.array([[520.0, 0.0, w * 0.5], [0.0, 520.0, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)
    cam_pos = np.array([-0.35, 0.0, 0.85], dtype=np.float64)
    target = np.array([0.45, 0.0, 0.0], dtype=np.float64)
    z_cam = (target - cam_pos)
    z_cam /= np.linalg.norm(z_cam)
    x_cam = np.cross(z_cam, np.array([0.0, 0.0, 1.0]))
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    R = np.vstack([x_cam, y_cam, z_cam])
    t = -R @ cam_pos.reshape(3, 1)

    roi_c = np.array([[0.05, 0.22], [0.90, 0.22], [0.90, -0.22], [0.05, -0.22]], dtype=np.float64)
    tmp = CalibrationModel((w, h), K, dist, R, t, np.zeros((4, 2), dtype=np.float32))
    roi_px = tmp.project_conveyor_to_pixel(roi_c).astype(np.float32)
    return CalibrationModel((w, h), K, dist, R, t, roi_px)


def _render_textured_belt_frame(
    cal: CalibrationModel, belt_tex: np.ndarray, tex_origin_x: float, tex_mpp: float,
    belt_shift_m: float, bg_tex: np.ndarray | None = None
) -> np.ndarray:
    """Render an oblique camera view of a moving metric belt texture using exact BEV homography."""
    w, h = cal.image_size
    # Map belt world coords -> texture pixel coords
    # tex_x = (X_C - belt_shift_m - tex_origin_x) / tex_mpp, tex_y = (0.30 - Y_C) / tex_mpp
    H_c_to_px = cal.belt_plane_homography_c_to_px()
    A_tex_to_c = np.array(
        [
            [tex_mpp, 0.0, tex_origin_x + belt_shift_m],
            [0.0, -tex_mpp, 0.30],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    H_tex_to_img = H_c_to_px @ A_tex_to_c
    warped_belt = cv2.warpPerspective(belt_tex, H_tex_to_img, (w, h), flags=cv2.INTER_LINEAR)
    belt_mask = cal.build_belt_mask((h, w))
    if bg_tex is None:
        out = np.full((h, w), 60, dtype=np.uint8)
    else:
        out = bg_tex.copy()
    out[belt_mask > 0] = warped_belt[belt_mask > 0]
    return out


def test_oblique_belt_speed_with_object_mask_and_hybrid_consensus() -> None:
    rng = np.random.default_rng(7)
    cal = _oblique_cal()
    tex_mpp = 0.001  # 1 mm/px belt texture
    belt_tex = rng.integers(40, 210, size=(600, 3000), dtype=np.uint8)
    belt_tex = cv2.GaussianBlur(belt_tex, (3, 3), 0.7)

    dt_s = 1.0 / 30.0
    true_speed = 0.60  # m/s along +X_C

    cfg_motion = MotionEstimatorConfig(method="hybrid_consensus", temporal_ema_alpha=0.8)
    cfg_conv = ConveyorConfig()
    est_engine = MarkerlessConveyorEstimator(cal, cfg_motion, cfg_conv)

    belt_mask = cal.build_belt_mask((360, 640))
    # Simulate a stationary / stalled object sitting right in middle of belt ROI
    obj_mask = np.zeros((360, 640), dtype=np.uint8)
    obj_pts_px = cal.project_conveyor_to_pixel(
        np.array([[0.35, 0.08], [0.55, 0.08], [0.55, -0.08], [0.35, -0.08]])
    )
    cv2.fillPoly(obj_mask, [np.round(obj_pts_px).astype(np.int32)], 255)

    last_est = None
    for k in range(6):
        shift_m = k * true_speed * dt_s
        frame = _render_textured_belt_frame(cal, belt_tex, -0.5, tex_mpp, shift_m)
        # Paint stationary object over the belt so naive unmasked flow would be corrupted
        frame[obj_mask > 0] = 220
        last_est = est_engine.estimate(frame, dt_s, belt_mask, obj_mask)

    assert last_est is not None
    assert last_est.validity == ValidityStatus.VALID
    assert abs(last_est.speed_mps - true_speed) < 0.035
    assert last_est.velocity_mps[0] > 0.55
    assert abs(last_est.velocity_mps[1]) < 0.04
    assert last_est.estimator_agreement > 0.75


def test_featureless_belt_reports_unknown() -> None:
    cal = _oblique_cal()
    cfg_motion = MotionEstimatorConfig(method="hybrid_consensus")
    est_engine = MarkerlessConveyorEstimator(cal, cfg_motion, ConveyorConfig())

    blank = np.full((360, 640), 120, dtype=np.uint8)
    belt_mask = cal.build_belt_mask((360, 640))
    obj_mask = np.zeros_like(belt_mask)
    _ = est_engine.estimate(blank, 1.0 / 30.0, belt_mask, obj_mask)
    res = est_engine.estimate(blank, 1.0 / 30.0, belt_mask, obj_mask)
    assert res.validity == ValidityStatus.UNKNOWN
    assert res.speed_mps == 0.0
    assert res.confidence == 0.0


def test_camera_vibration_compensation_preserves_belt_speed() -> None:
    rng = np.random.default_rng(19)
    cal = _oblique_cal()
    tex_mpp = 0.001
    belt_tex = cv2.GaussianBlur(rng.integers(30, 220, size=(600, 3000), dtype=np.uint8), (3, 3), 0.7)
    bg_tex = cv2.GaussianBlur(rng.integers(20, 200, size=(360, 640), dtype=np.uint8), (3, 3), 0.7)

    belt_mask = cal.build_belt_mask((360, 640))
    static_mask = cal.build_static_bg_mask((360, 640), belt_dilate_px=15)
    obj_mask = np.zeros_like(belt_mask)

    comp = CameraMotionCompensator(recalibration_shift_px=20.0)
    est_engine = MarkerlessConveyorEstimator(
        cal, MotionEstimatorConfig(method="multi_region_lk", temporal_ema_alpha=0.8), ConveyorConfig()
    )

    dt_s = 1.0 / 30.0
    true_speed = 0.45
    shifts_px = [(0.0, 0.0), (2.5, -1.5), (-2.0, 2.0), (1.5, 1.0), (0.0, -1.0)]
    last_est = None
    for k, (sx, sy) in enumerate(shifts_px):
        raw = _render_textured_belt_frame(cal, belt_tex, -0.5, tex_mpp, k * true_speed * dt_s, bg_tex)
        M = np.float32([[1, 0, sx], [0, 1, sy]])
        shaken = cv2.warpAffine(raw, M, (640, 360), borderMode=cv2.BORDER_REFLECT)
        cam_est = comp.estimate(shaken, static_mask)
        last_est = est_engine.estimate(shaken, dt_s, belt_mask, obj_mask, camera_motion=cam_est)

    assert last_est is not None
    assert last_est.validity == ValidityStatus.VALID
    assert abs(last_est.speed_mps - true_speed) < 0.05


def test_passive_roller_reports_unknown_without_roller_rois() -> None:
    cal = _oblique_cal()
    conv_cfg = ConveyorConfig(conveyor_type=ConveyorType.ROLLER)
    mech = MechanismAwareConveyorEstimator(cal, MotionEstimatorConfig(), conv_cfg)
    blank = np.full((360, 640), 120, dtype=np.uint8)
    mask = cal.build_belt_mask((360, 640))
    res = mech.estimate(blank, 1.0 / 30.0, mask, np.zeros_like(mask))
    assert res.validity == ValidityStatus.UNKNOWN
    assert res.method == "gravity_roller_passive"
