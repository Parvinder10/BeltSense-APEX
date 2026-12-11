from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from calibration.charuco import (
    calibrate_extrinsics_from_board,
    calibrate_intrinsics_from_images,
    generate_charuco_board,
)
from calibration.geometry import CalibrationModel
from core.config import InstallationProfile, load_profile, save_profile
from core.types import ValidityStatus
from motion.camera_compensation import CameraMotionCompensator


def _make_oblique_calibration() -> CalibrationModel:
    # Camera mounted behind and above belt looking downstream toward [0.50, 0.0, 0.0]
    w, h = 1280, 720
    K = np.array([[950.0, 0.0, 640.0], [0.0, 950.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([-0.12, 0.04, 0.001, -0.001, 0.0], dtype=np.float64)

    cam_pos = np.array([-0.45, 0.0, 1.05], dtype=np.float64)
    target = np.array([0.50, 0.0, 0.0], dtype=np.float64)
    z_cam = target - cam_pos
    z_cam /= np.linalg.norm(z_cam)
    # Choose +Y_C (left across belt) -> -X_cam (image right is -Y_C)
    x_cam = np.cross(z_cam, np.array([0.0, 0.0, 1.0]))
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    # Rows of R_cam_c are camera axes expressed in F_C
    R = np.vstack([x_cam, y_cam, z_cam])
    t = -R @ cam_pos.reshape(3, 1)

    roi_c = np.array([[0.0, 0.25], [1.0, 0.25], [1.0, -0.25], [0.0, -0.25]], dtype=np.float64)
    tmp = CalibrationModel((w, h), K, dist, R, t, np.zeros((4, 2), dtype=np.float32))
    roi_px = tmp.project_conveyor_to_pixel(roi_c).astype(np.float32)
    return CalibrationModel((w, h), K, dist, R, t, roi_px)


def test_oblique_projection_round_trip_and_parallax() -> None:
    cal = _make_oblique_calibration()
    pts_c = np.array([[0.10, -0.15], [0.45, 0.0], [0.85, 0.18], [0.60, -0.08]], dtype=np.float64)
    pts_px = cal.project_conveyor_to_pixel(pts_c)
    rec_c, valid = cal.pixel_to_conveyor(pts_px, plane_z_m=0.0)
    assert np.all(valid)
    assert np.max(np.linalg.norm(rec_c - pts_c, axis=1)) < 1e-4

    # Verify GSD is spatially non-uniform across oblique view (near < far)
    gsd = cal.local_gsd_m_per_px(pts_px)
    assert np.all(np.isfinite(gsd))
    assert gsd[0] < gsd[2]  # closer point has finer GSD than distant point

    # Verify height parallax physics: point at Z=0.12m projects further when intersected at Z=0
    elev_pt = np.array([[0.50, 0.0, 0.12]], dtype=np.float64)
    elev_px = cal.project_conveyor_to_pixel(elev_pt)
    ground_proj, _ = cal.pixel_to_conveyor(elev_px, plane_z_m=0.0)
    exact_elev, _ = cal.pixel_to_conveyor(elev_px, plane_z_m=0.12)
    assert ground_proj[0, 0] > 0.50  # shifted away from camera along +X_C
    assert np.linalg.norm(exact_elev[0] - elev_pt[0, :2]) < 1e-4


def test_planar_correspondence_and_yaml_round_trip(tmp_path: Path) -> None:
    cal = _make_oblique_calibration()
    pts_c = np.array([[0.1, 0.2], [0.9, 0.2], [0.9, -0.2], [0.1, -0.2], [0.5, 0.0]])
    pts_px = cal.project_conveyor_to_pixel(pts_c)

    solved = CalibrationModel.from_planar_correspondences(
        image_size=cal.image_size,
        pts_px=pts_px,
        pts_c_xy=pts_c,
        belt_roi_px=cal.belt_roi_px,
        K=cal.K,
        dist_coeffs=cal.dist_coeffs,
    )
    assert solved.reprojection_rmse_px < 0.2
    assert solved.plane_rmse_m < 1e-3

    out_path = tmp_path / "calib.yaml"
    solved.save(out_path)
    loaded = CalibrationModel.load(out_path)
    assert np.allclose(loaded.K, solved.K)
    assert np.allclose(loaded.R_cam_c, solved.R_cam_c)
    assert np.allclose(loaded.t_cam_c, solved.t_cam_c)


def test_charuco_synthetic_calibration() -> None:
    _, board_img = generate_charuco_board(squares_x=7, squares_y=5, img_size=(700, 500))
    # Render board in 5 synthetic 3D poses with a known pinhole camera
    w, h = 960, 720
    K_true = np.array([[820.0, 0.0, 480.0], [0.0, 820.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_true = np.zeros(5, dtype=np.float64)

    # Physical board size is 7*0.04 = 0.28 m by 5*0.04 = 0.20 m
    src_quad = np.array([[0, 0], [700, 0], [700, 500], [0, 500]], dtype=np.float32)
    board_3d_corners = np.array(
        [[0.0, 0.0, 0.0], [0.28, 0.0, 0.0], [0.28, 0.20, 0.0], [0.0, 0.20, 0.0]],
        dtype=np.float64,
    )
    poses = [
        (np.array([0.05, 0.05, 0.02]), np.array([-0.14, -0.10, 0.65])),
        (np.array([0.35, -0.10, 0.15]), np.array([-0.12, -0.08, 0.72])),
        (np.array([-0.30, 0.20, -0.12]), np.array([-0.15, -0.11, 0.68])),
        (np.array([0.20, 0.30, 0.25]), np.array([-0.10, -0.09, 0.75])),
        (np.array([-0.15, -0.25, -0.20]), np.array([-0.16, -0.07, 0.70])),
    ]
    views = []
    for rvec, tvec in poses:
        dst_quad, _ = cv2.projectPoints(board_3d_corners, rvec, tvec, K_true, dist_true)
        H = cv2.getPerspectiveTransform(src_quad, dst_quad.reshape(4, 2).astype(np.float32))
        warped = cv2.warpPerspective(board_img, H, (w, h), borderValue=180)
        views.append(warped)

    K_est, dist_est, rmse, img_size = calibrate_intrinsics_from_images(views)
    assert img_size == (w, h)
    assert rmse < 1.0

    # Now solve extrinsics from an oblique board view lying on Z_C = 0
    roi = np.array([[100, 100], [860, 100], [860, 620], [100, 620]], dtype=np.float32)
    ext_model = calibrate_extrinsics_from_board(views[1], K_est, dist_est, roi)
    assert ext_model.reprojection_rmse_px < 1.0
    assert ext_model.plane_rmse_m < 0.005


def test_camera_motion_compensator_jitter_vs_bump() -> None:
    rng = np.random.default_rng(42)
    h, w = 360, 640
    # Rich textured exterior + blank center belt ROI
    base = rng.integers(30, 220, size=(h, w), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (3, 3), 0.7)
    belt_mask = np.zeros((h, w), dtype=np.uint8)
    belt_mask[90:270, 60:580] = 255
    static_mask = cv2.bitwise_not(cv2.dilate(belt_mask, np.ones((25, 25), np.uint8)))

    comp = CameraMotionCompensator(recalibration_shift_px=12.0)
    e0 = comp.estimate(base, static_mask)
    assert e0.status == ValidityStatus.VALID

    # Small 2 px camera vibration
    M_jitter = np.float32([[1, 0, 2.0], [0, 1, -1.5]])
    f_jitter = cv2.warpAffine(base, M_jitter, (w, h), borderMode=cv2.BORDER_REFLECT)
    e1 = comp.estimate(f_jitter, static_mask)
    assert e1.is_compensated
    assert abs(e1.dx_px - 2.0) < 0.5
    assert abs(e1.dy_px - (-1.5)) < 0.5
    assert e1.status == ValidityStatus.VALID

    # Sudden 25 px camera bump persisted over 2 frames -> CAMERA_MOVED
    M_bump = np.float32([[1, 0, 25.0], [0, 1, 10.0]])
    f_bump = cv2.warpAffine(base, M_bump, (w, h), borderMode=cv2.BORDER_REFLECT)
    _ = comp.estimate(f_bump, static_mask)
    e3 = comp.estimate(f_bump, static_mask)
    assert e3.status == ValidityStatus.CAMERA_MOVED
    assert e3.cumulative_shift_px >= 12.0


def test_profile_yaml_roundtrip(tmp_path: Path) -> None:
    prof = InstallationProfile(profile_name="test_site")
    p = tmp_path / "site.yaml"
    save_profile(prof, p)
    loaded = load_profile(p)
    assert loaded.profile_name == "test_site"
    assert loaded.conveyor.conveyor_type == prof.conveyor.conveyor_type
