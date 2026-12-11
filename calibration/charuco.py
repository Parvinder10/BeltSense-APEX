from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from calibration.geometry import CalibrationModel


def generate_charuco_board(
    squares_x: int = 7,
    squares_y: int = 5,
    square_length_m: float = 0.04,
    marker_length_m: float = 0.028,
    dictionary_id: int = cv2.aruco.DICT_4X4_50,
    output_path: str | Path | None = None,
    img_size: tuple[int, int] = (1400, 1000),
) -> tuple[cv2.aruco.CharucoBoard, np.ndarray]:
    """Generate a printable ChArUco calibration board image."""
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    board = cv2.aruco.CharucoBoard(
        (squares_x, squares_y), square_length_m, marker_length_m, dictionary
    )
    img = board.generateImage(img_size, marginSize=40, borderBits=1)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), img)
    return board, img


def calibrate_intrinsics_from_images(
    images: list[np.ndarray],
    squares_x: int = 7,
    squares_y: int = 5,
    square_length_m: float = 0.04,
    marker_length_m: float = 0.028,
    dictionary_id: int = cv2.aruco.DICT_4X4_50,
) -> tuple[np.ndarray, np.ndarray, float, tuple[int, int]]:
    """Estimate pinhole intrinsics K and Brown-Conrady distortion from multi-pose images."""
    if not images:
        raise ValueError("At least 3 board images are required for intrinsic calibration.")

    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    board = cv2.aruco.CharucoBoard(
        (squares_x, squares_y), square_length_m, marker_length_m, dictionary
    )
    detector = cv2.aruco.CharucoDetector(board)

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    h, w = images[0].shape[:2]

    all_board_corners = board.getChessboardCorners()
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        charuco_corners, charuco_ids, _, _ = detector.detectBoard(gray)
        if charuco_ids is None or len(charuco_ids) < 6:
            continue
        ids_flat = charuco_ids.ravel()
        obj_pts = all_board_corners[ids_flat].astype(np.float32)
        obj_points.append(obj_pts)
        img_points.append(charuco_corners.reshape(-1, 2).astype(np.float32))

    if len(obj_points) < 3:
        raise RuntimeError(
            f"Only {len(obj_points)} valid ChArUco views detected; need >= 3 views with >= 6 corners."
        )

    rmse, K, dist, _, _ = cv2.calibrateCamera(
        obj_points, img_points, (w, h), None, None
    )
    return K, dist.ravel(), float(rmse), (w, h)


def calibrate_extrinsics_from_board(
    image: np.ndarray,
    K: np.ndarray,
    dist_coeffs: np.ndarray,
    belt_roi_px: np.ndarray,
    squares_x: int = 7,
    squares_y: int = 5,
    square_length_m: float = 0.04,
    marker_length_m: float = 0.028,
    dictionary_id: int = cv2.aruco.DICT_4X4_50,
    static_bg_rois_px: list[np.ndarray] | None = None,
    calibration_version: str = "charuco-se3-v1",
) -> CalibrationModel:
    """Solve camera-to-belt SE(3) pose from a ChArUco board resting flat on the belt."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]

    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    board = cv2.aruco.CharucoBoard(
        (squares_x, squares_y), square_length_m, marker_length_m, dictionary
    )
    detector = cv2.aruco.CharucoDetector(board)
    charuco_corners, charuco_ids, _, _ = detector.detectBoard(gray)

    if charuco_ids is None or len(charuco_ids) < 6:
        raise RuntimeError("Insufficient ChArUco corners detected on belt plane (need >= 6).")

    all_board_corners = board.getChessboardCorners()
    ids_flat = charuco_ids.ravel()
    pts_3d = all_board_corners[ids_flat].astype(np.float64)
    # Board lies on Z_C = 0; align board X with conveyor downstream X_C
    pts_3d[:, 2] = 0.0
    pts_px = charuco_corners.reshape(-1, 2).astype(np.float64)

    ok, rvec, tvec = cv2.solvePnP(pts_3d, pts_px, K, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("solvePnP failed for ChArUco extrinsics.")
    rvec, tvec = cv2.solvePnPRefineLM(pts_3d, pts_px, K, dist_coeffs, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)

    model = CalibrationModel(
        image_size=(w, h),
        K=K,
        dist_coeffs=dist_coeffs,
        R_cam_c=R,
        t_cam_c=tvec,
        belt_roi_px=belt_roi_px,
        static_bg_rois_px=static_bg_rois_px or [],
        calibration_version=calibration_version,
    )
    proj = model.project_conveyor_to_pixel(pts_3d)
    model.reprojection_rmse_px = float(np.sqrt(np.mean(np.sum((proj - pts_px) ** 2, axis=1))))
    rec_c, _ = model.pixel_to_conveyor(pts_px)
    model.plane_rmse_m = float(np.sqrt(np.mean(np.sum((rec_c - pts_3d[:, :2]) ** 2, axis=1))))
    return model
