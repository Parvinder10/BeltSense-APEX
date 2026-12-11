from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from core.config import CalibrationConfig


@dataclass
class CalibrationModel:
    """Full pinhole + distortion + SE(3) camera-to-conveyor geometric model.

    Conveyor frame F_C:
      +X_C: downstream belt direction
      +Y_C: cross-belt lateral direction
      +Z_C: upward surface normal (Z_C = 0 is the belt support plane)
    """

    image_size: tuple[int, int]  # (width, height)
    K: np.ndarray  # (3, 3) intrinsics
    dist_coeffs: np.ndarray  # (N,) Brown-Conrady distortion
    R_cam_c: np.ndarray  # (3, 3) rotation F_C -> F_cam
    t_cam_c: np.ndarray  # (3, 1) translation F_C -> F_cam
    belt_roi_px: np.ndarray  # (M, 2) polygon in pixels
    static_bg_rois_px: list[np.ndarray] = field(default_factory=list)
    calibration_version: str = "calibrated-v1"
    reprojection_rmse_px: float = 0.0
    plane_rmse_m: float = 0.0
    incline_deg: float = 0.0

    def __post_init__(self) -> None:
        self.K = np.asarray(self.K, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = np.asarray(self.dist_coeffs, dtype=np.float64).ravel()
        self.R_cam_c = np.asarray(self.R_cam_c, dtype=np.float64).reshape(3, 3)
        self.t_cam_c = np.asarray(self.t_cam_c, dtype=np.float64).reshape(3, 1)
        self.belt_roi_px = np.asarray(self.belt_roi_px, dtype=np.float32).reshape(-1, 2)
        self.static_bg_rois_px = [
            np.asarray(poly, dtype=np.float32).reshape(-1, 2) for poly in self.static_bg_rois_px
        ]
        # Precompute camera center in F_C: C_C = -R^T * t
        self._R_c_cam = self.R_cam_c.T
        self._cam_center_c = (-self._R_c_cam @ self.t_cam_c).ravel()
        self._K_inv = np.linalg.inv(self.K)

    @property
    def camera_center_c(self) -> np.ndarray:
        return self._cam_center_c.copy()

    def scaled(self, scale: float) -> "CalibrationModel":
        """Return a geometrically equivalent calibration for uniformly resized images."""
        if abs(scale - 1.0) < 1e-6:
            return self
        s = float(scale)
        K_s = self.K.copy()
        K_s[0, :] *= s
        K_s[1, :] *= s
        w_s = max(1, int(round(self.image_size[0] * s)))
        h_s = max(1, int(round(self.image_size[1] * s)))
        return CalibrationModel(
            image_size=(w_s, h_s),
            K=K_s,
            dist_coeffs=self.dist_coeffs.copy(),
            R_cam_c=self.R_cam_c.copy(),
            t_cam_c=self.t_cam_c.copy(),
            belt_roi_px=(self.belt_roi_px * s).astype(np.float32),
            static_bg_rois_px=[(p * s).astype(np.float32) for p in self.static_bg_rois_px],
            calibration_version=f"{self.calibration_version}@scale{s:.2f}",
            reprojection_rmse_px=self.reprojection_rmse_px * s,
            plane_rmse_m=self.plane_rmse_m,
            incline_deg=self.incline_deg,
        )

    def project_conveyor_to_pixel(self, pts_c: np.ndarray) -> np.ndarray:
        """Project 2D (N, 2) on Z_C=0 or 3D (N, 3) points in F_C to image pixels (N, 2)."""
        pts = np.asarray(pts_c, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        if pts.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float64)
        if pts.shape[1] == 2:
            pts_3d = np.column_stack([pts, np.zeros(len(pts), dtype=np.float64)])
        else:
            pts_3d = pts[:, :3]
        rvec, _ = cv2.Rodrigues(self.R_cam_c)
        img_pts, _ = cv2.projectPoints(pts_3d, rvec, self.t_cam_c, self.K, self.dist_coeffs)
        return img_pts.reshape(-1, 2)

    def pixel_to_conveyor(
        self, pts_px: np.ndarray, plane_z_m: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Intersect camera rays through pixels with plane Z_C = plane_z_m.

        Returns:
            pts_c: (N, 2) metric [X_C, Y_C] on plane Z_C = plane_z_m
            valid: (N,) boolean mask indicating positive forward intersection
        """
        pts = np.asarray(pts_px, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        n = pts.shape[0]
        if n == 0:
            return np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=bool)

        undist = cv2.undistortPoints(pts.reshape(-1, 1, 2), self.K, self.dist_coeffs)
        rays_cam = np.column_stack([undist.reshape(-1, 2), np.ones(n, dtype=np.float64)])  # (N, 3)
        rays_c = (self._R_c_cam @ rays_cam.T).T  # (N, 3)

        cz = float(self._cam_center_c[2])
        dz = rays_c[:, 2]
        denom_ok = np.abs(dz) > 1e-6
        lam = np.zeros(n, dtype=np.float64)
        lam[denom_ok] = (plane_z_m - cz) / dz[denom_ok]
        valid = denom_ok & (lam > 0.0)

        pts_3d = self._cam_center_c[None, :] + lam[:, None] * rays_c
        return pts_3d[:, :2], valid

    def local_gsd_m_per_px(self, pts_px: np.ndarray) -> np.ndarray:
        """Estimate metric Ground Sample Distance (m/px) at pixel locations."""
        pts = np.asarray(pts_px, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return np.empty((0,), dtype=np.float64)
        p0, ok0 = self.pixel_to_conveyor(pts)
        px_dx, okx = self.pixel_to_conveyor(pts + np.array([[1.0, 0.0]]))
        px_dy, oky = self.pixel_to_conveyor(pts + np.array([[0.0, 1.0]]))
        gsd_x = np.linalg.norm(px_dx - p0, axis=1)
        gsd_y = np.linalg.norm(px_dy - p0, axis=1)
        gsd = 0.5 * (gsd_x + gsd_y)
        gsd[~(ok0 & okx & oky)] = np.nan
        return gsd

    def belt_plane_homography_c_to_px(self) -> np.ndarray:
        """Return 3x3 pinhole homography H mapping [X_C, Y_C, 1]^T -> undistorted pixel."""
        rt = np.column_stack([self.R_cam_c[:, 0], self.R_cam_c[:, 1], self.t_cam_c[:, 0]])
        return self.K @ rt

    def build_birdseye_warp(
        self,
        x_range_m: tuple[float, float] | None = None,
        y_range_m: tuple[float, float] | None = None,
        meters_per_px: float | None = None,
    ) -> tuple[np.ndarray, tuple[int, int], tuple[float, float], float]:
        """Compute an affine/homography warp mapping image -> metric top-down rectified F_C patch."""
        roi_c, valid = self.pixel_to_conveyor(self.belt_roi_px)
        if not np.all(valid) or len(roi_c) < 3:
            raise ValueError("Belt ROI pixels do not project cleanly onto Z_C=0 plane.")

        if x_range_m is None:
            x_range_m = (float(np.min(roi_c[:, 0])), float(np.max(roi_c[:, 0])))
        if y_range_m is None:
            y_range_m = (float(np.min(roi_c[:, 1])), float(np.max(roi_c[:, 1])))

        if meters_per_px is None:
            center_px = np.mean(self.belt_roi_px, axis=0, keepdims=True)
            gsd = float(np.nanmedian(self.local_gsd_m_per_px(center_px)))
            meters_per_px = max(gsd, 1e-4)

        w_out = int(np.clip(round((x_range_m[1] - x_range_m[0]) / meters_per_px), 64, 1600))
        h_out = int(np.clip(round((y_range_m[1] - y_range_m[0]) / meters_per_px), 64, 1200))

        # World corners in F_C -> pixel coordinates -> rectified image corners
        pts_c_quad = np.array(
            [
                [x_range_m[0], y_range_m[1]],
                [x_range_m[1], y_range_m[1]],
                [x_range_m[1], y_range_m[0]],
                [x_range_m[0], y_range_m[0]],
            ],
            dtype=np.float32,
        )
        pts_src_px = self.project_conveyor_to_pixel(pts_c_quad).astype(np.float32)
        pts_dst_px = np.array(
            [[0, 0], [w_out - 1, 0], [w_out - 1, h_out - 1], [0, h_out - 1]],
            dtype=np.float32,
        )
        H_img_to_bev = cv2.getPerspectiveTransform(pts_src_px, pts_dst_px)
        return H_img_to_bev, (w_out, h_out), (x_range_m[0], y_range_m[0]), meters_per_px

    def build_belt_mask(self, shape_hw: tuple[int, int] | None = None) -> np.ndarray:
        h, w = shape_hw if shape_hw is not None else (self.image_size[1], self.image_size[0])
        mask = np.zeros((h, w), dtype=np.uint8)
        if len(self.belt_roi_px) >= 3:
            poly = np.round(self.belt_roi_px).astype(np.int32)
            cv2.fillPoly(mask, [poly], 255)
        else:
            mask[:] = 255
        return mask

    def build_static_bg_mask(
        self, shape_hw: tuple[int, int] | None = None, belt_dilate_px: int = 24
    ) -> np.ndarray:
        """Build mask of static background outside conveyor ROI for camera-motion tracking."""
        h, w = shape_hw if shape_hw is not None else (self.image_size[1], self.image_size[0])
        mask = np.zeros((h, w), dtype=np.uint8)
        if self.static_bg_rois_px:
            for poly in self.static_bg_rois_px:
                if len(poly) >= 3:
                    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 255)
            return mask

        # Auto-derive exterior static mask by excluding dilated belt ROI
        belt = self.build_belt_mask((h, w))
        if np.all(belt == 255):
            return mask
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * belt_dilate_px + 1, 2 * belt_dilate_px + 1)
        )
        dilated_belt = cv2.dilate(belt, kernel)
        mask = cv2.bitwise_not(dilated_belt)
        return mask

    @classmethod
    def from_planar_correspondences(
        cls,
        image_size: tuple[int, int],
        pts_px: np.ndarray,
        pts_c_xy: np.ndarray,
        belt_roi_px: np.ndarray,
        K: np.ndarray | None = None,
        dist_coeffs: np.ndarray | None = None,
        static_bg_rois_px: list[np.ndarray] | None = None,
        calibration_version: str = "planar-pnp-v1",
    ) -> "CalibrationModel":
        """Solve SE(3) extrinsics from >= 4 coplanar (Z_C=0) pixel<->meter correspondences."""
        w, h = image_size
        if K is None:
            f = float(max(w, h)) * 0.9
            K = np.array([[f, 0.0, w * 0.5], [0.0, f, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        if dist_coeffs is None:
            dist_coeffs = np.zeros(5, dtype=np.float64)

        pts_px_arr = np.asarray(pts_px, dtype=np.float64).reshape(-1, 2)
        pts_c_arr = np.asarray(pts_c_xy, dtype=np.float64).reshape(-1, 2)
        pts_3d = np.column_stack([pts_c_arr, np.zeros(len(pts_c_arr), dtype=np.float64)])

        # Initialize coplanar pose via undistorted homography decomposition so Z_c > 0 is guaranteed
        undist_norm = cv2.undistortPoints(pts_px_arr.reshape(-1, 1, 2), K, dist_coeffs).reshape(-1, 2)
        H_norm, _ = cv2.findHomography(pts_c_arr, undist_norm)
        if H_norm is None:
            raise RuntimeError("findHomography failed on planar correspondences.")
        # Flip sign so median Z_cam is positive
        test_z = (H_norm[2, 0] * pts_c_arr[:, 0] + H_norm[2, 1] * pts_c_arr[:, 1] + H_norm[2, 2])
        if np.median(test_z) < 0:
            H_norm = -H_norm
        scale = 0.5 * (np.linalg.norm(H_norm[:, 0]) + np.linalg.norm(H_norm[:, 1]))
        r1 = H_norm[:, 0] / max(scale, 1e-9)
        r2 = H_norm[:, 1] / max(scale, 1e-9)
        tvec = (H_norm[:, 2] / max(scale, 1e-9)).reshape(3, 1)
        r3 = np.cross(r1, r2)
        U, _, Vt = np.linalg.svd(np.column_stack([r1, r2, r3]))
        R_init = U @ Vt
        if np.linalg.det(R_init) < 0:
            R_init[:, 2] *= -1
        rvec, _ = cv2.Rodrigues(R_init)
        rvec, tvec = cv2.solvePnPRefineLM(pts_3d, pts_px_arr, K, dist_coeffs, rvec, tvec)
        R, _ = cv2.Rodrigues(rvec)

        model = cls(
            image_size=image_size,
            K=K,
            dist_coeffs=dist_coeffs,
            R_cam_c=R,
            t_cam_c=tvec,
            belt_roi_px=belt_roi_px,
            static_bg_rois_px=static_bg_rois_px or [],
            calibration_version=calibration_version,
        )
        proj = model.project_conveyor_to_pixel(pts_c_arr)
        model.reprojection_rmse_px = float(np.sqrt(np.mean(np.sum((proj - pts_px_arr) ** 2, axis=1))))
        recovered_c, _ = model.pixel_to_conveyor(pts_px_arr)
        model.plane_rmse_m = float(np.sqrt(np.mean(np.sum((recovered_c - pts_c_arr) ** 2, axis=1))))
        return model

    @classmethod
    def from_config_fallback(
        cls, cfg: CalibrationConfig, image_size: tuple[int, int]
    ) -> "CalibrationModel":
        """Create a metric model from saved calibration file, or explicit planar fallback."""
        if cfg.calibration_file and Path(cfg.calibration_file).exists():
            return cls.load(cfg.calibration_file)

        w, h = image_size
        roi = np.asarray(cfg.belt_roi_px, dtype=np.float64)
        ppm = max(cfg.pixels_per_meter_fallback, 10.0)
        # Map ROI pixels around image center to synthetic flat belt plane
        cx, cy = w * 0.5, h * 0.5
        pts_px = np.array(
            [
                [cx - 200.0, cy - 120.0],
                [cx + 200.0, cy - 120.0],
                [cx + 200.0, cy + 120.0],
                [cx - 200.0, cy + 120.0],
            ],
            dtype=np.float64,
        )
        pts_c = np.array(
            [
                [0.0, 120.0 / ppm],
                [400.0 / ppm, 120.0 / ppm],
                [400.0 / ppm, -120.0 / ppm],
                [0.0, -120.0 / ppm],
            ],
            dtype=np.float64,
        )
        return cls.from_planar_correspondences(
            image_size=image_size,
            pts_px=pts_px,
            pts_c_xy=pts_c,
            belt_roi_px=roi,
            static_bg_rois_px=[np.asarray(r, dtype=np.float32) for r in cfg.static_bg_rois_px],
            calibration_version=cfg.version,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_size": list(self.image_size),
            "K": self.K.tolist(),
            "dist_coeffs": self.dist_coeffs.tolist(),
            "R_cam_c": self.R_cam_c.tolist(),
            "t_cam_c": self.t_cam_c.ravel().tolist(),
            "belt_roi_px": self.belt_roi_px.tolist(),
            "static_bg_rois_px": [p.tolist() for p in self.static_bg_rois_px],
            "calibration_version": self.calibration_version,
            "reprojection_rmse_px": float(self.reprojection_rmse_px),
            "plane_rmse_m": float(self.plane_rmse_m),
            "incline_deg": float(self.incline_deg),
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationModel":
        with Path(path).open("r", encoding="utf-8") as f:
            d = yaml.safe_load(f)
        return cls(
            image_size=(int(d["image_size"][0]), int(d["image_size"][1])),
            K=np.array(d["K"], dtype=np.float64),
            dist_coeffs=np.array(d["dist_coeffs"], dtype=np.float64),
            R_cam_c=np.array(d["R_cam_c"], dtype=np.float64),
            t_cam_c=np.array(d["t_cam_c"], dtype=np.float64).reshape(3, 1),
            belt_roi_px=np.array(d["belt_roi_px"], dtype=np.float32),
            static_bg_rois_px=[np.array(p, dtype=np.float32) for p in d.get("static_bg_rois_px", [])],
            calibration_version=str(d.get("calibration_version", "loaded-v1")),
            reprojection_rmse_px=float(d.get("reprojection_rmse_px", 0.0)),
            plane_rmse_m=float(d.get("plane_rmse_m", 0.0)),
            incline_deg=float(d.get("incline_deg", 0.0)),
        )
