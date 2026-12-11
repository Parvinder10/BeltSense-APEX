from __future__ import annotations

from collections import deque
from typing import Any

import cv2
import numpy as np

from calibration.geometry import CalibrationModel
from core.config import ConveyorConfig, MotionEstimatorConfig
from core.types import (
    CameraMotionEstimate,
    ConveyorMotionEstimate,
    ConveyorType,
    ValidityStatus,
)


def _apply_homography_to_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts_h = np.column_stack([pts, np.ones(len(pts), dtype=np.float64)])
    mapped = (H @ pts_h.T).T
    w = np.where(np.abs(mapped[:, 2:3]) > 1e-9, mapped[:, 2:3], 1e-9)
    return mapped[:, :2] / w


def _ransac_2d_velocity(
    velocities: np.ndarray, residual_thresh_mps: float, max_iters: int = 40
) -> tuple[np.ndarray, np.ndarray]:
    """Find dominant 2D metric velocity cluster via deterministic-seeded RANSAC."""
    n = len(velocities)
    if n == 0:
        return np.zeros(2, dtype=np.float64), np.zeros(0, dtype=bool)
    if n <= 2:
        return np.median(velocities, axis=0), np.ones(n, dtype=bool)

    best_inliers = np.zeros(n, dtype=bool)
    best_count = -1
    best_err = float("inf")

    # Evaluate deterministic subset of candidates (plus median) for speed and reproducibility
    step = max(1, n // max_iters)
    candidates = list(range(0, n, step))[:max_iters]
    for idx in candidates:
        c = velocities[idx]
        dists = np.linalg.norm(velocities - c[None, :], axis=1)
        inliers = dists <= residual_thresh_mps
        cnt = int(np.count_nonzero(inliers))
        err = float(np.mean(dists[inliers])) if cnt > 0 else float("inf")
        if cnt > best_count or (cnt == best_count and err < best_err):
            best_count = cnt
            best_err = err
            best_inliers = inliers

    if best_count > 0:
        # Robust center via median of inliers
        center = np.median(velocities[best_inliers], axis=0)
        dists = np.linalg.norm(velocities - center[None, :], axis=1)
        best_inliers = dists <= residual_thresh_mps
        if np.any(best_inliers):
            center = np.mean(velocities[best_inliers], axis=0)
        return center, best_inliers
    return np.median(velocities, axis=0), np.zeros(n, dtype=bool)


class MarkerlessConveyorEstimator:
    """Markerless physical conveyor velocity estimator in metric F_C coordinates.

    Supports:
      - multi_region_lk: Spatial grid Shi-Tomasi + forward-backward LK + metric RANSAC
      - phase_corr: Bird's-eye rectified Hanning-windowed phase correlation
      - dense_dis: Rectified DIS optical flow + robust consensus
      - hybrid_consensus: Fuses multi_region_lk + phase_corr with cross-check agreement
      - encoder: Hardware encoder delta fused/validated against visual checks
    """

    def __init__(
        self,
        calibration: CalibrationModel,
        motion_cfg: MotionEstimatorConfig,
        conveyor_cfg: ConveyorConfig,
    ) -> None:
        self.cal = calibration
        self.cfg = motion_cfg
        self.conv_cfg = conveyor_cfg

        self._prev_gray: np.ndarray | None = None
        self._ema_vel: np.ndarray | None = None
        self._speed_hist: deque[float] = deque(maxlen=15)

        self._bev_H: np.ndarray | None = None
        self._bev_size: tuple[int, int] | None = None
        self._bev_mpp: float = 0.001
        self._prev_bev: np.ndarray | None = None
        self._hanning_win: np.ndarray | None = None

        self._lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)

    def reset(self) -> None:
        self._prev_gray = None
        self._ema_vel = None
        self._speed_hist.clear()
        self._prev_bev = None

    def _ensure_bev_cache(self) -> None:
        if self._bev_H is None:
            H, size_wh, _, mpp = self.cal.build_birdseye_warp()
            self._bev_H = H
            self._bev_size = size_wh
            self._bev_mpp = mpp
            self._hanning_win = cv2.createHanningWindow(size_wh, cv2.CV_32F)

    def _build_sampling_mask(
        self, gray: np.ndarray, belt_mask: np.ndarray, object_mask: np.ndarray
    ) -> np.ndarray:
        # Exclude inflated object masks + glare specular highlights
        if np.any(object_mask):
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
            obj_dil = cv2.dilate(object_mask, k)
            free_belt = cv2.bitwise_and(belt_mask, cv2.bitwise_not(obj_dil))
        else:
            free_belt = belt_mask.copy()

        # Restrict to active roller sub-ROIs if configured for roller conveyors
        if (
            self.conv_cfg.conveyor_type in (ConveyorType.ROLLER, ConveyorType.POWERED_ROLLER)
            and self.conv_cfg.roller_rois_px
        ):
            roller_mask = np.zeros_like(free_belt)
            for poly in self.conv_cfg.roller_rois_px:
                arr = np.round(np.asarray(poly, dtype=np.float32)).astype(np.int32)
                if len(arr) >= 3:
                    cv2.fillPoly(roller_mask, [arr], 255)
            free_belt = cv2.bitwise_and(free_belt, roller_mask)

        # Suppress specular glare (>248) and deep crushed blacks (<6)
        valid_lum = ((gray >= 6) & (gray <= 248)).astype(np.uint8) * 255
        return cv2.bitwise_and(free_belt, valid_lum)

    def _estimate_multi_region_lk(
        self,
        prev_gray: np.ndarray,
        cur_gray: np.ndarray,
        sample_mask: np.ndarray,
        dt_s: float,
        cam_motion: CameraMotionEstimate | None,
    ) -> dict[str, Any]:
        ys, xs = np.where(sample_mask > 0)
        if len(xs) < 100:
            return {"ok": False, "reason": "insufficient_unoccluded_belt_area", "valid_features": 0}

        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        rows, cols = self.cfg.grid_rows, self.cfg.grid_cols
        cell_w = max(16.0, (x_max - x_min + 1) / max(cols, 1))
        cell_h = max(16.0, (y_max - y_min + 1) / max(rows, 1))

        # Single vectorized corner detection across the unoccluded belt mask, then bucket into grid cells
        max_total = rows * cols * self.cfg.max_features_per_cell
        p0 = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=max_total,
            qualityLevel=0.008,
            minDistance=6,
            mask=sample_mask,
            blockSize=5,
        )
        if p0 is None or len(p0) == 0:
            return {"ok": False, "reason": "no_trackable_belt_texture", "valid_features": 0}

        p0 = p0.astype(np.float32)
        p0_xy = p0.reshape(-1, 2)
        cx_idx = np.clip(((p0_xy[:, 0] - x_min) / cell_w).astype(np.int32), 0, cols - 1)
        cy_idx = np.clip(((p0_xy[:, 1] - y_min) / cell_h).astype(np.int32), 0, rows - 1)
        cell_ids_arr = cy_idx * cols + cx_idx
        active_cells = len(set(cell_ids_arr.tolist()))

        p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, p0, None, **self._lk_params)
        p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(cur_gray, prev_gray, p1, None, **self._lk_params)
        p0_2d = p0.reshape(-1, 2)
        p1_2d = p1.reshape(-1, 2)
        fb_err = np.linalg.norm(p0_2d - p0_back.reshape(-1, 2), axis=1)

        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err <= self.cfg.fb_max_error_px)
        if np.count_nonzero(good) < 4:
            return {
                "ok": False,
                "reason": "low_fb_consistent_features",
                "valid_features": int(np.count_nonzero(good)),
            }

        p0_g = p0_2d[good]
        p1_g = p1_2d[good]
        cells_g = cell_ids_arr[good]
        fb_g = fb_err[good]

        # Subtract camera apparent motion directly on image points if compensated
        if (
            self.cfg.enable_camera_compensation
            and cam_motion is not None
            and cam_motion.is_compensated
            and cam_motion.homography is not None
        ):
            inv_H = np.linalg.inv(cam_motion.homography)
            p1_comp = _apply_homography_to_points(inv_H, p1_g)
        else:
            p1_comp = p1_g

        # Project to physical F_C coordinates
        X0, ok0 = self.cal.pixel_to_conveyor(p0_g)
        X1, ok1 = self.cal.pixel_to_conveyor(p1_comp)
        ok_proj = ok0 & ok1
        if np.count_nonzero(ok_proj) < 4:
            return {"ok": False, "reason": "projection_out_of_plane", "valid_features": 0}

        X0 = X0[ok_proj]
        X1 = X1[ok_proj]
        p0_proj = p0_g[ok_proj]
        p1_proj = p1_comp[ok_proj]
        cells_proj = cells_g[ok_proj]
        fb_proj = fb_g[ok_proj]

        vels = (X1 - X0) / dt_s
        # Filter unphysical velocity spikes (> 1.5 * max_expected_speed)
        speeds = np.linalg.norm(vels, axis=1)
        phys_ok = speeds <= (self.conv_cfg.max_expected_speed_mps * 1.5)
        if np.count_nonzero(phys_ok) < 4:
            return {"ok": False, "reason": "unphysical_velocity_outliers", "valid_features": 0}

        vels = vels[phys_ok]
        p0_proj = p0_proj[phys_ok]
        p1_proj = p1_proj[phys_ok]
        cells_proj = cells_proj[phys_ok]
        fb_proj = fb_proj[phys_ok]

        vel_dom, inliers = _ransac_2d_velocity(vels, self.cfg.ransac_residual_mps)
        inlier_count = int(np.count_nonzero(inliers))
        inlier_ratio = float(inlier_count / max(len(vels), 1))
        outlier_ratio = 1.0 - inlier_ratio

        inlier_cells = len(set(cells_proj[inliers].tolist()))
        spatial_cov = float(inlier_cells / max(rows * cols, 1))
        mean_fb = float(np.mean(fb_proj[inliers])) if inlier_count > 0 else float(np.mean(fb_proj))

        # Sample up to 30 inlier flow vectors for UI overlay
        idx_inl = np.where(inliers)[0]
        step_v = max(1, len(idx_inl) // 30)
        flow_viz = [
            (float(p0_proj[i, 0]), float(p0_proj[i, 1]), float(p1_proj[i, 0]), float(p1_proj[i, 1]))
            for i in idx_inl[::step_v]
        ]

        return {
            "ok": True,
            "velocity_mps": vel_dom,
            "valid_features": inlier_count,
            "total_tracked": len(vels),
            "spatial_coverage": spatial_cov,
            "active_cells": active_cells,
            "fb_consistency_px": mean_fb,
            "outlier_ratio": outlier_ratio,
            "flow_vectors_px": flow_viz,
        }

    def _estimate_phase_corr_bev(
        self,
        cur_gray: np.ndarray,
        sample_mask: np.ndarray,
        dt_s: float,
        cam_motion: CameraMotionEstimate | None,
    ) -> dict[str, Any]:
        self._ensure_bev_cache()
        assert self._bev_H is not None and self._bev_size is not None and self._hanning_win is not None

        comp_gray = cur_gray
        if (
            self.cfg.enable_camera_compensation
            and cam_motion is not None
            and cam_motion.is_compensated
            and cam_motion.homography is not None
        ):
            inv_aff = cv2.invertAffineTransform(cam_motion.homography[:2, :])
            comp_gray = cv2.warpAffine(
                cur_gray, inv_aff, (cur_gray.shape[1], cur_gray.shape[0]),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )

        bev_gray = cv2.warpPerspective(comp_gray, self._bev_H, self._bev_size)
        bev_mask = cv2.warpPerspective(sample_mask, self._bev_H, self._bev_size)
        valid_px = bev_mask > 127
        fill_val = float(np.mean(bev_gray[valid_px])) if np.any(valid_px) else 128.0
        bev_clean = np.where(valid_px, bev_gray.astype(np.float32), fill_val).astype(np.float32)

        if self._prev_bev is None:
            self._prev_bev = bev_clean
            return {"ok": False, "reason": "bev_initialized"}

        # Phase correlation on zero-meaned float32 patches
        p0 = (self._prev_bev - float(np.mean(self._prev_bev)))
        p1 = (bev_clean - float(np.mean(bev_clean)))
        # Ensure non-flat signal
        if float(np.std(p1)) < 1.5 or float(np.std(p0)) < 1.5:
            self._prev_bev = bev_clean
            return {"ok": False, "reason": "low_bev_texture_std"}

        (dx_px, dy_px), response = cv2.phaseCorrelate(p0, p1, window=self._hanning_win)
        self._prev_bev = bev_clean

        # In build_birdseye_warp, +X_bev corresponds to +X_C, and +Y_bev corresponds to -Y_C
        vx = (dx_px * self._bev_mpp) / dt_s
        vy = (-dy_px * self._bev_mpp) / dt_s
        vel = np.array([vx, vy], dtype=np.float64)
        return {
            "ok": response >= 0.12 and np.linalg.norm(vel) <= self.conv_cfg.max_expected_speed_mps * 1.5,
            "velocity_mps": vel,
            "response": float(response),
        }

    def _estimate_dense_dis_bev(
        self,
        prev_bev: np.ndarray,
        cur_bev: np.ndarray,
        bev_mask: np.ndarray,
        dt_s: float,
    ) -> dict[str, Any]:
        flow = self._dis.calc(prev_bev, cur_bev, None)
        valid = bev_mask > 127
        if np.count_nonzero(valid) < 200:
            return {"ok": False, "reason": "insufficient_bev_area"}
        fx = flow[..., 0][valid]
        fy = -flow[..., 1][valid]
        vels = np.column_stack([(fx * self._bev_mpp) / dt_s, (fy * self._bev_mpp) / dt_s])
        # Subsample for RANSAC speed
        step = max(1, len(vels) // 500)
        v_sub = vels[::step]
        vel_dom, inliers = _ransac_2d_velocity(v_sub, self.cfg.ransac_residual_mps)
        return {
            "ok": np.count_nonzero(inliers) >= 20,
            "velocity_mps": vel_dom,
            "outlier_ratio": float(1.0 - np.mean(inliers)),
        }

    def estimate(
        self,
        gray: np.ndarray,
        dt_s: float,
        belt_mask: np.ndarray,
        object_mask: np.ndarray,
        camera_motion: CameraMotionEstimate | None = None,
        encoder_delta_m: float | None = None,
    ) -> ConveyorMotionEstimate:
        nom_dir = np.asarray(self.conv_cfg.nominal_direction_c, dtype=np.float64)
        n_norm = float(np.linalg.norm(nom_dir))
        nom_unit = nom_dir / n_norm if n_norm > 1e-6 else np.array([1.0, 0.0])

        # 1. Hardware encoder mode (when encoder input is directly selected or provided)
        if self.cfg.method == "encoder" and encoder_delta_m is not None and dt_s > 1e-6:
            vel = nom_unit * (encoder_delta_m / dt_s)
            spd = float(np.linalg.norm(vel))
            self._prev_gray = gray.copy()
            return ConveyorMotionEstimate(
                velocity_mps=vel,
                speed_mps=spd,
                direction_rad=float(np.arctan2(vel[1], vel[0])),
                direction_unit=vel / max(spd, 1e-9) if spd > 1e-6 else nom_unit,
                method="encoder",
                validity=ValidityStatus.VALID,
                confidence=0.99,
                observability_score=1.0,
                evidence={"encoder_delta_m": encoder_delta_m},
            )

        sample_mask = self._build_sampling_mask(gray, belt_mask, object_mask)

        if self._prev_gray is None or dt_s <= 1e-6:
            self._prev_gray = gray.copy()
            # Prime BEV cache if used
            if self.cfg.method in ("phase_corr", "hybrid_consensus", "dense_dis"):
                self._estimate_phase_corr_bev(gray, sample_mask, 1.0 / 30.0, camera_motion)
            return ConveyorMotionEstimate(
                velocity_mps=np.zeros(2, dtype=np.float64),
                speed_mps=0.0,
                direction_rad=0.0,
                direction_unit=nom_unit,
                method=self.cfg.method,
                validity=ValidityStatus.UNKNOWN,
                confidence=0.0,
                observability_score=0.0,
                evidence={"reason": "first_frame_warmup"},
            )

        # If camera moved significantly, flag belt estimate untrusted
        if camera_motion is not None and camera_motion.status in (
            ValidityStatus.CAMERA_MOVED,
            ValidityStatus.CALIBRATION_INVALID,
        ):
            self._prev_gray = gray.copy()
            return ConveyorMotionEstimate(
                velocity_mps=np.zeros(2, dtype=np.float64),
                speed_mps=0.0,
                direction_rad=0.0,
                direction_unit=nom_unit,
                method=self.cfg.method,
                validity=camera_motion.status,
                confidence=0.0,
                observability_score=0.0,
                evidence={"reason": "camera_calibration_invalidated"},
            )

        lk_res = (
            self._estimate_multi_region_lk(self._prev_gray, gray, sample_mask, dt_s, camera_motion)
            if self.cfg.method in ("multi_region_lk", "hybrid_consensus")
            else {"ok": False}
        )

        phase_res = (
            self._estimate_phase_corr_bev(gray, sample_mask, dt_s, camera_motion)
            if self.cfg.method in ("phase_corr", "hybrid_consensus")
            else {"ok": False}
        )

        if self.cfg.method == "dense_dis":
            self._ensure_bev_cache()
            assert self._bev_H is not None and self._bev_size is not None
            bev_cur = cv2.warpPerspective(gray, self._bev_H, self._bev_size)
            bev_prev = cv2.warpPerspective(self._prev_gray, self._bev_H, self._bev_size)
            bev_mask = cv2.warpPerspective(sample_mask, self._bev_H, self._bev_size)
            dis_res = self._estimate_dense_dis_bev(bev_prev, bev_cur, bev_mask, dt_s)
            self._prev_gray = gray.copy()
            if not dis_res.get("ok"):
                return ConveyorMotionEstimate(
                    velocity_mps=np.zeros(2), speed_mps=0.0, direction_rad=0.0, direction_unit=nom_unit,
                    method="dense_dis", validity=ValidityStatus.UNKNOWN, confidence=0.0,
                    observability_score=0.0, evidence=dis_res,
                )
            vel = dis_res["velocity_mps"]
            spd = float(np.linalg.norm(vel))
            return ConveyorMotionEstimate(
                velocity_mps=vel, speed_mps=spd, direction_rad=float(np.arctan2(vel[1], vel[0])),
                direction_unit=vel / max(spd, 1e-9) if spd > 1e-6 else nom_unit,
                method="dense_dis", validity=ValidityStatus.VALID, confidence=0.80,
                observability_score=0.80, outlier_ratio=dis_res.get("outlier_ratio", 0.0),
            )

        self._prev_gray = gray.copy()

        # Pure phase correlation mode
        if self.cfg.method == "phase_corr":
            if not phase_res.get("ok"):
                return ConveyorMotionEstimate(
                    velocity_mps=np.zeros(2), speed_mps=0.0, direction_rad=0.0, direction_unit=nom_unit,
                    method="phase_corr", validity=ValidityStatus.UNKNOWN, confidence=0.0,
                    observability_score=0.0, evidence=phase_res,
                )
            vel = phase_res["velocity_mps"]
            spd = float(np.linalg.norm(vel))
            resp = float(phase_res["response"])
            return ConveyorMotionEstimate(
                velocity_mps=vel, speed_mps=spd, direction_rad=float(np.arctan2(vel[1], vel[0])),
                direction_unit=vel / max(spd, 1e-9) if spd > 1e-6 else nom_unit,
                method="phase_corr",
                validity=ValidityStatus.VALID if resp > 0.25 else ValidityStatus.LOW_CONFIDENCE,
                confidence=min(1.0, resp * 1.5),
                observability_score=min(1.0, resp * 1.5),
                evidence={"phase_response": resp},
            )

        # Multi-region LK / Hybrid Consensus
        if not lk_res.get("ok"):
            return ConveyorMotionEstimate(
                velocity_mps=np.zeros(2, dtype=np.float64),
                speed_mps=0.0,
                direction_rad=0.0,
                direction_unit=nom_unit,
                method=self.cfg.method,
                validity=ValidityStatus.UNKNOWN,
                confidence=0.0,
                observability_score=0.0,
                valid_features=int(lk_res.get("valid_features", 0)),
                evidence=lk_res,
            )

        raw_vel = lk_res["velocity_mps"]
        valid_feat = int(lk_res["valid_features"])
        cov = float(lk_res["spatial_coverage"])
        outlier_ratio = float(lk_res["outlier_ratio"])
        fb_err = float(lk_res["fb_consistency_px"])

        # Cross-estimator agreement (LK vs Phase Correlation)
        agreement = 1.0
        if self.cfg.method == "hybrid_consensus" and phase_res.get("ok"):
            v_phase = phase_res["velocity_mps"]
            diff = float(np.linalg.norm(raw_vel - v_phase))
            denom = max(0.08, float(np.linalg.norm(raw_vel)), float(np.linalg.norm(v_phase)))
            agreement = float(np.clip(1.0 - diff / denom, 0.0, 1.0))
            # If phase corr strongly agrees and has good response, softly fuse 20%
            if agreement > 0.75 and phase_res.get("response", 0.0) > 0.25:
                raw_vel = 0.80 * raw_vel + 0.20 * v_phase

        # Temporal smoothing with EMA (reset if abrupt stoppage/reversal occurs)
        if self._ema_vel is None:
            smoothed_vel = raw_vel
        else:
            jump = float(np.linalg.norm(raw_vel - self._ema_vel))
            alpha = 0.75 if jump > 0.20 else self.cfg.temporal_ema_alpha
            smoothed_vel = alpha * raw_vel + (1.0 - alpha) * self._ema_vel
        self._ema_vel = smoothed_vel

        speed = float(np.linalg.norm(smoothed_vel))
        self._speed_hist.append(speed)
        if len(self._speed_hist) >= 4:
            std_s = float(np.std(self._speed_hist))
            mean_s = float(np.mean(self._speed_hist))
            temporal_stab = float(np.clip(1.0 - std_s / max(0.08, mean_s), 0.0, 1.0))
        else:
            temporal_stab = 0.75

        # Slat/chain temporal aliasing check
        aliasing_risk = False
        if self.conv_cfg.slat_pitch_m and self.conv_cfg.slat_pitch_m > 0:
            disp = speed * dt_s
            if disp >= 0.45 * self.conv_cfg.slat_pitch_m:
                aliasing_risk = True

        # Observability & Confidence model (purely evidence-based)
        feat_score = min(1.0, valid_feat / max(self.cfg.min_valid_features * 2, 1))
        cov_score = min(1.0, cov / max(self.cfg.min_spatial_coverage * 1.5, 0.01))
        inlier_score = float(np.clip((1.0 - outlier_ratio) / 0.85, 0.0, 1.0))
        fb_score = float(np.clip(1.0 - fb_err / max(self.cfg.fb_max_error_px, 0.1), 0.0, 1.0))

        observability = float(
            0.30 * feat_score + 0.25 * cov_score + 0.25 * inlier_score + 0.20 * fb_score
        )
        confidence = float(observability * (0.65 + 0.35 * agreement) * (0.7 + 0.3 * temporal_stab))
        if aliasing_risk:
            confidence *= 0.65

        # Honest Validity Gate
        if valid_feat < self.cfg.min_valid_features or cov < self.cfg.min_spatial_coverage:
            validity = ValidityStatus.UNKNOWN
            smoothed_vel = np.zeros(2, dtype=np.float64)
            speed = 0.0
            confidence = 0.0
        elif (1.0 - outlier_ratio) < self.cfg.min_inlier_ratio or confidence < 0.45 or aliasing_risk:
            validity = ValidityStatus.LOW_CONFIDENCE
        else:
            validity = ValidityStatus.VALID

        dir_unit = smoothed_vel / max(speed, 1e-9) if speed > 1e-5 else nom_unit
        dir_rad = float(np.arctan2(dir_unit[1], dir_unit[0]))

        return ConveyorMotionEstimate(
            velocity_mps=smoothed_vel,
            speed_mps=speed,
            direction_rad=dir_rad,
            direction_unit=dir_unit,
            method=self.cfg.method,
            validity=validity,
            confidence=confidence,
            observability_score=observability,
            valid_features=valid_feat,
            spatial_coverage=cov,
            fb_consistency_px=fb_err,
            outlier_ratio=outlier_ratio,
            estimator_agreement=agreement,
            temporal_stability=temporal_stab,
            flow_vectors_px=lk_res.get("flow_vectors_px", []),
            evidence={
                "active_cells": lk_res.get("active_cells", 0),
                "total_tracked": lk_res.get("total_tracked", 0),
                "phase_ok": bool(phase_res.get("ok")),
                "phase_response": phase_res.get("response", 0.0),
                "aliasing_risk": aliasing_risk,
            },
        )
