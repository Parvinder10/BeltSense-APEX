from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from core.types import CameraMotionEstimate, ValidityStatus


class CameraMotionCompensator:
    """Tracks static background anchors outside conveyor ROI to separate camera jitter/shift
    from true conveyor or object motion.
    """

    def __init__(
        self,
        recalibration_shift_px: float = 15.0,
        vibration_warn_px: float = 2.0,
        min_anchors: int = 8,
        fb_max_err_px: float = 1.5,
    ) -> None:
        self.recalibration_shift_px = recalibration_shift_px
        self.vibration_warn_px = vibration_warn_px
        self.min_anchors = min_anchors
        self.fb_max_err_px = fb_max_err_px

        self._prev_gray: np.ndarray | None = None
        self._ref_gray: np.ndarray | None = None
        self._ref_pts: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None
        self._vib_history: deque[float] = deque(maxlen=20)
        self._moved_streak: int = 0
        self._lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )

    def reset(self) -> None:
        self._prev_gray = None
        self._ref_gray = None
        self._ref_pts = None
        self._prev_pts = None
        self._vib_history.clear()
        self._moved_streak = 0

    def _detect_anchors(self, gray: np.ndarray, static_mask: np.ndarray) -> np.ndarray:
        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=160,
            qualityLevel=0.01,
            minDistance=12,
            mask=static_mask,
            blockSize=7,
        )
        if pts is None:
            return np.empty((0, 1, 2), dtype=np.float32)
        return pts.astype(np.float32)

    def _track_fb(
        self, g0: np.ndarray, g1: np.ndarray, p0: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if len(p0) == 0:
            return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **self._lk_params)
        p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **self._lk_params)
        fb_err = np.linalg.norm(p0.reshape(-1, 2) - p0_back.reshape(-1, 2), axis=1)
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err <= self.fb_max_err_px)
        return p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]

    def estimate(
        self, gray: np.ndarray, static_bg_mask: np.ndarray
    ) -> CameraMotionEstimate:
        """Estimate inter-frame camera jitter and cumulative calibration drift."""
        bg_area = int(np.count_nonzero(static_bg_mask))
        if bg_area < 400:
            # Camera FOV is entirely filled by conveyor ROI; exterior anchors unavailable.
            self._prev_gray = gray.copy()
            return CameraMotionEstimate(
                status=ValidityStatus.VALID,
                is_compensated=False,
                evidence={"reason": "no_exterior_static_roi"},
            )

        if self._prev_gray is None or self._ref_gray is None:
            self._prev_gray = gray.copy()
            self._ref_gray = gray.copy()
            self._ref_pts = self._detect_anchors(gray, static_bg_mask)
            self._prev_pts = self._ref_pts.copy()
            return CameraMotionEstimate(
                status=ValidityStatus.VALID,
                is_compensated=True,
                inlier_count=len(self._ref_pts),
                inlier_ratio=1.0 if len(self._ref_pts) > 0 else 0.0,
                evidence={"reason": "initialized_reference_anchors"},
            )

        # Replenish frame-to-frame points if needed
        if self._prev_pts is None or len(self._prev_pts) < self.min_anchors:
            self._prev_pts = self._detect_anchors(self._prev_gray, static_bg_mask)

        # 1. Inter-frame motion (prev -> current)
        p0, p1 = self._track_fb(self._prev_gray, gray, self._prev_pts)
        dx_px, dy_px, dtheta_rad, scale = 0.0, 0.0, 0.0, 1.0
        inlier_count = 0
        inlier_ratio = 0.0
        homog: np.ndarray | None = None

        if len(p0) >= 4:
            mat, inliers = cv2.estimateAffinePartial2D(
                p0, p1, method=cv2.RANSAC, ransacReprojThreshold=1.5
            )
            if mat is not None and inliers is not None:
                inlier_mask = inliers.ravel().astype(bool)
                inlier_count = int(np.count_nonzero(inlier_mask))
                inlier_ratio = float(inlier_count / max(len(p0), 1))
                if inlier_count >= 4:
                    dx_px = float(mat[0, 2])
                    dy_px = float(mat[1, 2])
                    dtheta_rad = float(np.arctan2(mat[1, 0], mat[0, 0]))
                    scale = float(np.hypot(mat[0, 0], mat[1, 0]))
                    homog = np.vstack([mat, [0.0, 0.0, 1.0]])

        frame_shift = float(np.hypot(dx_px, dy_px))
        self._vib_history.append(frame_shift)
        vib_rms = float(np.sqrt(np.mean(np.square(self._vib_history))))

        # 2. Cumulative shift relative to initial calibrated reference frame
        cum_shift = 0.0
        ref_inliers = 0
        if self._ref_pts is not None and len(self._ref_pts) >= 4:
            r0, r1 = self._track_fb(self._ref_gray, gray, self._ref_pts)
            if len(r0) >= 4:
                rmat, rinl = cv2.estimateAffinePartial2D(
                    r0, r1, method=cv2.RANSAC, ransacReprojThreshold=2.5
                )
                if rmat is not None and rinl is not None and np.count_nonzero(rinl) >= 4:
                    ref_inliers = int(np.count_nonzero(rinl))
                    # Evaluate shift at image center so pure small rotation around edges is properly measured
                    h_img, w_img = gray.shape[:2]
                    center = np.array([w_img * 0.5, h_img * 0.5, 1.0], dtype=np.float64)
                    mapped = rmat @ center
                    cum_shift = float(np.hypot(mapped[0] - center[0], mapped[1] - center[1]))

        # Fallback: if reference tracking fails due to large sudden jump, test ORB matching against ref
        if ref_inliers < 4:
            cum_shift_orb, orb_inliers = self._orb_ref_shift(self._ref_gray, gray, static_bg_mask)
            if orb_inliers >= 6:
                cum_shift = cum_shift_orb
                ref_inliers = orb_inliers

        status = ValidityStatus.VALID
        if cum_shift >= self.recalibration_shift_px:
            self._moved_streak += 1
        else:
            self._moved_streak = max(0, self._moved_streak - 1)

        if self._moved_streak >= 2:
            status = ValidityStatus.CAMERA_MOVED
        elif inlier_count < self.min_anchors:
            status = ValidityStatus.LOW_CONFIDENCE

        self._prev_gray = gray.copy()
        self._prev_pts = self._detect_anchors(gray, static_bg_mask)

        return CameraMotionEstimate(
            dx_px=dx_px,
            dy_px=dy_px,
            dtheta_rad=dtheta_rad,
            scale=scale,
            homography=homog,
            cumulative_shift_px=cum_shift,
            vibration_rms_px=vib_rms,
            inlier_count=inlier_count,
            inlier_ratio=inlier_ratio,
            status=status,
            is_compensated=inlier_count >= 4,
            evidence={
                "ref_inliers": ref_inliers,
                "moved_streak": self._moved_streak,
                "bg_area_px": bg_area,
            },
        )

    def _orb_ref_shift(
        self, ref_gray: np.ndarray, cur_gray: np.ndarray, mask: np.ndarray
    ) -> tuple[float, int]:
        orb = cv2.ORB_create(nfeatures=400)
        kp1, des1 = orb.detectAndCompute(ref_gray, mask)
        kp2, des2 = orb.detectAndCompute(cur_gray, mask)
        if des1 is None or des2 is None or len(kp1) < 6 or len(kp2) < 6:
            return 0.0, 0
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(matcher.match(des1, des2), key=lambda m: m.distance)[:80]
        if len(matches) < 6:
            return 0.0, 0
        src = np.float32([kp1[m.queryIdx].pt for m in matches])
        dst = np.float32([kp2[m.trainIdx].pt for m in matches])
        mat, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if mat is None or inliers is None:
            return 0.0, 0
        n_inl = int(np.count_nonzero(inliers))
        if n_inl < 6:
            return 0.0, 0
        h, w = cur_gray.shape[:2]
        c = np.array([w * 0.5, h * 0.5, 1.0])
        m = mat @ c
        return float(np.hypot(m[0] - c[0], m[1] - c[1])), n_inl

    @staticmethod
    def stabilize_frame(frame: np.ndarray, cam_est: CameraMotionEstimate) -> np.ndarray:
        """Warp current frame back toward previous frame coordinates to cancel high-frequency jitter."""
        if not cam_est.is_compensated or cam_est.homography is None:
            return frame
        if abs(cam_est.dx_px) < 0.05 and abs(cam_est.dy_px) < 0.05 and abs(cam_est.dtheta_rad) < 1e-4:
            return frame
        h, w = frame.shape[:2]
        inv_aff = cv2.invertAffineTransform(cam_est.homography[:2, :])
        return cv2.warpAffine(frame, inv_aff, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
