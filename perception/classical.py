from __future__ import annotations

import cv2
import numpy as np

from calibration.geometry import CalibrationModel
from core.config import PerceptionConfig
from core.types import MetricDetection


def compute_appearance_hist(frame_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute normalized L1 HSV+Lab appearance descriptor for appearance-assisted tracking."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0, 1], mask, [16, 8], [0, 180, 0, 256]).ravel().astype(np.float32)
    s = float(np.sum(hist_h))
    if s > 1e-6:
        hist_h /= s
    return hist_h


def project_contour_to_metric(
    contour_px: np.ndarray,
    cal: CalibrationModel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float], float, float]:
    """Project an image contour into F_C and fit an oriented metric bounding box.

    Returns:
      poly_c: (N, 2) meter polygon in F_C
      centroid_c: (2,) meter centroid
      obb_center_c: (2,) meter OBB center
      obb_size_m: (length_m, width_m) where length >= width
      obb_yaw_rad: orientation angle of major axis in F_C
      area_m2: metric polygon area (m^2)
    """
    pts_px = contour_px.reshape(-1, 2).astype(np.float64)
    if len(pts_px) < 3:
        z = np.zeros(2, dtype=np.float64)
        return np.empty((0, 2), dtype=np.float64), z, z, (0.0, 0.0), 0.0, 0.0

    # Downsample very dense contours for fast ray-plane projection
    if len(pts_px) > 120:
        idx = np.linspace(0, len(pts_px) - 1, 120, dtype=int)
        pts_px = pts_px[idx]

    pts_c, valid = cal.pixel_to_conveyor(pts_px, plane_z_m=0.0)
    pts_c = pts_c[valid]
    if len(pts_c) < 3:
        z = np.zeros(2, dtype=np.float64)
        return np.empty((0, 2), dtype=np.float64), z, z, (0.0, 0.0), 0.0, 0.0

    area_m2 = float(cv2.contourArea(pts_c.astype(np.float32)))
    rect = cv2.minAreaRect(pts_c.astype(np.float32))
    (cx, cy), (rw, rh), angle_deg = rect
    if rw >= rh:
        length_m, width_m = float(rw), float(rh)
        yaw_rad = float(np.deg2rad(angle_deg))
    else:
        length_m, width_m = float(rh), float(rw)
        yaw_rad = float(np.deg2rad(angle_deg + 90.0))
    # Wrap yaw to [-pi/2, pi/2]
    yaw_rad = float((yaw_rad + 0.5 * np.pi) % np.pi - 0.5 * np.pi)

    centroid_c = np.mean(pts_c, axis=0)
    obb_center_c = np.array([cx, cy], dtype=np.float64)
    return pts_c, centroid_c, obb_center_c, (length_m, width_m), yaw_rad, area_m2


class HybridClassicalPerceiver:
    """Object-agnostic perception fusing adaptive belt background modelling,
    CIE Lab shadow suppression, structural edge reinforcement, and evidence-gated splitting.

    Works on unseen object categories, shapes, colours, and arbitrary calibrated camera angles.
    """

    def __init__(self, calibration: CalibrationModel, cfg: PerceptionConfig) -> None:
        self.cal = calibration
        self.cfg = cfg

        self._mog2 = cv2.createBackgroundSubtractorMOG2(
            history=cfg.bg_history,
            varThreshold=cfg.bg_var_threshold,
            detectShadows=False,
        )
        self._bg_lab: np.ndarray | None = None
        self._bg_gray: np.ndarray | None = None
        self._bg_grad_mag: np.ndarray | None = None
        self._init_med_L: float | None = None
        self._prev_gray: np.ndarray | None = None
        self._frame_count: int = 0
        self._det_seq: int = 0
        self._last_obj_mask: np.ndarray | None = None

    def reset(self) -> None:
        self._mog2 = cv2.createBackgroundSubtractorMOG2(
            history=self.cfg.bg_history,
            varThreshold=self.cfg.bg_var_threshold,
            detectShadows=False,
        )
        self._bg_lab = None
        self._bg_gray = None
        self._bg_grad_mag = None
        self._init_med_L = None
        self._prev_gray = None
        self._frame_count = 0
        self._last_obj_mask = None

    def _suppress_shadows(
        self,
        gray: np.ndarray,
        lab: np.ndarray,
        chroma_dist: np.ndarray,
        fg_mask: np.ndarray,
        belt_mask: np.ndarray,
    ) -> np.ndarray:
        if not self.cfg.shadow_suppression or self._bg_lab is None or self._bg_gray is None:
            return fg_mask
        if not np.any(fg_mask):
            return fg_mask

        # Evaluate shadow checks only inside foreground bounding box to minimize memory and CPU
        fx, fy, fw, fh = cv2.boundingRect(fg_mask)
        if fw == 0 or fh == 0:
            return fg_mask
        h_img, w_img = gray.shape[:2]
        x0 = max(0, fx - 2)
        y0 = max(0, fy - 2)
        x1 = min(w_img, fx + fw + 2)
        y1 = min(h_img, fy + fh + 2)

        L_cur = np.maximum(lab[y0:y1, x0:x1, 0], 1.0)
        L_bg = np.maximum(self._bg_lab[y0:y1, x0:x1, 0], 1.0)
        ratio = L_cur / L_bg

        g_sub = gray[y0:y1, x0:x1]
        bg_sub = self._bg_gray[y0:y1, x0:x1]
        grad_cur = cv2.magnitude(cv2.Sobel(g_sub, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g_sub, cv2.CV_32F, 0, 1, ksize=3))
        grad_bg = cv2.magnitude(cv2.Sobel(bg_sub, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(bg_sub, cv2.CV_32F, 0, 1, ksize=3))
        edge_added = grad_cur > (grad_bg + 28.0)
        edge_near = cv2.dilate(edge_added.astype(np.uint8), np.ones((9, 9), dtype=np.uint8)) > 0

        fg_sub = fg_mask[y0:y1, x0:x1] > 0
        belt_sub = belt_mask[y0:y1, x0:x1] > 0
        achrom = chroma_dist[y0:y1, x0:x1] < 9.0
        likely_shadow = fg_sub & belt_sub & (ratio >= 0.42) & (ratio <= 0.94) & achrom & (~edge_added)
        # Soft illumination highlights (sunbeams / glare) lack sharp physical object boundaries
        likely_highlight = fg_sub & belt_sub & (ratio >= 1.12) & (chroma_dist[y0:y1, x0:x1] < 7.0) & (~edge_near)

        out = fg_mask.copy()
        out[y0:y1, x0:x1][likely_shadow | likely_highlight] = 0
        return out

    def _evidence_gated_split(
        self, comp_mask: np.ndarray, gray: np.ndarray, gsd_m_per_px: float
    ) -> tuple[list[np.ndarray], bool]:
        """Split touching objects ONLY when multi-cue geometric/gradient evidence exists.

        Never blindly divides an elongated box into arbitrary pieces.
        Returns (list_of_instance_masks, is_merged_ambiguous).
        """
        if not self.cfg.enable_watershed_split or gsd_m_per_px <= 0:
            return [comp_mask], False

        dist = cv2.distanceTransform(comp_mask, cv2.DIST_L2, 5)
        max_d = float(np.max(dist))
        min_peak_px = max(8, int(round(self.cfg.watershed_min_peak_dist_m / max(gsd_m_per_px, 1e-4))))
        if max_d < min_peak_px * 0.65:
            return [comp_mask], False

        # Local maxima inside component
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (min_peak_px, min_peak_px))
        local_max = (dist == cv2.dilate(dist, dil_k)) & (dist >= 0.45 * max_d)
        n_peaks, peak_labels, stats, centroids = cv2.connectedComponentsWithStats(local_max.astype(np.uint8))
        if n_peaks <= 2:  # background + 1 peak
            return [comp_mask], False

        # Verify valley / neck OR internal edge seam between top 2 peaks
        p1 = centroids[1]
        p2 = centroids[2]
        v1 = float(dist[int(round(p1[1])), int(round(p1[0]))])
        v2 = float(dist[int(round(p2[1])), int(round(p2[0]))])
        ts = np.linspace(0.0, 1.0, 25)
        line_xs = np.clip(np.round(p1[0] + ts * (p2[0] - p1[0])).astype(int), 0, comp_mask.shape[1] - 1)
        line_ys = np.clip(np.round(p1[1] + ts * (p2[1] - p1[1])).astype(int), 0, comp_mask.shape[0] - 1)
        saddle_dist = float(np.min(dist[line_ys, line_xs]))
        neck_ratio = saddle_dist / max(min(v1, v2), 1e-3)

        # Internal edge energy across bridge
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.hypot(gx, gy)
        bridge_edge = float(np.max(gmag[line_ys[3:-3], line_xs[3:-3]])) if len(line_xs) > 6 else 0.0

        # Require clear constriction (neck_ratio < 0.85) or clear seam edge (> 38)
        if neck_ratio >= 0.85 and bridge_edge < 38.0:
            # Ambiguous touching cluster without strong split evidence
            return [comp_mask], True

        # Marker-controlled watershed on Sobel gradient magnitude with dilated interior peak basins
        markers = np.zeros(comp_mask.shape, dtype=np.int32)
        markers[comp_mask == 0] = 1  # background marker
        seed_sz = max(9, (min_peak_px // 3) | 1)
        seed_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (seed_sz, seed_sz))
        for pid in range(1, n_peaks):
            sm_seed = cv2.dilate((peak_labels == pid).astype(np.uint8), seed_k) & (comp_mask > 0)
            markers[sm_seed > 0] = pid + 1
        gmag_u8 = np.clip(gmag, 0, 255).astype(np.uint8)
        ws = cv2.watershed(cv2.cvtColor(gmag_u8, cv2.COLOR_GRAY2BGR), markers)
        parts: list[np.ndarray] = []
        for pid in range(1, n_peaks):
            m = ((ws == (pid + 1)) & (comp_mask > 0)).astype(np.uint8) * 255
            if np.count_nonzero(m) >= self.cfg.min_area_px:
                parts.append(m)
        if len(parts) <= 1:
            return [comp_mask], n_peaks > 2
        return parts, False

    def perceive(
        self,
        frame_bgr: np.ndarray,
        belt_mask: np.ndarray,
        belt_velocity_mps: np.ndarray | None = None,
        dt_s: float = 0.0,
    ) -> tuple[list[MetricDetection], np.ndarray]:
        self._frame_count += 1
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        if self._bg_lab is None:
            self._bg_lab = lab.copy()
            self._bg_gray = gray.copy()
            self._prev_gray = gray.copy()
            belt_bool_init = belt_mask > 0
            self._init_med_L = float(np.median(lab[..., 0][belt_bool_init])) if np.any(belt_bool_init) else float(np.median(lab[..., 0]))
            # Seed MOG2 with initial belt appearance
            self._mog2.apply(cv2.bitwise_and(frame_bgr, frame_bgr, mask=belt_mask), learningRate=1.0)
            return [], np.zeros((h, w), dtype=np.uint8)

        # Global illumination shift estimation on belt ROI (handles step/ramp lighting changes)
        belt_bool = belt_mask > 0
        if np.any(belt_bool):
            med_cur_L = float(np.median(lab[..., 0][belt_bool]))
            med_bg_L = float(np.median(self._bg_lab[..., 0][belt_bool]))
            lum_scale = med_cur_L / max(med_bg_L, 1.0)
            mog_scale = (self._init_med_L or med_bg_L) / max(med_cur_L, 1.0)
        else:
            lum_scale = 1.0
            mog_scale = 1.0

        # If global brightness shifted sharply (>10%), re-scale background luminance
        if abs(lum_scale - 1.0) > 0.10:
            self._bg_lab[..., 0] = np.clip(self._bg_lab[..., 0] * lum_scale, 0.0, 255.0)
            self._bg_gray = np.clip(self._bg_gray.astype(np.float32) * lum_scale, 0, 255).astype(np.uint8)
            self._bg_grad_mag = None

        # Update background ONLY outside previous foreground object regions (unless previous mask flooded >65% of belt)
        belt_px_count = max(int(np.count_nonzero(belt_bool)), 1)
        prev_obj_ratio = (
            int(np.count_nonzero(self._last_obj_mask)) / belt_px_count
            if self._last_obj_mask is not None
            else 0.0
        )
        if self._last_obj_mask is not None and np.any(self._last_obj_mask) and prev_obj_ratio < 0.65:
            dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
            freeze_mask = cv2.dilate(self._last_obj_mask, dil_k)
            bg_update_mask = cv2.bitwise_and(belt_mask, cv2.bitwise_not(freeze_mask))
        else:
            bg_update_mask = belt_mask

        # 1. MOG2 foreground normalized back to initial MOG2 reference luminance
        if abs(mog_scale - 1.0) > 0.05:
            norm_bgr = cv2.convertScaleAbs(frame_bgr, alpha=float(np.clip(mog_scale, 0.3, 3.0)))
        else:
            norm_bgr = frame_bgr
        masked_bgr = cv2.bitwise_and(norm_bgr, norm_bgr, mask=belt_mask)
        has_prev_obj = self._last_obj_mask is not None and bool(np.any(self._last_obj_mask)) and prev_obj_ratio < 0.65
        fg_mog = self._mog2.apply(masked_bgr, learningRate=0.0 if self._frame_count > 10 and has_prev_obj else 0.02)
        # Controlled selective background refresh on unoccluded belt pixels
        if np.any(bg_update_mask):
            alpha_bg = 0.04
            upd = bg_update_mask > 0
            self._bg_lab[upd] = (1.0 - alpha_bg) * self._bg_lab[upd] + alpha_bg * lab[upd]
            self._bg_gray[upd] = np.clip(
                (1.0 - alpha_bg) * self._bg_gray[upd].astype(np.float32) + alpha_bg * gray[upd].astype(np.float32),
                0, 255
            ).astype(np.uint8)

        # 2. Lab appearance distance relative to belt background model (catches uniform/stalled items)
        dL = np.abs(lab[..., 0] - self._bg_lab[..., 0])
        da = lab[..., 1] - self._bg_lab[..., 1]
        db = lab[..., 2] - self._bg_lab[..., 2]
        chroma_dist = np.hypot(da, db)
        # Adaptive belt tolerance from unoccluded belt spatial noise (median resists large-object bias)
        belt_vals = chroma_dist[bg_update_mask > 0] if np.count_nonzero(bg_update_mask) > 50 else chroma_dist[belt_mask > 0]
        chroma_thresh = max(12.0, float(np.percentile(belt_vals, 50)) * 2.8) if len(belt_vals) > 50 else 14.0
        lab_fg = ((chroma_dist > chroma_thresh) | (dL > 28.0)).astype(np.uint8) * 255

        # 3. Temporal motion/edge reinforcement for low-contrast moving objects
        motion_fg = np.zeros((h, w), dtype=np.uint8)
        if self.cfg.enable_motion_discovery and self._prev_gray is not None:
            diff = cv2.absdiff(gray, self._prev_gray)
            _, motion_fg = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)

        fg_raw = cv2.bitwise_or(fg_mog, lab_fg)
        if self._frame_count > 3:
            # Motion reinforces only pixels with structural contrast
            fg_raw = cv2.bitwise_or(fg_raw, cv2.bitwise_and(motion_fg, lab_fg))
        fg_raw = cv2.bitwise_and(fg_raw, belt_mask)

        # Shadow suppression
        fg_clean = self._suppress_shadows(gray, lab, chroma_dist, fg_raw, belt_mask)

        # Morphological cleanup (remove salt noise, close small internal holes without bridging necks)
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_OPEN, k_open)
        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, k_close)
        fg_clean = cv2.bitwise_and(fg_clean, belt_mask)

        ref_mask = bg_update_mask > 0 if np.count_nonzero(bg_update_mask) > 0.20 * belt_px_count else belt_bool
        if np.any(ref_mask):
            belt_med_lab = np.median(lab[ref_mask][::4], axis=0)
            gx_all = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy_all = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            gmag_all = np.hypot(gx_all, gy_all)
            belt_g75 = float(np.percentile(gmag_all[ref_mask][::4], 75))
            # Heal pixels that already match empty belt median but remain stale in _bg_lab (e.g. frame-1 objects moved away)
            if np.any(fg_clean):
                d_cur_med = np.linalg.norm(lab - belt_med_lab[None, None, :], axis=2)
                d_cur_bg = np.linalg.norm(lab - self._bg_lab, axis=2)
                heal = (fg_clean > 0) & (belt_mask > 0) & (d_cur_med < 9.0) & (d_cur_bg > 16.0)
                if np.any(heal):
                    fg_clean[heal] = 0
                    self._bg_lab[heal] = lab[heal]
                    self._bg_gray[heal] = gray[heal]
        else:
            belt_med_lab = None
            gmag_all = None
            belt_g75 = 15.0

        contours, _ = cv2.findContours(fg_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        belt_inner = cv2.erode(belt_mask, np.ones((9, 9), dtype=np.uint8))
        belt_border = cv2.bitwise_and(belt_mask, cv2.bitwise_not(belt_inner))
        detections: list[MetricDetection] = []
        union_mask = np.zeros((h, w), dtype=np.uint8)

        for cnt in contours:
            area_px = cv2.contourArea(cnt)
            if area_px < self.cfg.min_area_px:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            comp_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(comp_mask, [cnt], -1, 255, thickness=-1)

            # Local GSD at object base (bottom edge of bbox as base-contact proxy)
            base_pt = np.array([[bx + 0.5 * bw, by + bh]], dtype=np.float64)
            gsd_arr = self.cal.local_gsd_m_per_px(base_pt)
            gsd = float(gsd_arr[0]) if np.isfinite(gsd_arr[0]) else 0.002

            sub_masks, is_ambig = self._evidence_gated_split(comp_mask, gray, gsd)
            for sm in sub_masks:
                sub_cnts, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not sub_cnts:
                    continue
                scnt = max(sub_cnts, key=cv2.contourArea)
                if cv2.contourArea(scnt) < self.cfg.min_area_px:
                    continue

                poly_c, centroid_c, obb_center_c, obb_size_m, yaw_rad, area_m2 = project_contour_to_metric(
                    scnt, self.cal
                )
                if area_m2 < self.cfg.min_area_m2 or area_m2 > self.cfg.max_area_m2:
                    continue

                if belt_med_lab is not None and gmag_all is not None:
                    sm_bool = sm > 0
                    px_med_lab = np.median(lab[sm_bool], axis=0)
                    d_belt_lab = float(np.linalg.norm(px_med_lab - belt_med_lab))
                    chroma_belt = float(np.hypot(px_med_lab[1] - belt_med_lab[1], px_med_lab[2] - belt_med_lab[2]))
                    g90_obj = float(np.percentile(gmag_all[sm_bool], 90))
                    lum_ratio_belt = float(px_med_lab[0] / max(belt_med_lab[0], 1.0))
                    if d_belt_lab < 12.0 and g90_obj < max(28.0, 2.6 * belt_g75):
                        continue
                    if chroma_belt < 4.5 and 0.42 <= lum_ratio_belt <= 0.94 and g90_obj < 1.25 * max(belt_g75, 1.0):
                        continue
                    if chroma_belt < 6.0 and lum_ratio_belt > 1.12 and g90_obj < max(36.0, 2.5 * belt_g75):
                        continue

                sx, sy, sw, sh = cv2.boundingRect(scnt)
                # Evidence-based confidence from foreground contrast + edge sharpness + area stability
                mean_chroma = float(np.mean(chroma_dist[sm > 0]))
                mean_dL = float(np.mean(dL[sm > 0]))
                conf = float(np.clip(0.40 + 0.015 * mean_chroma + 0.008 * mean_dL, 0.35, 0.96))

                surface_flow_c = self._estimate_object_surface_flow(
                    gray, sm, sx, sy, sw, sh, dt_s
                )
                is_clipped = bool(np.any((sm[sy : sy + sh, sx : sx + sw] > 0) & (belt_border[sy : sy + sh, sx : sx + sw] > 0)))

                self._det_seq += 1
                union_mask = cv2.bitwise_or(union_mask, sm)
                detections.append(
                    MetricDetection(
                        detection_id=self._det_seq,
                        contour_px=scnt.reshape(-1, 2),
                        bbox_px=(sx, sy, sw, sh),
                        centroid_c=centroid_c,
                        base_polygon_c=poly_c,
                        obb_center_c=obb_center_c,
                        obb_size_m=obb_size_m,
                        obb_yaw_rad=yaw_rad,
                        confidence=conf,
                        source_method="hybrid_classical",
                        category="generic_object",
                        mask=sm[sy : sy + sh, sx : sx + sw].copy(),
                        appearance_hist=compute_appearance_hist(frame_bgr, sm),
                        is_merged_candidate=is_ambig,
                        is_roi_clipped=is_clipped,
                        surface_flow_c=surface_flow_c,
                    )
                )

        self._prev_gray = gray.copy()
        self._last_obj_mask = union_mask
        return detections, union_mask

    def _estimate_object_surface_flow(
        self,
        gray: np.ndarray,
        obj_mask: np.ndarray,
        sx: int,
        sy: int,
        sw: int,
        sh: int,
        dt_s: float,
    ) -> np.ndarray | None:
        """Estimate visible interior surface velocity in F_C to distinguish rolling/spinning
        from pure centroid translation. Returns None if interior texture is insufficient.
        """
        if self._prev_gray is None or dt_s <= 1e-6 or sw < 14 or sh < 14:
            return None
        sub_mask = obj_mask[sy : sy + sh, sx : sx + sw]
        # Erode slightly to avoid boundary background bleed
        eroded = cv2.erode(sub_mask, np.ones((5, 5), dtype=np.uint8))
        pts = cv2.goodFeaturesToTrack(
            gray[sy : sy + sh, sx : sx + sw],
            maxCorners=10,
            qualityLevel=0.02,
            minDistance=4,
            mask=eroded,
            blockSize=5,
        )
        if pts is None or len(pts) < 3:
            return None
        p_cur = pts.astype(np.float32)
        p_cur[:, 0, 0] += sx
        p_cur[:, 0, 1] += sy
        p_prev, st, _ = cv2.calcOpticalFlowPyrLK(
            gray,
            self._prev_gray,
            p_cur,
            None,
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.05),
        )
        ok = st.ravel() == 1
        if np.count_nonzero(ok) < 3:
            return None
        x_cur, ok1 = self.cal.pixel_to_conveyor(p_cur.reshape(-1, 2)[ok])
        x_prev, ok0 = self.cal.pixel_to_conveyor(p_prev.reshape(-1, 2)[ok])
        valid = ok0 & ok1
        if np.count_nonzero(valid) < 3:
            return None
        vels = (x_cur[valid] - x_prev[valid]) / dt_s
        return np.median(vels, axis=0)
