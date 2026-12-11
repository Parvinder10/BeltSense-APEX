from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.config import TrackingConfig


def _linear_sum_assignment(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(n^3) shortest-augmenting-path Hungarian solver (zero external deps)."""
    a = np.asarray(cost, dtype=np.float64)
    n_rows, n_cols = a.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    transposed = False
    if n_rows > n_cols:
        a = a.T
        n_rows, n_cols = a.shape
        transposed = True

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        row_a = a[i - 1]
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            cur_row = a[i0 - 1] if i0 != i else row_a
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = cur_row[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_ind = np.empty(n_rows, dtype=np.int64)
    col_ind = np.empty(n_rows, dtype=np.int64)
    idx = 0
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            row_ind[idx] = p[j] - 1
            col_ind[idx] = j - 1
            idx += 1
    order = np.argsort(row_ind)
    row_ind, col_ind = row_ind[order], col_ind[order]
    if transposed:
        return col_ind, row_ind
    return row_ind, col_ind
from core.types import (
    BehaviorState,
    ConveyorMotionEstimate,
    MetricDetection,
    TrackedObject,
    TrackLifecycle,
    ValidityStatus,
)
from tracking.kalman import WorldKalmanFilter


def _aabb_iou_c(
    c1: np.ndarray, s1: tuple[float, float], c2: np.ndarray, s2: tuple[float, float]
) -> float:
    w1, h1 = max(s1[0], 0.01), max(s1[1], 0.01)
    w2, h2 = max(s2[0], 0.01), max(s2[1], 0.01)
    x0 = max(c1[0] - 0.5 * w1, c2[0] - 0.5 * w2)
    y0 = max(c1[1] - 0.5 * h1, c2[1] - 0.5 * h2)
    x1 = min(c1[0] + 0.5 * w1, c2[0] + 0.5 * w2)
    y1 = min(c1[1] + 0.5 * h1, c2[1] + 0.5 * h2)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    return float(inter / max(w1 * h1 + w2 * h2 - inter, 1e-9))


def _bhattacharyya_distance(h1: np.ndarray | None, h2: np.ndarray | None) -> float:
    if h1 is None or h2 is None or len(h1) != len(h2):
        return 0.5
    bc = float(np.sum(np.sqrt(np.maximum(h1, 0.0) * np.maximum(h2, 0.0))))
    return float(np.sqrt(max(0.0, 1.0 - min(1.0, bc))))


@dataclass
class _InternalTrack:
    track_id: int
    kf: WorldKalmanFilter
    lifecycle: TrackLifecycle
    size_m: tuple[float, float]
    yaw_rad: float
    confidence: float
    age_frames: int = 1
    hits: int = 1
    misses: int = 0
    appearance_hist: np.ndarray | None = None
    last_bbox_px: tuple[int, int, int, int] = (0, 0, 0, 0)
    last_polygon_c: np.ndarray | None = None
    trajectory_c: list[tuple[float, float, float]] = field(default_factory=list)
    ambiguous_group_ids: list[int] = field(default_factory=list)
    category: str = "generic_object"
    id_switches: int = 0
    last_surface_flow_c: np.ndarray | None = None
    last_roi_clipped: bool = False
    unclipped_hits: int = 0


class WorldFrameTracker:
    """Metric F_C multi-object tracker with two-stage Hungarian association,
    appearance-assisted occlusion recovery, and explicit touching-object ambiguity tracking.
    """

    def __init__(self, cfg: TrackingConfig) -> None:
        self.cfg = cfg
        self._tracks: list[_InternalTrack] = []
        self._lost_archive: list[_InternalTrack] = []  # short memory for occlusion re-ID
        self._next_id: int = 1
        self.total_id_switches: int = 0
        self.total_fragmentations: int = 0

    def reset(self) -> None:
        self._tracks.clear()
        self._lost_archive.clear()
        self._next_id = 1
        self.total_id_switches = 0
        self.total_fragmentations = 0

    def _association_cost(
        self, trk: _InternalTrack, det: MetricDetection
    ) -> tuple[float, float, float]:
        pos_dist = float(np.linalg.norm(trk.kf.x[0:2] - det.centroid_c))
        maha = trk.kf.mahalanobis_distance(det.centroid_c)
        iou = _aabb_iou_c(trk.kf.x[0:2], trk.size_m, det.centroid_c, det.obb_size_m)
        app_dist = _bhattacharyya_distance(trk.appearance_hist, det.appearance_hist)

        norm_pos = pos_dist / max(self.cfg.max_assoc_distance_m, 1e-4)
        cost = (
            0.55 * norm_pos
            + 0.10 * min(maha, 5.0)
            + 0.25 * (1.0 - iou)
            + self.cfg.appearance_weight * app_dist
        )
        return cost, pos_dist, iou

    def _match_stage(
        self,
        trk_indices: list[int],
        det_indices: list[int],
        detections: list[MetricDetection],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not trk_indices or not det_indices:
            return [], trk_indices, det_indices

        n_t, n_d = len(trk_indices), len(det_indices)
        cost_mat = np.full((n_t, n_d), 1e6, dtype=np.float64)
        valid_mask = np.zeros((n_t, n_d), dtype=bool)

        for i, ti in enumerate(trk_indices):
            trk = self._tracks[ti]
            # Expand gate slightly for coasting/occluded tracks
            gate_scale = 1.0 + 0.15 * min(trk.misses, 6)
            max_dist = self.cfg.max_assoc_distance_m * gate_scale
            for j, di in enumerate(det_indices):
                det = detections[di]
                c, pos_d, iou = self._association_cost(trk, det)
                if pos_d <= max_dist or iou >= max(self.cfg.min_iou_assoc, 0.15):
                    cost_mat[i, j] = c
                    valid_mask[i, j] = True

        row_ind, col_ind = _linear_sum_assignment(cost_mat)
        matches: list[tuple[int, int]] = []
        matched_t: set[int] = set()
        matched_d: set[int] = set()
        for r, c in zip(row_ind, col_ind):
            if valid_mask[r, c] and cost_mat[r, c] < 2.2:
                matches.append((trk_indices[r], det_indices[c]))
                matched_t.add(trk_indices[r])
                matched_d.add(det_indices[c])

        unmatched_t = [ti for ti in trk_indices if ti not in matched_t]
        unmatched_d = [di for di in det_indices if di not in matched_d]
        return matches, unmatched_t, unmatched_d

    def _detect_merged_ambiguities(
        self,
        detections: list[MetricDetection],
        matches: list[tuple[int, int]],
        unmatched_trks: list[int],
    ) -> tuple[set[int], dict[int, list[int]]]:
        """Identify merged/touching detections that absorb >= 2 confirmed active tracks.

        Instead of assigning a merged blob centroid to one track and deleting the other,
        flag all involved tracks as AMBIGUOUS so their kinematics are not corrupted.
        """
        det_to_trks: dict[int, list[int]] = {}
        matched_t_map = {ti: di for ti, di in matches}
        for ti, di in matches:
            det_to_trks.setdefault(di, []).append(ti)

        # Check if any unmatched confirmed/occluded track falls inside a matched detection footprint
        for ti in unmatched_trks:
            trk = self._tracks[ti]
            if trk.lifecycle not in (TrackLifecycle.CONFIRMED, TrackLifecycle.OCCLUDED, TrackLifecycle.AMBIGUOUS):
                continue
            pos = trk.kf.x[0:2]
            for di, det in enumerate(detections):
                # Distance from track prediction to detection footprint center relative to merged size
                half_l = 0.5 * det.obb_size_m[0] + self.cfg.ambiguity_overlap_margin_m
                half_w = 0.5 * det.obb_size_m[1] + self.cfg.ambiguity_overlap_margin_m
                d_center = np.linalg.norm(pos - det.centroid_c)
                if d_center <= max(half_l, half_w) and (det.is_merged_candidate or len(det_to_trks.get(di, [])) >= 1):
                    det_to_trks.setdefault(di, []).append(ti)
                    break

        ambig_tracks: set[int] = set()
        groups: dict[int, list[int]] = {}
        for di, tlist in det_to_trks.items():
            if len(tlist) >= 2:
                ids = [self._tracks[ti].track_id for ti in tlist]
                for ti in tlist:
                    ambig_tracks.add(ti)
                    groups[ti] = [oid for oid in ids if oid != self._tracks[ti].track_id]
        # Remove matched_t_map entries that became ambiguous so their KF isn't pulled to merged centroid
        _ = matched_t_map
        return ambig_tracks, groups

    def _try_reidentify_from_archive(self, det: MetricDetection) -> _InternalTrack | None:
        """Reconnect a newly reappearing detection to a recently lost track if appearance + motion match."""
        best_idx = -1
        best_score = 1e6
        for i, old in enumerate(self._lost_archive):
            pos_d = float(np.linalg.norm(old.kf.x[0:2] - det.centroid_c))
            app_d = _bhattacharyya_distance(old.appearance_hist, det.appearance_hist)
            size_ratio = abs(old.size_m[0] - det.obb_size_m[0]) / max(old.size_m[0], 0.02)
            if pos_d <= self.cfg.max_assoc_distance_m * 1.8 and app_d < 0.35 and size_ratio < 0.40:
                score = pos_d + 0.1 * app_d
                if score < best_score:
                    best_score = score
                    best_idx = i
        if best_idx >= 0:
            self.total_fragmentations += 1
            return self._lost_archive.pop(best_idx)
        return None

    def update(
        self,
        detections: list[MetricDetection],
        timestamp_ns: int,
        dt_s: float,
        belt_motion: ConveyorMotionEstimate,
    ) -> list[TrackedObject]:
        t_s = timestamp_ns * 1e-9
        belt_vel = belt_motion.velocity_mps if belt_motion.validity == ValidityStatus.VALID else None

        # 1. Predict all active & archived tracks
        for trk in self._tracks:
            trk.age_frames += 1
            trk.ambiguous_group_ids = []
            # Only apply gentle belt prior while coasting/occluded
            w_prior = self.cfg.belt_prior_weight if (trk.misses > 0 and belt_vel is not None) else 0.0
            trk.kf.predict(dt_s, belt_vel_prior=belt_vel, belt_prior_weight=w_prior)

        for old in list(self._lost_archive):
            old.misses += 1
            old.kf.predict(dt_s, belt_vel_prior=belt_vel, belt_prior_weight=0.5 if belt_vel is not None else 0.0)
            if old.misses > self.cfg.max_age_frames * 2:
                self._lost_archive.remove(old)

        # 2. ByteTrack-style two-stage association
        high_dets = [i for i, d in enumerate(detections) if d.confidence >= 0.50]
        low_dets = [i for i, d in enumerate(detections) if d.confidence < 0.50]

        confirmed_or_occl = [
            i for i, t in enumerate(self._tracks)
            if t.lifecycle in (TrackLifecycle.CONFIRMED, TrackLifecycle.OCCLUDED, TrackLifecycle.AMBIGUOUS)
        ]
        tentative = [
            i for i, t in enumerate(self._tracks) if t.lifecycle == TrackLifecycle.TENTATIVE
        ]

        matches1, unm_trks1, unm_high_dets = self._match_stage(confirmed_or_occl, high_dets, detections)
        matches2, unm_trks2, unm_low_dets = self._match_stage(
            unm_trks1 + tentative, low_dets + unm_high_dets, detections
        )
        all_matches = matches1 + matches2
        unmatched_trks = unm_trks2
        unmatched_dets = unm_low_dets

        # 3. Check for merged/touching ambiguity before applying KF updates
        ambig_set, ambig_groups = self._detect_merged_ambiguities(detections, all_matches, unmatched_trks)

        # 4. Update matched non-ambiguous tracks
        for ti, di in all_matches:
            trk = self._tracks[ti]
            det = detections[di]
            if ti in ambig_set:
                trk.lifecycle = TrackLifecycle.AMBIGUOUS
                trk.ambiguous_group_ids = ambig_groups.get(ti, [])
                trk.misses += 1
                trk.last_bbox_px = det.bbox_px
                continue

            trk.kf.update(det.centroid_c)
            trk.hits += 1
            trk.misses = 0
            trk.last_roi_clipped = det.is_roi_clipped
            if not det.is_roi_clipped:
                trk.unclipped_hits += 1
            trk.confidence = 0.7 * trk.confidence + 0.3 * det.confidence
            # Smooth metric dimensions
            trk.size_m = (
                0.75 * trk.size_m[0] + 0.25 * det.obb_size_m[0],
                0.75 * trk.size_m[1] + 0.25 * det.obb_size_m[1],
            )
            trk.yaw_rad = det.obb_yaw_rad
            trk.last_bbox_px = det.bbox_px
            trk.last_polygon_c = det.base_polygon_c
            trk.last_surface_flow_c = det.surface_flow_c.copy() if det.surface_flow_c is not None else None
            if det.appearance_hist is not None:
                if trk.appearance_hist is None:
                    trk.appearance_hist = det.appearance_hist.copy()
                else:
                    trk.appearance_hist = 0.8 * trk.appearance_hist + 0.2 * det.appearance_hist
            trk.trajectory_c.append((t_s, float(trk.kf.x[0]), float(trk.kf.x[1])))
            if len(trk.trajectory_c) > 200:
                trk.trajectory_c = trk.trajectory_c[-200:]

            if trk.hits >= self.cfg.min_hits_confirm:
                trk.lifecycle = TrackLifecycle.CONFIRMED

        # 5. Handle unmatched & ambiguous coasting tracks
        surviving: list[_InternalTrack] = []
        matched_t_set = {ti for ti, _ in all_matches}
        for ti, trk in enumerate(self._tracks):
            if ti in ambig_set and ti not in matched_t_set:
                trk.lifecycle = TrackLifecycle.AMBIGUOUS
                trk.ambiguous_group_ids = ambig_groups.get(ti, [])
                trk.misses += 1
            elif ti not in matched_t_set:
                trk.misses += 1
                if trk.lifecycle == TrackLifecycle.CONFIRMED:
                    trk.lifecycle = TrackLifecycle.OCCLUDED

            # Termination rules
            if trk.lifecycle == TrackLifecycle.TENTATIVE and trk.misses >= 3:
                continue
            if trk.misses > self.cfg.max_age_frames:
                if trk.lifecycle in (TrackLifecycle.CONFIRMED, TrackLifecycle.OCCLUDED):
                    self._lost_archive.append(trk)
                continue
            surviving.append(trk)

        self._tracks = surviving

        # 6. Spawn new tracks (or re-ID from short-term occlusion archive)
        for di in unmatched_dets:
            det = detections[di]
            if det.confidence < 0.35:
                continue
            reid = self._try_reidentify_from_archive(det)
            if reid is not None:
                reid.kf.update(det.centroid_c)
                reid.misses = 0
                reid.hits += 1
                reid.lifecycle = TrackLifecycle.CONFIRMED
                reid.last_bbox_px = det.bbox_px
                reid.last_polygon_c = det.base_polygon_c
                reid.trajectory_c.append((t_s, float(reid.kf.x[0]), float(reid.kf.x[1])))
                self._tracks.append(reid)
                continue

            init_vel = belt_vel if belt_vel is not None else np.zeros(2, dtype=np.float64)
            kf = WorldKalmanFilter(
                init_pos=det.centroid_c,
                init_vel=init_vel,
                q_pos=self.cfg.process_noise_pos,
                q_vel=self.cfg.process_noise_vel,
                q_acc=self.cfg.process_noise_acc,
                r_pos=self.cfg.measurement_noise_pos,
            )
            new_trk = _InternalTrack(
                track_id=self._next_id,
                kf=kf,
                lifecycle=TrackLifecycle.CONFIRMED if self.cfg.min_hits_confirm <= 1 else TrackLifecycle.TENTATIVE,
                size_m=det.obb_size_m,
                yaw_rad=det.obb_yaw_rad,
                confidence=det.confidence,
                appearance_hist=det.appearance_hist.copy() if det.appearance_hist is not None else None,
                last_bbox_px=det.bbox_px,
                last_polygon_c=det.base_polygon_c,
                trajectory_c=[(t_s, float(det.centroid_c[0]), float(det.centroid_c[1]))],
                category=det.category,
                last_surface_flow_c=det.surface_flow_c.copy() if det.surface_flow_c is not None else None,
                last_roi_clipped=det.is_roi_clipped,
                unclipped_hits=0 if det.is_roi_clipped else 1,
            )
            self._next_id += 1
            self._tracks.append(new_trk)

        # 7. Export immutable snapshots
        outputs: list[TrackedObject] = []
        belt_valid = belt_motion.validity in (ValidityStatus.VALID, ValidityStatus.LOW_CONFIDENCE)
        for trk in self._tracks:
            pos = trk.kf.x[0:2].copy()
            vel = trk.kf.x[2:4].copy()
            acc = trk.kf.x[4:6].copy()
            spd = float(np.linalg.norm(vel))
            dir_rad = float(np.arctan2(vel[1], vel[0])) if spd > 1e-4 else 0.0

            if belt_valid:
                rel_vel = vel - belt_motion.velocity_mps
                rel_spd = float(np.linalg.norm(rel_vel))
            else:
                rel_vel = None
                rel_spd = None

            if trk.lifecycle == TrackLifecycle.AMBIGUOUS:
                val = ValidityStatus.TRACK_AMBIGUOUS
            elif trk.lifecycle == TrackLifecycle.OCCLUDED:
                val = ValidityStatus.TRACK_LOST if trk.misses > self.cfg.max_age_frames // 2 else ValidityStatus.LOW_CONFIDENCE
            elif trk.lifecycle == TrackLifecycle.TENTATIVE:
                val = ValidityStatus.LOW_CONFIDENCE
            else:
                val = ValidityStatus.VALID

            outputs.append(
                TrackedObject(
                    track_id=trk.track_id,
                    lifecycle=trk.lifecycle,
                    validity=val,
                    position_c=pos,
                    velocity_c=vel,
                    acceleration_c=acc,
                    speed_mps=spd,
                    direction_rad=dir_rad,
                    relative_velocity_c=rel_vel,
                    relative_speed_mps=rel_spd,
                    size_m=trk.size_m,
                    yaw_rad=trk.yaw_rad,
                    confidence=trk.confidence,
                    age_frames=trk.age_frames,
                    hits=trk.hits,
                    misses=trk.misses,
                    behavior_state=BehaviorState.NORMAL,
                    ambiguous_group_ids=list(trk.ambiguous_group_ids),
                    trajectory_c=list(trk.trajectory_c),
                    last_bbox_px=trk.last_bbox_px,
                    last_polygon_c=trk.last_polygon_c,
                    category=trk.category,
                    evidence={
                        "surface_flow_c": trk.last_surface_flow_c.tolist()
                        if trk.last_surface_flow_c is not None
                        else None,
                        "is_roi_clipped": trk.last_roi_clipped,
                        "unclipped_hits": trk.unclipped_hits,
                    },
                )
            )
        return outputs
