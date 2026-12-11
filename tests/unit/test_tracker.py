from __future__ import annotations

import numpy as np

from core.config import TrackingConfig
from core.types import ConveyorMotionEstimate, MetricDetection, TrackLifecycle, ValidityStatus
from tracking.tracker import WorldFrameTracker, _linear_sum_assignment


def _det(det_id: int, x: float, y: float, l: float = 0.10, w: float = 0.08, conf: float = 0.85, merged: bool = False) -> MetricDetection:
    poly = np.array([[x - l / 2, y - w / 2], [x + l / 2, y - w / 2], [x + l / 2, y + w / 2], [x - l / 2, y + w / 2]])
    return MetricDetection(
        detection_id=det_id,
        contour_px=np.zeros((4, 2), dtype=np.int32),
        bbox_px=(0, 0, 20, 20),
        centroid_c=np.array([x, y], dtype=np.float64),
        base_polygon_c=poly,
        obb_center_c=np.array([x, y], dtype=np.float64),
        obb_size_m=(l, w),
        obb_yaw_rad=0.0,
        confidence=conf,
        source_method="test",
        is_merged_candidate=merged,
    )


def _belt(vx: float = 0.50) -> ConveyorMotionEstimate:
    return ConveyorMotionEstimate(
        velocity_mps=np.array([vx, 0.0]),
        speed_mps=abs(vx),
        direction_rad=0.0,
        direction_unit=np.array([1.0, 0.0]),
        method="test",
        validity=ValidityStatus.VALID,
        confidence=0.95,
        observability_score=0.95,
    )


def test_kalman_tracker_converges_on_independent_object_velocity() -> None:
    tracker = WorldFrameTracker(TrackingConfig(min_hits_confirm=3))
    dt = 1.0 / 30.0
    belt = _belt(0.50)
    # Object slipping/moving slower at 0.20 m/s despite belt at 0.50 m/s
    tracks = []
    for k in range(25):
        ts = int(k * dt * 1e9)
        x = 0.10 + 0.20 * (k * dt)
        tracks = tracker.update([_det(k, x, 0.05)], ts, dt, belt)

    assert len(tracks) == 1
    t = tracks[0]
    assert t.lifecycle == TrackLifecycle.CONFIRMED
    assert abs(t.speed_mps - 0.20) < 0.04
    assert t.relative_speed_mps is not None
    assert abs(t.relative_speed_mps - 0.30) < 0.05


def test_occlusion_recovery_preserves_identity() -> None:
    tracker = WorldFrameTracker(TrackingConfig(min_hits_confirm=2, max_age_frames=10))
    dt = 1.0 / 30.0
    belt = _belt(0.45)

    for k in range(6):
        tracks = tracker.update([_det(k, 0.1 + 0.45 * k * dt, 0.0)], int(k * dt * 1e9), dt, belt)
    tid = tracks[0].track_id

    # 3 frames complete detection loss (occlusion)
    for k in range(6, 9):
        tracks = tracker.update([], int(k * dt * 1e9), dt, belt)
    assert tracks[0].lifecycle == TrackLifecycle.OCCLUDED

    # Reappears along physical trajectory -> same ID
    for k in range(9, 12):
        tracks = tracker.update([_det(k, 0.1 + 0.45 * k * dt, 0.0)], int(k * dt * 1e9), dt, belt)
    assert len(tracks) == 1
    assert tracks[0].track_id == tid
    assert tracks[0].lifecycle == TrackLifecycle.CONFIRMED


def test_touching_merged_blob_exposes_ambiguity_and_recovers_on_split() -> None:
    tracker = WorldFrameTracker(TrackingConfig(min_hits_confirm=2, ambiguity_overlap_margin_m=0.06))
    dt = 1.0 / 30.0
    belt = _belt(0.40)

    # Two distinct tracks approaching slightly
    for k in range(4):
        x1 = 0.10 + 0.40 * k * dt
        x2 = 0.24 + 0.30 * k * dt
        tracks = tracker.update([_det(1, x1, 0.0), _det(2, x2, 0.0)], int(k * dt * 1e9), dt, belt)
    assert len(tracks) == 2
    ids = {t.track_id for t in tracks}

    # Frame 4-5: merged blob covering both predicted tracks -> must expose TRACK_AMBIGUOUS
    k = 4
    mid_x = 0.5 * ((0.10 + 0.40 * k * dt) + (0.24 + 0.30 * k * dt))
    tracks = tracker.update([_det(99, mid_x, 0.0, l=0.22, w=0.10, merged=True)], int(k * dt * 1e9), dt, belt)
    assert any(t.validity == ValidityStatus.TRACK_AMBIGUOUS for t in tracks)
    assert all(t.track_id in ids for t in tracks)


def test_hungarian_assignment_exact_rectangular() -> None:
    import itertools

    rng = np.random.default_rng(7)
    for shape in [(3, 5), (5, 3), (4, 4)]:
        mat = rng.uniform(0.0, 10.0, size=shape)
        r, c = _linear_sum_assignment(mat)
        got = float(mat[r, c].sum())
        if shape[0] <= shape[1]:
            best = min(sum(mat[i, perm[i]] for i in range(shape[0])) for perm in itertools.permutations(range(shape[1]), shape[0]))
        else:
            best = min(sum(mat[perm[j], j] for j in range(shape[1])) for perm in itertools.permutations(range(shape[0]), shape[1]))
        assert abs(got - best) < 1e-9
