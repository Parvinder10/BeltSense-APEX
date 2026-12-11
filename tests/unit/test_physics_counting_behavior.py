from __future__ import annotations

import numpy as np

from analytics.behavior import BehaviorAnalyzer
from analytics.counting import CountingEngine
from core.config import AnalyticsConfig, ConveyorConfig, CountingLineConfig, LaneConfig
from core.types import (
    AnomalySeverity,
    BehaviorState,
    ConveyorMotionEstimate,
    TrackedObject,
    TrackLifecycle,
    ValidityStatus,
)
from physics.kinematics import PhysicsKinematicsEngine


def _belt(vx: float = 0.50, valid: ValidityStatus = ValidityStatus.VALID) -> ConveyorMotionEstimate:
    return ConveyorMotionEstimate(
        velocity_mps=np.array([vx, 0.0]),
        speed_mps=abs(vx),
        direction_rad=0.0,
        direction_unit=np.array([1.0, 0.0]),
        method="hybrid_consensus",
        validity=valid,
        confidence=0.92 if valid == ValidityStatus.VALID else 0.0,
        observability_score=0.92,
    )


def _track(
    tid: int, x: float, y: float, vx: float, ax: float = 0.0,
    lifecycle: TrackLifecycle = TrackLifecycle.CONFIRMED,
    val: ValidityStatus = ValidityStatus.VALID,
) -> TrackedObject:
    return TrackedObject(
        track_id=tid,
        lifecycle=lifecycle,
        validity=val,
        position_c=np.array([x, y]),
        velocity_c=np.array([vx, 0.0]),
        acceleration_c=np.array([ax, 0.0]),
        speed_mps=abs(vx),
        direction_rad=0.0 if vx >= 0 else np.pi,
        relative_velocity_c=None,
        relative_speed_mps=None,
        size_m=(0.10, 0.08),
        yaw_rad=0.0,
        confidence=0.90,
        age_frames=10,
        hits=10,
        misses=0,
        evidence={"unclipped_hits": 10, "is_roi_clipped": False},
    )


def test_deterministic_counting_no_duplicates_and_direction_filter() -> None:
    conv_cfg = ConveyorConfig(
        lanes=[LaneConfig(lane_id="L1", y_min_m=-0.25, y_max_m=0.25)],
        counting_lines=[
            CountingLineConfig(
                line_id="gate_fwd",
                lane_id="L1",
                p1_c=(0.50, -0.25),
                p2_c=(0.50, 0.25),
                permitted_direction="positive_x",
            )
        ],
    )
    engine = CountingEngine(conv_cfg)
    belt = _belt(0.50)

    # Track 1 crosses forward once, jitters backward and forward across line -> MUST count only ONCE
    xs_t1 = [0.42, 0.48, 0.52, 0.49, 0.53, 0.58]
    # Track 2 moves backward across line -> MUST NOT count under positive_x
    xs_t2 = [0.55, 0.52, 0.47, 0.44, 0.40, 0.36]

    all_events = []
    for k, (x1, x2) in enumerate(zip(xs_t1, xs_t2)):
        trks = [_track(1, x1, 0.0, 0.45), _track(2, x2, 0.0, -0.35)]
        evs = engine.update(trks, belt, timestamp_ns=int((k + 1) * 33_333_333))
        all_events.extend(evs)

    assert len(all_events) == 1
    assert all_events[0].track_id == 1
    assert engine.counts_by_line["gate_fwd"] == 1
    assert engine.counts_by_lane["L1"] == 1


def test_physics_behavior_stalled_slipping_and_accumulation() -> None:
    conv_cfg = ConveyorConfig(lanes=[LaneConfig(lane_id="L1", y_min_m=-0.30, y_max_m=0.30)])
    kin = PhysicsKinematicsEngine(conv_cfg)
    beh = BehaviorAnalyzer(AnalyticsConfig(persistence_frames=3, congestion_min_objects=3))
    belt = _belt(0.50, ValidityStatus.VALID)

    # T1: stalled near 0.60; T2 & T3 accumulating behind T1; T4 slipping at 0.25 m/s
    events = []
    for k in range(5):
        t1 = _track(1, 0.60, 0.0, 0.0)
        t2 = _track(2, 0.48, 0.0, 0.01)
        t3 = _track(3, 0.36, 0.0, 0.02)
        t4 = _track(4, 0.10 + 0.01 * k, 0.0, 0.25)
        trks = [t1, t2, t3, t4]
        lm = kin.enrich_tracks(trks, belt)
        events = beh.analyze(trks, belt, lm, timestamp_ns=int((k + 1) * 33_333_333))

    behaviors = {(e.track_id, e.behavior, e.severity) for e in events}
    assert (1, BehaviorState.STALLED, AnomalySeverity.MEASURED) in behaviors
    assert (4, BehaviorState.SLIPPING, AnomalySeverity.MEASURED) in behaviors
    assert any(e.behavior == BehaviorState.ACCUMULATING for e in events)


def test_unknown_belt_speed_marks_anomalies_suspected_not_measured() -> None:
    conv_cfg = ConveyorConfig(lanes=[LaneConfig(lane_id="L1", y_min_m=-0.30, y_max_m=0.30)])
    kin = PhysicsKinematicsEngine(conv_cfg)
    beh = BehaviorAnalyzer(AnalyticsConfig(persistence_frames=3))
    belt_unknown = _belt(0.0, ValidityStatus.UNKNOWN)

    events = []
    for k in range(4):
        t1 = _track(1, 0.20 + 0.01 * k, 0.0, 0.30)
        lm = kin.enrich_tracks([t1], belt_unknown)
        assert t1.relative_velocity_c is None
        events = beh.analyze([t1], belt_unknown, lm, timestamp_ns=int((k + 1) * 33_333_333))

    # No fake slip/stall alerts when belt speed is UNKNOWN
    assert all(e.behavior not in (BehaviorState.SLIPPING, BehaviorState.STALLED) for e in events)


def test_roi_clipped_entry_and_stalled_jitter_no_false_slip_or_reversal() -> None:
    conv_cfg = ConveyorConfig(lanes=[LaneConfig(lane_id="L1", y_min_m=-0.30, y_max_m=0.30)])
    kin = PhysicsKinematicsEngine(conv_cfg)
    beh = BehaviorAnalyzer(AnalyticsConfig(persistence_frames=4))
    belt = _belt(0.55, ValidityStatus.VALID)

    events = []
    for k in range(6):
        # Clipped object entering ROI at apparent half-speed must NOT fire SLIPPING
        t_clip = _track(10, 0.06 + 0.009 * k, 0.0, 0.27)
        t_clip.evidence["is_roi_clipped"] = True
        t_clip.evidence["unclipped_hits"] = 0
        # Stalled object with tiny -0.045 m/s jitter must NOT fire DIRECTION_REVERSAL
        t_stall = _track(11, 0.40, 0.0, -0.045)
        t_stall.evidence["is_roi_clipped"] = False
        t_stall.evidence["unclipped_hits"] = 10
        lm = kin.enrich_tracks([t_clip, t_stall], belt)
        # Re-apply clipped flag after enrich_tracks updates evidence
        t_clip.evidence["is_roi_clipped"] = True
        t_clip.evidence["unclipped_hits"] = 0
        events = beh.analyze([t_clip, t_stall], belt, lm, timestamp_ns=int((k + 1) * 33_333_333))

    assert not any(e.track_id == 10 and e.behavior == BehaviorState.SLIPPING for e in events)
    assert not any(e.track_id == 11 and e.behavior == BehaviorState.DIRECTION_REVERSAL for e in events)
