from __future__ import annotations

from collections import defaultdict
import uuid

import numpy as np

from core.config import AnalyticsConfig
from core.types import (
    AnomalySeverity,
    BehaviorEvent,
    BehaviorState,
    ConveyorMotionEstimate,
    TrackedObject,
    TrackLifecycle,
    ValidityStatus,
)
from physics.kinematics import LaneSpacingMetrics


class BehaviorAnalyzer:
    """Physics-aware temporal anomaly and behaviour classifier.

    Distinguishes MEASURED anomalies (valid belt + valid track + temporal persistence)
    from SUSPECTED anomalies (low-confidence or ambiguous tracking), and records quantitative evidence.
    """

    def __init__(self, cfg: AnalyticsConfig) -> None:
        self.cfg = cfg
        self._streaks: dict[tuple[int, BehaviorState], int] = defaultdict(int)
        self._lane_streaks: dict[tuple[str, BehaviorState], int] = defaultdict(int)
        self._prev_velocities: dict[int, np.ndarray] = {}

    def reset(self) -> None:
        self._streaks.clear()
        self._lane_streaks.clear()
        self._prev_velocities.clear()

    def _bump_streak(self, key: tuple[int, BehaviorState], active: bool) -> int:
        if active:
            self._streaks[key] += 1
        else:
            self._streaks[key] = 0
        return self._streaks[key]

    def _bump_lane_streak(self, key: tuple[str, BehaviorState], active: bool) -> int:
        if active:
            self._lane_streaks[key] += 1
        else:
            self._lane_streaks[key] = 0
        return self._lane_streaks[key]

    def analyze(
        self,
        tracks: list[TrackedObject],
        belt_motion: ConveyorMotionEstimate,
        lane_metrics: list[LaneSpacingMetrics],
        timestamp_ns: int,
    ) -> list[BehaviorEvent]:
        events: list[BehaviorEvent] = []
        belt_valid = belt_motion.validity == ValidityStatus.VALID
        belt_usable = belt_motion.validity in (ValidityStatus.VALID, ValidityStatus.LOW_CONFIDENCE)
        belt_moving = belt_usable and belt_motion.speed_mps >= self.cfg.min_belt_moving_speed_mps

        # Build pairwise proximity map for collision cues
        confirmed = [
            t for t in tracks
            if t.lifecycle in (TrackLifecycle.CONFIRMED, TrackLifecycle.AMBIGUOUS)
        ]

        for trk in tracks:
            if trk.lifecycle == TrackLifecycle.TENTATIVE:
                trk.behavior_state = BehaviorState.NORMAL
                continue

            v_long = float(trk.evidence.get("v_longitudinal_mps", trk.speed_mps))
            a_long = float(trk.evidence.get("a_longitudinal_mps2", 0.0))
            lane_id = str(trk.evidence.get("lane_id", "lane_0"))

            prev_v = self._prev_velocities.get(trk.track_id)
            dv = float(np.linalg.norm(trk.velocity_c - prev_v)) if prev_v is not None else 0.0
            self._prev_velocities[trk.track_id] = trk.velocity_c.copy()

            # Check nearby neighbor distance for collision impulse cue
            min_neighbor_dist = float("inf")
            for other in confirmed:
                if other.track_id != trk.track_id:
                    d = float(np.linalg.norm(other.position_c - trk.position_c))
                    center_sum = 0.5 * (trk.size_m[0] + other.size_m[0])
                    min_neighbor_dist = min(min_neighbor_dist, d - center_sum)

            is_clipped = bool(trk.evidence.get("is_roi_clipped", False))
            unclipped_hits = int(trk.evidence.get("unclipped_hits", trk.hits))

            is_stalled = belt_moving and not is_clipped and trk.speed_mps < self.cfg.stall_speed_threshold_mps
            is_reversal = (
                belt_moving
                and not is_clipped
                and v_long < min(self.cfg.reversal_speed_threshold_mps, -0.06)
            )
            is_slipping = (
                belt_moving
                and not is_clipped
                and not is_stalled
                and not is_reversal
                and trk.relative_speed_mps is not None
                and trk.relative_speed_mps >= self.cfg.slip_speed_threshold_mps
                and unclipped_hits >= 9
            )
            is_indep = (
                (belt_usable and belt_motion.speed_mps < 0.03 and trk.speed_mps >= self.cfg.slip_speed_threshold_mps)
                or (belt_motion.method == "gravity_roller_passive" and trk.speed_mps >= self.cfg.stall_speed_threshold_mps)
            )
            is_decel = (not is_clipped) and a_long <= -self.cfg.accel_spike_mps2
            is_accel = (not is_clipped) and a_long >= self.cfg.accel_spike_mps2
            is_collision = (min_neighbor_dist < 0.04) and (dv >= 0.15 or abs(a_long) >= self.cfg.accel_spike_mps2)

            checks: list[tuple[BehaviorState, bool, int, dict]] = [
                (
                    BehaviorState.DIRECTION_REVERSAL,
                    is_reversal,
                    self.cfg.persistence_frames,
                    {"v_long_mps": v_long, "belt_speed_mps": belt_motion.speed_mps},
                ),
                (
                    BehaviorState.STALLED,
                    is_stalled,
                    self.cfg.persistence_frames,
                    {"object_speed_mps": trk.speed_mps, "belt_speed_mps": belt_motion.speed_mps},
                ),
                (
                    BehaviorState.SLIPPING,
                    is_slipping,
                    self.cfg.persistence_frames,
                    {
                        "object_speed_mps": trk.speed_mps,
                        "belt_speed_mps": belt_motion.speed_mps,
                        "relative_speed_mps": trk.relative_speed_mps,
                    },
                ),
                (
                    BehaviorState.INDEPENDENT_MOTION,
                    is_indep,
                    self.cfg.persistence_frames,
                    {"object_speed_mps": trk.speed_mps, "belt_speed_mps": belt_motion.speed_mps},
                ),
                (
                    BehaviorState.COLLISION_SUSPECTED,
                    is_collision,
                    1,
                    {"min_neighbor_gap_m": min_neighbor_dist, "delta_v_mps": dv},
                ),
                (
                    BehaviorState.DECELERATING,
                    is_decel,
                    max(2, self.cfg.persistence_frames // 2),
                    {"a_long_mps2": a_long},
                ),
                (
                    BehaviorState.ACCELERATING,
                    is_accel,
                    max(2, self.cfg.persistence_frames // 2),
                    {"a_long_mps2": a_long},
                ),
            ]

            chosen = BehaviorState.NORMAL
            for bstate, active, req_frames, ev_data in checks:
                streak = self._bump_streak((trk.track_id, bstate), active)
                if active and streak >= req_frames:
                    if chosen == BehaviorState.NORMAL:
                        chosen = bstate
                    measured_ok = (
                        belt_valid
                        and trk.validity == ValidityStatus.VALID
                        and bstate != BehaviorState.COLLISION_SUSPECTED
                    )
                    sev = AnomalySeverity.MEASURED if measured_ok else AnomalySeverity.SUSPECTED
                    conf = float(
                        min(1.0, (0.5 + 0.1 * streak) * trk.confidence * (belt_motion.confidence if belt_usable else 0.7))
                    )
                    events.append(
                        BehaviorEvent(
                            event_id=f"beh-{uuid.uuid4().hex[:8]}",
                            timestamp_ns=timestamp_ns,
                            track_id=trk.track_id,
                            zone_id=lane_id,
                            behavior=bstate,
                            severity=sev,
                            confidence=conf,
                            evidence={"streak_frames": streak, **ev_data},
                        )
                    )
            trk.behavior_state = chosen

        # Lane-level congestion, accumulation & irregular spacing checks
        for lm in lane_metrics:
            close_gaps = [g for g in lm.gaps_m if g <= self.cfg.congestion_max_spacing_m]
            lane_tracks = [t for t in confirmed if t.evidence.get("lane_id") == lm.lane_id]
            slow_in_lane = sum(1 for t in lane_tracks if t.speed_mps < self.cfg.stall_speed_threshold_mps * 1.5)

            congested = (
                lm.object_count >= self.cfg.congestion_min_objects
                and len(close_gaps) >= (self.cfg.congestion_min_objects - 1)
            )
            accumulating = congested and belt_moving and slow_in_lane >= 2

            for bstate, active, extra in [
                (
                    BehaviorState.ACCUMULATING,
                    accumulating,
                    {"object_count": lm.object_count, "slow_count": slow_in_lane, "gaps_m": lm.gaps_m},
                ),
                (
                    BehaviorState.CONGESTION,
                    congested and not accumulating,
                    {"object_count": lm.object_count, "gaps_m": lm.gaps_m},
                ),
                (
                    BehaviorState.IRREGULAR_SPACING,
                    lm.spacing_cv is not None and lm.spacing_cv >= self.cfg.irregular_spacing_cv_threshold,
                    {"spacing_cv": lm.spacing_cv, "gaps_m": lm.gaps_m},
                ),
            ]:
                st = self._bump_lane_streak((lm.lane_id, bstate), active)
                if active and st >= self.cfg.persistence_frames:
                    sev = AnomalySeverity.MEASURED if belt_valid else AnomalySeverity.SUSPECTED
                    events.append(
                        BehaviorEvent(
                            event_id=f"lane-{uuid.uuid4().hex[:8]}",
                            timestamp_ns=timestamp_ns,
                            track_id=None,
                            zone_id=lm.lane_id,
                            behavior=bstate,
                            severity=sev,
                            confidence=min(1.0, 0.55 + 0.08 * st),
                            evidence={"streak_frames": st, **extra},
                        )
                    )

        return events
