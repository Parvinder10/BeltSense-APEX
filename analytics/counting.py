from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import uuid

import numpy as np

from core.config import ConveyorConfig, CountingLineConfig
from core.types import (
    ConveyorMotionEstimate,
    CountEvent,
    TrackedObject,
    TrackLifecycle,
    ValidityStatus,
)


class _CrossState(str, Enum):
    UNSEEN = "UNSEEN"
    SIDE_POS = "SIDE_POS"
    SIDE_NEG = "SIDE_NEG"
    LOCKED = "LOCKED"


@dataclass
class _LineTrackMemory:
    state: _CrossState = _CrossState.UNSEEN
    last_pos: np.ndarray | None = None


def _segments_intersect(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray
) -> tuple[bool, tuple[float, float]]:
    """Return (intersects, intersection_point_xy) for 2D segments a0->a1 and b0->b1."""
    da = a1 - a0
    db = b1 - b0
    denom = float(da[0] * db[1] - da[1] * db[0])
    if abs(denom) < 1e-12:
        return False, (0.0, 0.0)
    diff = b0 - a0
    t = float((diff[0] * db[1] - diff[1] * db[0]) / denom)
    u = float((diff[0] * da[1] - diff[1] * da[0]) / denom)
    if -1e-6 <= t <= 1.0 + 1e-6 and -0.02 <= u <= 1.02:
        ix = a0 + np.clip(t, 0.0, 1.0) * da
        return True, (float(ix[0]), float(ix[1]))
    return False, (0.0, 0.0)


def _signed_side(p: np.ndarray, l1: np.ndarray, l2: np.ndarray) -> float:
    """Signed cross product relative to directed line l1 -> l2."""
    d = l2 - l1
    v = p - l1
    return float(d[0] * v[1] - d[1] * v[0])


class CountingEngine:
    """Deterministic event-based boundary counting state machine in F_C.

    Guarantees:
      - No per-frame double counting (locked per track_id x line_id).
      - Re-entry jitter near the boundary cannot fire duplicate events.
      - Supports multiple lines, lanes, direction filters, and audit corrections.
    """

    def __init__(
        self,
        conveyor_cfg: ConveyorConfig,
        calibration_version: str = "uncalibrated-v0",
        throughput_window_s: float = 60.0,
    ) -> None:
        self.cfg = conveyor_cfg
        self.calibration_version = calibration_version
        self.throughput_window_s = throughput_window_s

        self._states: dict[tuple[int, str], _LineTrackMemory] = {}
        self._counted_ids: dict[str, set[int]] = {
            line.line_id: set() for line in conveyor_cfg.counting_lines
        }
        self.counts_by_line: dict[str, int] = {
            line.line_id: 0 for line in conveyor_cfg.counting_lines
        }
        self.counts_by_lane: dict[str, int] = {
            lane.lane_id: 0 for lane in conveyor_cfg.lanes
        }
        self.counts_by_direction: dict[str, int] = {"positive": 0, "negative": 0}
        self.audit_history: list[CountEvent] = []
        self._recent_crossings_s: deque[float] = deque()
        self._inter_object_times_s: deque[float] = deque(maxlen=50)
        self._last_crossing_s: float | None = None

    def reset(self) -> None:
        self._states.clear()
        for k in self._counted_ids:
            self._counted_ids[k].clear()
        for k in self.counts_by_line:
            self.counts_by_line[k] = 0
        for k in self.counts_by_lane:
            self.counts_by_lane[k] = 0
        self.counts_by_direction = {"positive": 0, "negative": 0}
        self.audit_history.clear()
        self._recent_crossings_s.clear()
        self._inter_object_times_s.clear()
        self._last_crossing_s = None

    def _direction_allowed(
        self, line: CountingLineConfig, displacement: np.ndarray, normal_sign: float
    ) -> tuple[bool, str]:
        dx, dy = float(displacement[0]), float(displacement[1])
        # Classify nominal direction string
        dir_label = "positive" if dx >= 0 else "negative"
        if line.permitted_direction == "bidirectional":
            return True, dir_label
        if line.permitted_direction == "positive_x":
            return dx > 0.0, "positive"
        if line.permitted_direction == "negative_x":
            return dx < 0.0, "negative"
        if line.permitted_direction == "normal_pos":
            return normal_sign > 0.0, "positive"
        if line.permitted_direction == "normal_neg":
            return normal_sign < 0.0, "negative"
        return True, dir_label

    def update(
        self,
        tracks: list[TrackedObject],
        belt_motion: ConveyorMotionEstimate,
        timestamp_ns: int,
    ) -> list[CountEvent]:
        t_s = timestamp_ns * 1e-9
        new_events: list[CountEvent] = []

        # Prune throughput window
        while self._recent_crossings_s and (t_s - self._recent_crossings_s[0]) > self.throughput_window_s:
            self._recent_crossings_s.popleft()

        for trk in tracks:
            if trk.validity in (ValidityStatus.CAMERA_MOVED, ValidityStatus.CALIBRATION_INVALID):
                continue

            for line in self.cfg.counting_lines:
                key = (trk.track_id, line.line_id)
                mem = self._states.get(key)
                if mem is None:
                    mem = _LineTrackMemory()
                    self._states[key] = mem

                if mem.state == _CrossState.LOCKED or trk.track_id in self._counted_ids[line.line_id]:
                    mem.state = _CrossState.LOCKED
                    mem.last_pos = trk.position_c.copy()
                    continue

                p1 = np.asarray(line.p1_c, dtype=np.float64)
                p2 = np.asarray(line.p2_c, dtype=np.float64)
                cur_pos = trk.position_c.copy()
                side_now = _signed_side(cur_pos, p1, p2)

                if mem.last_pos is None:
                    mem.last_pos = cur_pos
                    mem.state = _CrossState.SIDE_POS if side_now >= 0 else _CrossState.SIDE_NEG
                    continue

                # Check if trajectory segment crossed the finite counting boundary
                prev_pos = mem.last_pos
                crossed, cross_xy = _segments_intersect(prev_pos, cur_pos, p1, p2)
                # Confirmed tracks (or briefly occluded confirmed tracks) can trigger crossing
                can_count = trk.lifecycle in (TrackLifecycle.CONFIRMED, TrackLifecycle.OCCLUDED)
                if not can_count:
                    # Preserve last verified position through transient AMBIGUOUS overlaps so crossing is not dropped
                    if trk.lifecycle != TrackLifecycle.AMBIGUOUS:
                        mem.last_pos = cur_pos
                        mem.state = _CrossState.SIDE_POS if side_now >= 0 else _CrossState.SIDE_NEG
                    continue

                mem.last_pos = cur_pos
                if not crossed:
                    mem.state = _CrossState.SIDE_POS if side_now >= 0 else _CrossState.SIDE_NEG
                    continue

                disp = cur_pos - prev_pos
                if trk.speed_mps < line.min_crossing_speed_mps and float(np.linalg.norm(disp)) < 1e-4:
                    continue

                allowed, dir_label = self._direction_allowed(line, disp, side_now)
                if not allowed:
                    continue

                # Emit deterministic single count event & lock track_id on this line
                mem.state = _CrossState.LOCKED
                self._counted_ids[line.line_id].add(trk.track_id)
                self.counts_by_line[line.line_id] = self.counts_by_line.get(line.line_id, 0) + 1
                self.counts_by_lane[line.lane_id] = self.counts_by_lane.get(line.lane_id, 0) + 1
                self.counts_by_direction[dir_label] = self.counts_by_direction.get(dir_label, 0) + 1

                if self._last_crossing_s is not None and t_s > self._last_crossing_s:
                    self._inter_object_times_s.append(t_s - self._last_crossing_s)
                self._last_crossing_s = t_s
                self._recent_crossings_s.append(t_s)

                belt_spd = (
                    belt_motion.speed_mps
                    if belt_motion.validity in (ValidityStatus.VALID, ValidityStatus.LOW_CONFIDENCE)
                    else None
                )
                ev = CountEvent(
                    event_id=f"cnt-{uuid.uuid4().hex[:8]}",
                    timestamp_ns=timestamp_ns,
                    line_id=line.line_id,
                    lane_id=line.lane_id,
                    track_id=trk.track_id,
                    direction=dir_label,
                    crossing_pos_c=cross_xy,
                    object_speed_mps=float(trk.speed_mps),
                    belt_speed_mps=belt_spd,
                    validity=trk.validity,
                    calibration_version=self.calibration_version,
                )
                self.audit_history.append(ev)
                new_events.append(ev)

        return new_events

    def apply_audit_correction(
        self, line_id: str, lane_id: str, delta: int, reason: str, timestamp_ns: int
    ) -> CountEvent:
        """Record an explicit operator/auditor count adjustment without mutating past events."""
        self.counts_by_line[line_id] = max(0, self.counts_by_line.get(line_id, 0) + delta)
        self.counts_by_lane[lane_id] = max(0, self.counts_by_lane.get(lane_id, 0) + delta)
        ev = CountEvent(
            event_id=f"adj-{uuid.uuid4().hex[:8]}",
            timestamp_ns=timestamp_ns,
            line_id=line_id,
            lane_id=lane_id,
            track_id=-1,
            direction="correction",
            crossing_pos_c=(0.0, 0.0),
            object_speed_mps=0.0,
            belt_speed_mps=None,
            validity=ValidityStatus.VALID,
            calibration_version=self.calibration_version,
            audit_note=f"delta={delta}; {reason}",
        )
        self.audit_history.append(ev)
        return ev

    @property
    def throughput_opm(self) -> float:
        win_min = self.throughput_window_s / 60.0
        return float(len(self._recent_crossings_s) / max(win_min, 1e-6))

    @property
    def mean_inter_object_time_s(self) -> float | None:
        if not self._inter_object_times_s:
            return None
        return float(np.mean(self._inter_object_times_s))
