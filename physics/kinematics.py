from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.config import ConveyorConfig
from core.types import ConveyorMotionEstimate, TrackedObject, ValidityStatus
from motion.conveyor_models import ConveyorKinematicsContext, build_kinematics_context


@dataclass(slots=True)
class LaneSpacingMetrics:
    lane_id: str
    object_count: int
    gaps_m: list[float]
    mean_gap_m: float | None
    spacing_cv: float | None


class PhysicsKinematicsEngine:
    """Computes physical kinematics, relative conveyor motion, and lane spacing in F_C."""

    def __init__(self, conv_cfg: ConveyorConfig, incline_deg: float = 0.0) -> None:
        self.conv_cfg = conv_cfg
        self.context: ConveyorKinematicsContext = build_kinematics_context(conv_cfg, incline_deg)

    def assign_lane(self, y_c: float) -> str:
        for lane in self.conv_cfg.lanes:
            if lane.y_min_m <= y_c <= lane.y_max_m:
                return lane.lane_id
        return self.conv_cfg.lanes[0].lane_id if self.conv_cfg.lanes else "lane_0"

    def enrich_tracks(
        self,
        tracks: list[TrackedObject],
        belt_motion: ConveyorMotionEstimate,
    ) -> list[LaneSpacingMetrics]:
        """Update track physical evidence and return lane-level spatial distribution metrics."""
        belt_usable = belt_motion.validity in (ValidityStatus.VALID, ValidityStatus.LOW_CONFIDENCE)
        axis = (
            belt_motion.direction_unit
            if (belt_usable and belt_motion.speed_mps > 0.03)
            else self.context.nominal_axis_c
        )
        perp = np.array([-axis[1], axis[0]], dtype=np.float64)

        by_lane: dict[str, list[TrackedObject]] = {lane.lane_id: [] for lane in self.conv_cfg.lanes}

        for trk in tracks:
            lane_id = self.assign_lane(float(trk.position_c[1]))
            by_lane.setdefault(lane_id, []).append(trk)

            v_long = float(np.dot(trk.velocity_c, axis))
            v_lat = float(np.dot(trk.velocity_c, perp))
            a_long = float(np.dot(trk.acceleration_c, axis))

            if belt_usable and trk.validity not in (
                ValidityStatus.TRACK_AMBIGUOUS,
                ValidityStatus.CAMERA_MOVED,
                ValidityStatus.CALIBRATION_INVALID,
            ):
                rel_v = trk.velocity_c - belt_motion.velocity_mps
                trk.relative_velocity_c = rel_v
                trk.relative_speed_mps = float(np.linalg.norm(rel_v))
                rel_long = float(np.dot(rel_v, axis))
            else:
                trk.relative_velocity_c = None
                trk.relative_speed_mps = None
                rel_long = None

            surf_flow = trk.evidence.get("surface_flow_c")
            surface_roll_diff: float | None = None
            rolling_cue = False
            if surf_flow is not None:
                sf_arr = np.asarray(surf_flow, dtype=np.float64)
                surface_roll_diff = float(np.linalg.norm(sf_arr - trk.velocity_c))
                rolling_cue = surface_roll_diff >= 0.12 and trk.hits >= 3

            trk.evidence.update(
                {
                    "lane_id": lane_id,
                    "v_longitudinal_mps": v_long,
                    "v_lateral_mps": v_lat,
                    "a_longitudinal_mps2": a_long,
                    "rel_longitudinal_mps": rel_long,
                    "incline_deg": self.context.incline_deg,
                    "surface_roll_diff_mps": surface_roll_diff,
                    "rolling_or_spinning_cue": rolling_cue,
                }
            )

        lane_metrics: list[LaneSpacingMetrics] = []
        for lane_id, items in by_lane.items():
            # Sort along conveyor axis
            ordered = sorted(items, key=lambda t: float(np.dot(t.position_c, axis)))
            gaps: list[float] = []
            for i in range(len(ordered) - 1):
                t1, t2 = ordered[i], ordered[i + 1]
                center_dist = float(np.dot(t2.position_c - t1.position_c, axis))
                clearance = center_dist - 0.5 * (t1.size_m[0] + t2.size_m[0])
                gaps.append(max(0.0, clearance))

            if gaps:
                mean_g = float(np.mean(gaps))
                std_g = float(np.std(gaps))
                cv = float(std_g / max(mean_g, 0.01)) if len(gaps) >= 2 else None
            else:
                mean_g = None
                cv = None
            lane_metrics.append(
                LaneSpacingMetrics(
                    lane_id=lane_id,
                    object_count=len(ordered),
                    gaps_m=gaps,
                    mean_gap_m=mean_g,
                    spacing_cv=cv,
                )
            )
        return lane_metrics
