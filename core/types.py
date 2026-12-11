from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class ValidityStatus(str, Enum):
    """Explicit measurement trustworthiness and health states."""

    VALID = "VALID"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    UNKNOWN = "UNKNOWN"
    TRACK_AMBIGUOUS = "TRACK_AMBIGUOUS"
    CAMERA_MOVED = "CAMERA_MOVED"
    CALIBRATION_INVALID = "CALIBRATION_INVALID"
    TRACK_LOST = "TRACK_LOST"


class ConveyorType(str, Enum):
    """Physical transport mechanism abstraction."""

    FLAT_BELT = "flat_belt"
    INCLINED_BELT = "inclined_belt"
    DECLINED_BELT = "declined_belt"
    ROLLER = "roller"
    POWERED_ROLLER = "powered_roller"
    SLAT = "slat"
    CHAIN = "chain"
    MODULAR_PLASTIC = "modular_plastic"
    CURVED = "curved"
    MULTI_SECTION = "multi_section"


class TrackLifecycle(str, Enum):
    """Multi-object track state machine states."""

    TENTATIVE = "TENTATIVE"
    CONFIRMED = "CONFIRMED"
    OCCLUDED = "OCCLUDED"
    AMBIGUOUS = "AMBIGUOUS"
    EXITED = "EXITED"
    TERMINATED = "TERMINATED"


class BehaviorState(str, Enum):
    """Physics-aware object and flow behaviour classification."""

    NORMAL = "NORMAL"
    SLIPPING = "SLIPPING"
    STALLED = "STALLED"
    DECELERATING = "DECELERATING"
    ACCELERATING = "ACCELERATING"
    ACCUMULATING = "ACCUMULATING"
    CONGESTION = "CONGESTION"
    IRREGULAR_SPACING = "IRREGULAR_SPACING"
    DIRECTION_REVERSAL = "DIRECTION_REVERSAL"
    COLLISION_SUSPECTED = "COLLISION_SUSPECTED"
    INDEPENDENT_MOTION = "INDEPENDENT_MOTION"


class AnomalySeverity(str, Enum):
    """Separates high-confidence measured anomalies from uncertain hypotheses."""

    MEASURED = "MEASURED"
    SUSPECTED = "SUSPECTED"


@dataclass(slots=True)
class FramePacket:
    """Timestamp-preserving frame container produced by camera/replay sources."""

    frame_id: int
    timestamp_ns: int
    image: np.ndarray
    source_id: str = "default"
    wall_time_s: float = 0.0
    sequence_gap: int = 0
    encoder_delta_m: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CameraMotionEstimate:
    """Camera jitter and shift estimate derived from static exterior anchors."""

    dx_px: float = 0.0
    dy_px: float = 0.0
    dtheta_rad: float = 0.0
    scale: float = 1.0
    homography: np.ndarray | None = None
    cumulative_shift_px: float = 0.0
    vibration_rms_px: float = 0.0
    inlier_count: int = 0
    inlier_ratio: float = 0.0
    status: ValidityStatus = ValidityStatus.VALID
    is_compensated: bool = False
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ConveyorMotionEstimate:
    """Independent physical conveyor motion estimate in conveyor coordinates F_C."""

    velocity_mps: np.ndarray  # shape (2,) [vx, vy] in m/s
    speed_mps: float
    direction_rad: float
    direction_unit: np.ndarray  # shape (2,)
    method: str
    validity: ValidityStatus
    confidence: float
    observability_score: float
    valid_features: int = 0
    spatial_coverage: float = 0.0
    fb_consistency_px: float = 0.0
    outlier_ratio: float = 0.0
    estimator_agreement: float = 1.0
    temporal_stability: float = 1.0
    section_id: str = "main"
    flow_vectors_px: list[tuple[float, float, float, float]] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MetricDetection:
    """Object-agnostic detection projected onto metric conveyor coordinates F_C."""

    detection_id: int
    contour_px: np.ndarray
    bbox_px: tuple[int, int, int, int]  # x, y, w, h
    centroid_c: np.ndarray  # shape (2,) meters
    base_polygon_c: np.ndarray  # shape (N, 2) meters
    obb_center_c: np.ndarray  # shape (2,) meters
    obb_size_m: tuple[float, float]  # (length_m, width_m)
    obb_yaw_rad: float
    confidence: float
    source_method: str
    category: str = "generic_object"
    mask: np.ndarray | None = None
    appearance_hist: np.ndarray | None = None
    is_merged_candidate: bool = False
    is_roi_clipped: bool = False
    surface_flow_c: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class TrackedObject:
    """Persistent world-frame object state in F_C."""

    track_id: int
    lifecycle: TrackLifecycle
    validity: ValidityStatus
    position_c: np.ndarray  # (2,) meters
    velocity_c: np.ndarray  # (2,) m/s
    acceleration_c: np.ndarray  # (2,) m/s^2
    speed_mps: float
    direction_rad: float
    relative_velocity_c: np.ndarray | None
    relative_speed_mps: float | None
    size_m: tuple[float, float]
    yaw_rad: float
    confidence: float
    age_frames: int
    hits: int
    misses: int
    behavior_state: BehaviorState = BehaviorState.NORMAL
    ambiguous_group_ids: list[int] = field(default_factory=list)
    trajectory_c: list[tuple[float, float, float]] = field(default_factory=list)  # (t_s, x, y)
    last_bbox_px: tuple[int, int, int, int] = (0, 0, 0, 0)
    last_polygon_c: np.ndarray | None = None
    category: str = "generic_object"
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CountEvent:
    """Deterministic boundary crossing event with full audit metadata."""

    event_id: str
    timestamp_ns: int
    line_id: str
    lane_id: str
    track_id: int
    direction: str
    crossing_pos_c: tuple[float, float]
    object_speed_mps: float
    belt_speed_mps: float | None
    validity: ValidityStatus
    calibration_version: str
    audit_note: str = ""


@dataclass(slots=True)
class BehaviorEvent:
    """Measured or suspected physics anomaly event."""

    event_id: str
    timestamp_ns: int
    track_id: int | None
    zone_id: str
    behavior: BehaviorState
    severity: AnomalySeverity
    confidence: float
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DiagnosticReport:
    """Self-diagnostics and observability snapshot."""

    timestamp_ns: int
    overall_status: ValidityStatus
    image_quality_score: float
    blur_laplacian: float
    brightness_mean: float
    texture_score: float
    occlusion_ratio: float
    camera_status: ValidityStatus
    belt_status: ValidityStatus
    fps: float
    latency_ms: float
    capture_queue_drops: int
    timestamp_jitter_ms: float
    cpu_percent: float
    memory_mb: float
    gpu_memory_mb: float | None
    calibration_version: str
    active_warnings: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FrameTelemetrySnapshot:
    """Complete immutable output for a processed frame."""

    frame_id: int
    timestamp_ns: int
    belt_motion: ConveyorMotionEstimate
    camera_motion: CameraMotionEstimate
    detections: list[MetricDetection]
    tracks: list[TrackedObject]
    new_counts: list[CountEvent]
    total_counts_by_line: dict[str, int]
    total_counts_by_lane: dict[str, int]
    throughput_opm: float
    mean_inter_object_time_s: float | None
    behavior_events: list[BehaviorEvent]
    diagnostics: DiagnosticReport
    annotated_frame: np.ndarray | None = None
