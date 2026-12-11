from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

from core.types import ConveyorType


class CameraSourceConfig(BaseModel):
    kind: Literal["opencv", "video", "replay", "synthetic"] = "video"
    source: str | int = 0
    width: int = 1280
    height: int = 720
    target_fps: float = 30.0
    loop_video: bool = False
    realtime_throttle: bool = True
    rolling_shutter_readout_ms: float = 0.0
    exposure_ms: float | None = None


class CalibrationConfig(BaseModel):
    calibration_file: str | None = None
    version: str = "uncalibrated-v0"
    belt_roi_px: list[list[float]] = Field(
        default_factory=lambda: [[100, 120], [1180, 120], [1180, 620], [100, 620]]
    )
    static_bg_rois_px: list[list[list[float]]] = Field(default_factory=list)
    pixels_per_meter_fallback: float = 1000.0
    belt_width_m: float = 0.50
    belt_length_m: float = 1.20
    incline_deg: float = 0.0


class CountingLineConfig(BaseModel):
    line_id: str = "main_gate"
    lane_id: str = "lane_0"
    p1_c: tuple[float, float] = (0.60, -0.35)
    p2_c: tuple[float, float] = (0.60, 0.35)
    permitted_direction: Literal["positive_x", "negative_x", "bidirectional", "normal_pos", "normal_neg"] = "positive_x"
    min_crossing_speed_mps: float = 0.02


class LaneConfig(BaseModel):
    lane_id: str = "lane_0"
    y_min_m: float = -0.35
    y_max_m: float = 0.35


class ConveyorConfig(BaseModel):
    conveyor_type: ConveyorType = ConveyorType.FLAT_BELT
    nominal_direction_c: tuple[float, float] = (1.0, 0.0)
    max_expected_speed_mps: float = 3.0
    slat_pitch_m: float | None = None
    roller_rois_px: list[list[list[float]]] = Field(default_factory=list)
    lanes: list[LaneConfig] = Field(default_factory=lambda: [LaneConfig()])
    counting_lines: list[CountingLineConfig] = Field(default_factory=lambda: [CountingLineConfig()])


class MotionEstimatorConfig(BaseModel):
    method: Literal["multi_region_lk", "phase_corr", "hybrid_consensus", "dense_dis", "encoder"] = "hybrid_consensus"
    grid_rows: int = 3
    grid_cols: int = 4
    max_features_per_cell: int = 40
    fb_max_error_px: float = 1.2
    min_valid_features: int = 12
    min_spatial_coverage: float = 0.25
    ransac_residual_mps: float = 0.04
    min_inlier_ratio: float = 0.45
    temporal_ema_alpha: float = 0.35
    enable_camera_compensation: bool = True
    camera_recalibration_shift_px: float = 15.0
    camera_vibration_warn_px: float = 2.0


class PerceptionConfig(BaseModel):
    method: Literal["hybrid_classical", "onnx_generic", "hybrid_fused"] = "hybrid_classical"
    min_area_m2: float = 0.0008
    max_area_m2: float = 1.5
    min_area_px: int = 120
    bg_history: int = 300
    bg_var_threshold: float = 20.0
    shadow_suppression: bool = True
    enable_motion_discovery: bool = True
    enable_watershed_split: bool = True
    watershed_min_peak_dist_m: float = 0.035
    onnx_model_path: str | None = None
    onnx_conf_threshold: float = 0.35
    onnx_iou_threshold: float = 0.45
    onnx_input_size: int = 640
    use_gpu: bool = True


class TrackingConfig(BaseModel):
    max_age_frames: int = 15
    min_hits_confirm: int = 3
    max_assoc_distance_m: float = 0.14
    min_iou_assoc: float = 0.05
    process_noise_pos: float = 0.004
    process_noise_vel: float = 0.08
    process_noise_acc: float = 0.40
    measurement_noise_pos: float = 0.006
    belt_prior_weight: float = 0.35
    appearance_weight: float = 0.25
    ambiguity_overlap_margin_m: float = 0.03


class AnalyticsConfig(BaseModel):
    slip_speed_threshold_mps: float = 0.06
    stall_speed_threshold_mps: float = 0.025
    min_belt_moving_speed_mps: float = 0.05
    reversal_speed_threshold_mps: float = -0.04
    accel_spike_mps2: float = 2.5
    congestion_min_objects: int = 3
    congestion_max_spacing_m: float = 0.06
    irregular_spacing_cv_threshold: float = 0.65
    persistence_frames: int = 5


class RuntimeConfig(BaseModel):
    profile: Literal["edge_cpu", "gpu_balanced", "high_accuracy"] = "gpu_balanced"
    queue_maxsize: int = 4
    drop_stale_frames: bool = True
    processing_scale: float = 1.0
    enable_ui: bool = True
    ui_host: str = "127.0.0.1"
    ui_port: int = 8080
    ui_mode: Literal["operator", "engineer"] = "engineer"
    record_output_dir: str | None = None
    audit_log_path: str | None = None

    @field_validator("processing_scale")
    @classmethod
    def _validate_scale(cls, v: float) -> float:
        if not (0.2 <= v <= 1.0):
            raise ValueError("processing_scale must be between 0.2 and 1.0")
        return v


class InstallationProfile(BaseModel):
    """Complete installation profile decoupling hardware, site geometry, and algorithms."""

    profile_name: str = "default_tabletop"
    camera: CameraSourceConfig = Field(default_factory=CameraSourceConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    conveyor: ConveyorConfig = Field(default_factory=ConveyorConfig)
    motion: MotionEstimatorConfig = Field(default_factory=MotionEstimatorConfig)
    perception: PerceptionConfig = Field(default_factory=PerceptionConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    analytics: AnalyticsConfig = Field(default_factory=AnalyticsConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)


def load_profile(path: str | Path) -> InstallationProfile:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    return InstallationProfile.model_validate(raw)


def save_profile(profile: InstallationProfile, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(profile.model_dump(mode="json"), f, sort_keys=False)
