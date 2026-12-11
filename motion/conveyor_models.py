from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibration.geometry import CalibrationModel
from core.config import ConveyorConfig, MotionEstimatorConfig
from core.types import ConveyorMotionEstimate, ConveyorType, ValidityStatus
from motion.conveyor_estimator import MarkerlessConveyorEstimator


@dataclass
class ConveyorKinematicsContext:
    """Mechanism-specific physical parameters exposed to tracking and behaviour analytics."""

    conveyor_type: ConveyorType
    nominal_axis_c: np.ndarray
    incline_deg: float
    gravity_along_belt_mps2: float
    expects_independent_surface_motion: bool
    supports_belt_velocity_prior: bool


def build_kinematics_context(conv_cfg: ConveyorConfig, incline_deg: float = 0.0) -> ConveyorKinematicsContext:
    axis = np.asarray(conv_cfg.nominal_direction_c, dtype=np.float64)
    n = float(np.linalg.norm(axis))
    axis = axis / n if n > 1e-6 else np.array([1.0, 0.0])
    g_along = -9.80665 * float(np.sin(np.deg2rad(incline_deg)))

    ctype = conv_cfg.conveyor_type
    # Passive gravity roller conveyors have no independent powered belt speed unless roller ROIs are powered
    expects_surface = ctype != ConveyorType.ROLLER
    supports_prior = ctype in (
        ConveyorType.FLAT_BELT,
        ConveyorType.INCLINED_BELT,
        ConveyorType.DECLINED_BELT,
        ConveyorType.SLAT,
        ConveyorType.CHAIN,
        ConveyorType.MODULAR_PLASTIC,
    )
    return ConveyorKinematicsContext(
        conveyor_type=ctype,
        nominal_axis_c=axis,
        incline_deg=incline_deg,
        gravity_along_belt_mps2=g_along,
        expects_independent_surface_motion=expects_surface,
        supports_belt_velocity_prior=supports_prior,
    )


class MechanismAwareConveyorEstimator:
    """Wraps MarkerlessConveyorEstimator with conveyor-type semantics."""

    def __init__(
        self,
        calibration: CalibrationModel,
        motion_cfg: MotionEstimatorConfig,
        conveyor_cfg: ConveyorConfig,
    ) -> None:
        self.conv_cfg = conveyor_cfg
        self.context = build_kinematics_context(conveyor_cfg, calibration.incline_deg)
        self.estimator = MarkerlessConveyorEstimator(calibration, motion_cfg, conveyor_cfg)

    def reset(self) -> None:
        self.estimator.reset()

    def estimate(
        self,
        gray: np.ndarray,
        dt_s: float,
        belt_mask: np.ndarray,
        object_mask: np.ndarray,
        camera_motion=None,
        encoder_delta_m: float | None = None,
    ) -> ConveyorMotionEstimate:
        # For passive unpowered roller conveyors without roller sub-ROIs, surface velocity is unobservable
        if (
            self.conv_cfg.conveyor_type == ConveyorType.ROLLER
            and not self.conv_cfg.roller_rois_px
            and encoder_delta_m is None
        ):
            return ConveyorMotionEstimate(
                velocity_mps=np.zeros(2, dtype=np.float64),
                speed_mps=0.0,
                direction_rad=0.0,
                direction_unit=self.context.nominal_axis_c,
                method="gravity_roller_passive",
                validity=ValidityStatus.UNKNOWN,
                confidence=0.0,
                observability_score=0.0,
                evidence={"reason": "passive_roller_no_powered_surface"},
            )

        est = self.estimator.estimate(
            gray=gray,
            dt_s=dt_s,
            belt_mask=belt_mask,
            object_mask=object_mask,
            camera_motion=camera_motion,
            encoder_delta_m=encoder_delta_m,
        )
        est.evidence["conveyor_type"] = self.conv_cfg.conveyor_type.value
        return est
