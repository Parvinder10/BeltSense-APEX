"""Abstract plugin protocols for hardware sources, estimators, perceivers, and trackers."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from core.types import (
    CameraMotionEstimate,
    ConveyorMotionEstimate,
    FramePacket,
    MetricDetection,
    TrackedObject,
)


@runtime_checkable
class FrameSource(Protocol):
    """Hardware or replay source emitting timestamped FramePackets."""

    def open(self) -> None: ...
    def read(self) -> FramePacket | None: ...
    def close(self) -> None: ...
    @property
    def is_opened(self) -> bool: ...


@runtime_checkable
class CameraCompensatorProtocol(Protocol):
    """Estimates camera shake/shift and compensates frames or coordinates."""

    def estimate(self, gray: np.ndarray, belt_mask: np.ndarray) -> CameraMotionEstimate: ...
    def reset(self) -> None: ...


@runtime_checkable
class ConveyorMotionEstimatorProtocol(Protocol):
    """Estimates independent physical conveyor velocity in F_C."""

    def estimate(
        self,
        gray: np.ndarray,
        dt_s: float,
        belt_mask: np.ndarray,
        object_mask: np.ndarray,
        camera_motion: CameraMotionEstimate | None = None,
        encoder_delta_m: float | None = None,
    ) -> ConveyorMotionEstimate: ...

    def reset(self) -> None: ...


@runtime_checkable
class ObjectPerceiverProtocol(Protocol):
    """Class-agnostic detector/segmenter returning metric detections on F_C."""

    def perceive(
        self,
        frame_bgr: np.ndarray,
        belt_mask: np.ndarray,
        belt_velocity_mps: np.ndarray | None = None,
        dt_s: float = 0.0,
    ) -> tuple[list[MetricDetection], np.ndarray]: ...

    def reset(self) -> None: ...


@runtime_checkable
class MultiObjectTrackerProtocol(Protocol):
    """World-frame F_C multi-object tracker."""

    def update(
        self,
        detections: list[MetricDetection],
        timestamp_ns: int,
        dt_s: float,
        belt_motion: ConveyorMotionEstimate,
    ) -> list[TrackedObject]: ...

    def reset(self) -> None: ...
