from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable

logger = logging.getLogger("guardex.pipeline")

import cv2
import numpy as np

from adapters.sources import DatasetRecorder, create_source
from analytics.behavior import BehaviorAnalyzer
from analytics.counting import CountingEngine
from app.overlay import render_overlay
from calibration.geometry import CalibrationModel
from core.clocks import MonotonicClock
from core.config import InstallationProfile
from core.types import FramePacket, FrameTelemetrySnapshot
from diagnostics.health import AuditLogger, SelfDiagnosticsMonitor
from motion.camera_compensation import CameraMotionCompensator
from motion.conveyor_models import MechanismAwareConveyorEstimator
from perception.factory import create_perceiver
from physics.kinematics import PhysicsKinematicsEngine
from tracking.tracker import WorldFrameTracker


class BeltSensePipeline:
    """Thread-safe real-time & deterministic-replay orchestrator for BeltSense APEX."""

    def __init__(
        self,
        profile: InstallationProfile,
        calibration: CalibrationModel | None = None,
        on_snapshot: Callable[[FrameTelemetrySnapshot], None] | None = None,
    ) -> None:
        self.profile = profile
        self._proc_scale = float(profile.runtime.processing_scale)
        base_cal = calibration or CalibrationModel.from_config_fallback(
            profile.calibration, (profile.camera.width, profile.camera.height)
        )
        self.calibration = base_cal.scaled(self._proc_scale)
        self.on_snapshot = on_snapshot

        self.clock = MonotonicClock()
        self.camera_comp = CameraMotionCompensator(
            recalibration_shift_px=profile.motion.camera_recalibration_shift_px,
            vibration_warn_px=profile.motion.camera_vibration_warn_px,
        )
        self.conveyor_est = MechanismAwareConveyorEstimator(
            self.calibration, profile.motion, profile.conveyor
        )
        self.perceiver = create_perceiver(self.calibration, profile.perception)
        self.tracker = WorldFrameTracker(profile.tracking)
        self.kinematics = PhysicsKinematicsEngine(
            profile.conveyor, incline_deg=self.calibration.incline_deg
        )
        self.counting = CountingEngine(
            profile.conveyor, calibration_version=self.calibration.calibration_version
        )
        self.behavior = BehaviorAnalyzer(profile.analytics)
        self.diagnostics = SelfDiagnosticsMonitor(
            calibration_version=self.calibration.calibration_version
        )

        self._belt_mask: np.ndarray | None = None
        self._static_bg_mask: np.ndarray | None = None
        self._recorder = (
            DatasetRecorder(profile.runtime.record_output_dir)
            if profile.runtime.record_output_dir
            else None
        )
        self._audit = (
            AuditLogger(profile.runtime.audit_log_path)
            if profile.runtime.audit_log_path
            else None
        )

        # Async execution primitives
        self._queue: queue.Queue[FramePacket] = queue.Queue(
            maxsize=max(1, profile.runtime.queue_maxsize)
        )
        self._stop_event = threading.Event()
        self._cap_thread: threading.Thread | None = None
        self._proc_thread: threading.Thread | None = None
        self._snap_lock = threading.Lock()
        self._latest_snapshot: FrameTelemetrySnapshot | None = None
        self._ui_mode: str = profile.runtime.ui_mode
        self._last_frame_id: int | None = None
        self.frame_errors: int = 0

    def set_ui_mode(self, mode: str) -> None:
        if mode in ("operator", "engineer"):
            self._ui_mode = mode

    def get_latest_snapshot(self) -> FrameTelemetrySnapshot | None:
        with self._snap_lock:
            return self._latest_snapshot

    def reset(self) -> None:
        self.clock.reset()
        self.camera_comp.reset()
        self.conveyor_est.reset()
        self.perceiver.reset()
        self.tracker.reset()
        self.counting.reset()
        self.behavior.reset()
        self.diagnostics.reset()
        self._last_frame_id = None

    def _ensure_masks(self, shape_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        if self._belt_mask is None or self._belt_mask.shape != shape_hw:
            self._belt_mask = self.calibration.build_belt_mask(shape_hw)
            self._static_bg_mask = self.calibration.build_static_bg_mask(shape_hw)
        assert self._belt_mask is not None and self._static_bg_mask is not None
        return self._belt_mask, self._static_bg_mask

    def process_frame(
        self, packet: FramePacket, render_ui_frame: bool = True
    ) -> FrameTelemetrySnapshot:
        """Process a single timestamped frame deterministically end-to-end."""
        t0 = time.perf_counter()
        dt_s = self.clock.step_dt_s(packet.timestamp_ns)
        seq_gap = 0
        if self._last_frame_id is not None and packet.frame_id > self._last_frame_id + 1:
            seq_gap = packet.frame_id - self._last_frame_id - 1
        self._last_frame_id = packet.frame_id

        frame_bgr = packet.image
        if abs(self._proc_scale - 1.0) >= 1e-3:
            new_w = max(16, int(round(frame_bgr.shape[1] * self._proc_scale)))
            new_h = max(16, int(round(frame_bgr.shape[0] * self._proc_scale)))
            frame_bgr = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        h, w = frame_bgr.shape[:2]
        belt_mask, static_bg_mask = self._ensure_masks((h, w))
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        # 1. Camera motion estimation & compensation
        cam_motion = (
            self.camera_comp.estimate(gray, static_bg_mask)
            if self.profile.motion.enable_camera_compensation
            else self.camera_comp.estimate(gray, np.zeros_like(static_bg_mask))
        )

        # 2. Adaptive object-agnostic perception
        detections, object_mask = self.perceiver.perceive(frame_bgr, belt_mask, dt_s=dt_s)

        # 3. Independent markerless conveyor motion estimation
        belt_motion = self.conveyor_est.estimate(
            gray=gray,
            dt_s=dt_s,
            belt_mask=belt_mask,
            object_mask=object_mask,
            camera_motion=cam_motion,
            encoder_delta_m=packet.encoder_delta_m,
        )

        # 4. World-frame F_C multi-object tracking
        tracks = self.tracker.update(detections, packet.timestamp_ns, dt_s, belt_motion)

        # 5. Physical kinematics & lane spacing
        lane_metrics = self.kinematics.enrich_tracks(tracks, belt_motion)

        # 6. Event-based counting
        new_counts = self.counting.update(tracks, belt_motion, packet.timestamp_ns)

        # 7. Physics-aware behaviour analytics
        beh_events = self.behavior.analyze(tracks, belt_motion, lane_metrics, packet.timestamp_ns)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        diag = self.diagnostics.evaluate(
            gray=gray,
            belt_mask=belt_mask,
            object_mask=object_mask,
            dt_s=dt_s,
            process_latency_ms=latency_ms,
            camera_motion=cam_motion,
            belt_motion=belt_motion,
            tracks=tracks,
            sequence_gap=seq_gap,
            timestamp_ns=packet.timestamp_ns,
        )

        snap = FrameTelemetrySnapshot(
            frame_id=packet.frame_id,
            timestamp_ns=packet.timestamp_ns,
            belt_motion=belt_motion,
            camera_motion=cam_motion,
            detections=detections,
            tracks=tracks,
            new_counts=new_counts,
            total_counts_by_line=dict(self.counting.counts_by_line),
            total_counts_by_lane=dict(self.counting.counts_by_lane),
            throughput_opm=self.counting.throughput_opm,
            mean_inter_object_time_s=self.counting.mean_inter_object_time_s,
            behavior_events=beh_events,
            diagnostics=diag,
        )

        if render_ui_frame:
            snap.annotated_frame = render_overlay(
                frame_bgr, snap, self.calibration, self.profile, mode=self._ui_mode
            )

        if self._recorder is not None:
            self._recorder.write(packet)
        if self._audit is not None:
            self._audit.log_snapshot(snap)

        with self._snap_lock:
            self._latest_snapshot = snap
        if self.on_snapshot is not None:
            self.on_snapshot(snap)
        return snap

    def start_background(self) -> None:
        """Launch decoupled capture and processing threads with bounded queue backpressure."""
        if self._cap_thread is not None and self._cap_thread.is_alive():
            return
        self._stop_event.clear()
        source = create_source(self.profile.camera)
        source.open()

        def _capture_loop() -> None:
            try:
                while not self._stop_event.is_set():
                    pkt = source.read()
                    if pkt is None:
                        break
                    if self.profile.runtime.drop_stale_frames:
                        while self._queue.full():
                            try:
                                self._queue.get_nowait()
                                self.diagnostics.record_queue_drops(1)
                            except queue.Empty:
                                break
                    try:
                        self._queue.put(pkt, timeout=0.2)
                    except queue.Full:
                        self.diagnostics.record_queue_drops(1)
            finally:
                source.close()
                self._stop_event.set()

        def _process_loop() -> None:
            while not (self._stop_event.is_set() and self._queue.empty()):
                try:
                    pkt = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                try:
                    self.process_frame(pkt, render_ui_frame=True)
                except Exception as exc:
                    self.frame_errors += 1
                    logger.warning("Recovered from frame %d processing error: %s", pkt.frame_id, exc)

        self._cap_thread = threading.Thread(target=_capture_loop, name="beltsense-capture", daemon=True)
        self._proc_thread = threading.Thread(target=_process_loop, name="beltsense-process", daemon=True)
        self._cap_thread.start()
        self._proc_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._cap_thread is not None:
            self._cap_thread.join(timeout=2.0)
        if self._proc_thread is not None:
            self._proc_thread.join(timeout=2.0)
        if self._recorder is not None:
            self._recorder.close()
        if self._audit is not None:
            self._audit.close()
