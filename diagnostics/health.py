from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any

import cv2
import numpy as np
import psutil

from core.types import (
    BehaviorEvent,
    CameraMotionEstimate,
    ConveyorMotionEstimate,
    DiagnosticReport,
    FrameTelemetrySnapshot,
    TrackedObject,
    TrackLifecycle,
    ValidityStatus,
)


_SHARED_GPU_LOCK = threading.Lock()
_SHARED_GPU_POLL_T: float = 0.0
_SHARED_GPU_MB: float | None = None
_SHARED_GPU_POLLING: bool = False


class SelfDiagnosticsMonitor:
    """Evaluates image quality, timing jitter, tracking integrity, resource usage,
    and synthesizes an explainable measurement validity status.
    """

    def __init__(self, calibration_version: str = "uncalibrated-v0") -> None:
        self.calibration_version = calibration_version
        self._proc = psutil.Process(os.getpid())
        self._dt_hist: deque[float] = deque(maxlen=60)
        self._lat_hist: deque[float] = deque(maxlen=60)
        self._total_drops: int = 0

    def reset(self) -> None:
        self._dt_hist.clear()
        self._lat_hist.clear()
        self._total_drops = 0

    def record_queue_drops(self, drops: int) -> None:
        self._total_drops += max(0, drops)

    def _poll_gpu_mem_mb(self) -> float | None:
        global _SHARED_GPU_POLL_T, _SHARED_GPU_MB, _SHARED_GPU_POLLING
        now = time.monotonic()
        with _SHARED_GPU_LOCK:
            if (now - _SHARED_GPU_POLL_T) >= 10.0 and not _SHARED_GPU_POLLING:
                _SHARED_GPU_POLL_T = now
                _SHARED_GPU_POLLING = True

                def _worker() -> None:
                    global _SHARED_GPU_MB, _SHARED_GPU_POLLING
                    try:
                        res = subprocess.run(
                            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                            capture_output=True,
                            text=True,
                            timeout=1.5,
                            check=False,
                        )
                        if res.returncode == 0 and res.stdout.strip():
                            _SHARED_GPU_MB = float(res.stdout.strip().splitlines()[0])
                    except Exception:
                        pass
                    finally:
                        _SHARED_GPU_POLLING = False

                threading.Thread(target=_worker, name="beltsense-gpu-poll", daemon=True).start()
            return _SHARED_GPU_MB

    def evaluate(
        self,
        gray: np.ndarray,
        belt_mask: np.ndarray,
        object_mask: np.ndarray,
        dt_s: float,
        process_latency_ms: float,
        camera_motion: CameraMotionEstimate,
        belt_motion: ConveyorMotionEstimate,
        tracks: list[TrackedObject],
        sequence_gap: int = 0,
        timestamp_ns: int = 0,
    ) -> DiagnosticReport:
        if dt_s > 0:
            self._dt_hist.append(dt_s)
        self._lat_hist.append(process_latency_ms)

        # 1. Image quality metrics inside belt ROI
        belt_bool = belt_mask > 0
        if np.any(belt_bool):
            brightness = float(np.mean(gray[belt_bool]))
            lap = cv2.Laplacian(gray, cv2.CV_32F)
            blur_lap = float(np.var(lap[belt_bool]))
            # Texture density on unoccluded belt
            unocc = belt_bool & (object_mask == 0)
            if np.count_nonzero(unocc) > 100:
                gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
                texture_score = float(np.mean(np.hypot(gx[unocc], gy[unocc])))
            else:
                texture_score = 0.0
            occ_ratio = float(np.count_nonzero(belt_bool & (object_mask > 0)) / max(np.count_nonzero(belt_bool), 1))
        else:
            brightness = float(np.mean(gray))
            blur_lap = float(np.var(cv2.Laplacian(gray, cv2.CV_32F)))
            texture_score = 0.0
            occ_ratio = 0.0

        # Quality score [0, 1]
        blur_q = float(np.clip(blur_lap / 80.0, 0.0, 1.0))
        bright_q = 1.0 if 35.0 <= brightness <= 220.0 else float(np.clip(1.0 - abs(brightness - 127.0) / 127.0, 0.1, 0.7))
        img_q = float(0.65 * blur_q + 0.35 * bright_q)

        # 2. Timing & throughput
        fps = float(1.0 / np.mean(self._dt_hist)) if self._dt_hist else 0.0
        if len(self._dt_hist) >= 3:
            med_dt = float(np.median(self._dt_hist))
            jitter_ms = float(np.std(np.asarray(self._dt_hist) - med_dt) * 1000.0)
        else:
            jitter_ms = 0.0

        # 3. Warnings & overall trust classification
        warnings: list[str] = []
        if camera_motion.status in (ValidityStatus.CAMERA_MOVED, ValidityStatus.CALIBRATION_INVALID):
            warnings.append(f"Camera shifted {camera_motion.cumulative_shift_px:.1f} px; recalibration required")
        elif camera_motion.vibration_rms_px > 2.0:
            warnings.append(f"High camera vibration ({camera_motion.vibration_rms_px:.2f} px RMS)")

        if blur_lap < 25.0:
            warnings.append(f"Low image sharpness / motion blur (Laplacian var={blur_lap:.1f})")
        if brightness < 25.0 or brightness > 235.0:
            warnings.append(f"Poor exposure (mean={brightness:.1f})")
        if occ_ratio > 0.78:
            warnings.append(f"Excessive belt occlusion ({occ_ratio * 100:.0f}%)")
        if belt_motion.validity == ValidityStatus.UNKNOWN:
            warnings.append("Conveyor speed unobservable (low belt texture or full occlusion)")
        elif belt_motion.validity == ValidityStatus.LOW_CONFIDENCE:
            warnings.append(f"Conveyor speed low confidence ({belt_motion.confidence:.2f})")
        if jitter_ms > 15.0:
            warnings.append(f"Timestamp jitter elevated ({jitter_ms:.1f} ms)")
        if sequence_gap > 0 or self._total_drops > 0:
            warnings.append(f"Frame drops detected (gap={sequence_gap}, queue_drops={self._total_drops})")

        has_ambig = any(t.lifecycle == TrackLifecycle.AMBIGUOUS for t in tracks)
        has_lost = any(t.validity == ValidityStatus.TRACK_LOST for t in tracks)
        if has_ambig:
            warnings.append("Touching/merged track ambiguity active")
        if has_lost:
            warnings.append("One or more confirmed tracks coasting/lost")

        # Priority hierarchy for overall status
        if camera_motion.status in (ValidityStatus.CAMERA_MOVED, ValidityStatus.CALIBRATION_INVALID):
            overall = camera_motion.status
        elif belt_motion.validity == ValidityStatus.UNKNOWN and not tracks:
            overall = ValidityStatus.UNKNOWN
        elif has_ambig:
            overall = ValidityStatus.TRACK_AMBIGUOUS
        elif has_lost:
            overall = ValidityStatus.TRACK_LOST
        elif (
            belt_motion.validity in (ValidityStatus.LOW_CONFIDENCE, ValidityStatus.UNKNOWN)
            or img_q < 0.45
            or occ_ratio > 0.80
        ):
            overall = ValidityStatus.LOW_CONFIDENCE
        else:
            overall = ValidityStatus.VALID

        cpu_pct = float(self._proc.cpu_percent(interval=None))
        mem_mb = float(self._proc.memory_info().rss / (1024 * 1024))

        return DiagnosticReport(
            timestamp_ns=timestamp_ns,
            overall_status=overall,
            image_quality_score=img_q,
            blur_laplacian=blur_lap,
            brightness_mean=brightness,
            texture_score=texture_score,
            occlusion_ratio=occ_ratio,
            camera_status=camera_motion.status,
            belt_status=belt_motion.validity,
            fps=fps,
            latency_ms=float(process_latency_ms),
            capture_queue_drops=self._total_drops,
            timestamp_jitter_ms=jitter_ms,
            cpu_percent=cpu_pct,
            memory_mb=mem_mb,
            gpu_memory_mb=self._poll_gpu_mem_mb(),
            calibration_version=self.calibration_version,
            active_warnings=warnings,
            evidence={
                "belt_method": belt_motion.method,
                "belt_confidence": belt_motion.confidence,
                "belt_observability": belt_motion.observability_score,
                "belt_valid_features": belt_motion.valid_features,
                "belt_spatial_coverage": belt_motion.spatial_coverage,
                "belt_fb_error_px": belt_motion.fb_consistency_px,
                "belt_outlier_ratio": belt_motion.outlier_ratio,
                "belt_estimator_agreement": belt_motion.estimator_agreement,
                "camera_shift_px": camera_motion.cumulative_shift_px,
                "camera_vib_rms_px": camera_motion.vibration_rms_px,
            },
        )


class AuditLogger:
    """Structured JSONL audit log capturing every measurement, validity, and anomaly."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open("a", encoding="utf-8")

    def log_snapshot(self, snap: FrameTelemetrySnapshot) -> None:
        record: dict[str, Any] = {
            "frame_id": snap.frame_id,
            "timestamp_ns": snap.timestamp_ns,
            "calibration_version": snap.diagnostics.calibration_version,
            "overall_validity": snap.diagnostics.overall_status.value,
            "belt": {
                "speed_mps": round(snap.belt_motion.speed_mps, 4),
                "velocity_mps": [round(float(v), 4) for v in snap.belt_motion.velocity_mps],
                "method": snap.belt_motion.method,
                "validity": snap.belt_motion.validity.value,
                "confidence": round(snap.belt_motion.confidence, 3),
                "observability": round(snap.belt_motion.observability_score, 3),
            },
            "tracks": [
                {
                    "id": t.track_id,
                    "lifecycle": t.lifecycle.value,
                    "validity": t.validity.value,
                    "pos_c": [round(float(t.position_c[0]), 4), round(float(t.position_c[1]), 4)],
                    "speed_mps": round(t.speed_mps, 4),
                    "rel_speed_mps": round(t.relative_speed_mps, 4) if t.relative_speed_mps is not None else None,
                    "behavior": t.behavior_state.value,
                }
                for t in snap.tracks
            ],
            "counts_by_line": snap.total_counts_by_line,
            "new_count_events": [e.event_id for e in snap.new_counts],
            "behavior_events": [
                {
                    "id": b.event_id,
                    "track_id": b.track_id,
                    "behavior": b.behavior.value,
                    "severity": b.severity.value,
                    "confidence": round(b.confidence, 3),
                    "evidence": b.evidence,
                }
                for b in snap.behavior_events
            ],
        }
        self._fp.write(json.dumps(record) + "\n")
        self._fp.flush()

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None
