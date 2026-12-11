from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2

from core.config import CameraSourceConfig
from core.types import FramePacket


class OpenCVCameraSource:
    """Adapter for USB webcams, RTSP streams, or video files via OpenCV."""

    def __init__(self, cfg: CameraSourceConfig, source_id: str = "opencv_cam") -> None:
        self.cfg = cfg
        self.source_id = source_id
        self._cap: cv2.VideoCapture | None = None
        self._frame_idx: int = 0
        self._is_file = isinstance(cfg.source, str) and Path(cfg.source).exists()
        self._last_read_wall: float | None = None

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def open(self) -> None:
        src = int(self.cfg.source) if isinstance(self.cfg.source, int) else self.cfg.source
        self._cap = cv2.VideoCapture(src)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open camera/video source: {self.cfg.source}")
        if not self._is_file:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.cfg.width))
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.cfg.height))
            self._cap.set(cv2.CAP_PROP_FPS, float(self.cfg.target_fps))
        self._frame_idx = 0
        self._last_read_wall = None

    def read(self) -> FramePacket | None:
        if self._cap is None or not self._cap.isOpened():
            return None

        if self._is_file and self.cfg.realtime_throttle and self.cfg.target_fps > 0:
            now = time.perf_counter()
            if self._last_read_wall is not None:
                min_dt = 1.0 / self.cfg.target_fps
                rem = min_dt - (now - self._last_read_wall)
                if rem > 0:
                    time.sleep(rem)
            self._last_read_wall = time.perf_counter()

        ok, frame = self._cap.read()
        if not ok:
            if self._is_file and self.cfg.loop_video:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
            if not ok:
                return None

        self._frame_idx += 1
        if self._is_file:
            pos_ms = self._cap.get(cv2.CAP_PROP_POS_MSEC)
            if pos_ms and pos_ms > 0:
                ts_ns = int(round(pos_ms * 1e6))
            else:
                fps = self.cfg.target_fps if self.cfg.target_fps > 0 else 30.0
                ts_ns = int(round((self._frame_idx / fps) * 1e9))
        else:
            ts_ns = time.monotonic_ns()

        return FramePacket(
            frame_id=self._frame_idx,
            timestamp_ns=ts_ns,
            wall_time_s=time.time(),
            image=frame,
            source_id=self.source_id,
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class ReplaySource:
    """Deterministic frame+timestamp+encoder dataset player for reproducible evaluation."""

    def __init__(self, dataset_dir: str | Path, realtime_throttle: bool = False) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.realtime_throttle = realtime_throttle
        self._records: list[dict[str, Any]] = []
        self._idx = 0
        self._opened = False
        self._prev_ts_ns: int | None = None
        self._prev_wall: float | None = None

    @property
    def is_opened(self) -> bool:
        return self._opened

    def open(self) -> None:
        manifest = self.dataset_dir / "frames.jsonl"
        if not manifest.exists():
            raise FileNotFoundError(f"Replay manifest not found: {manifest}")
        self._records = []
        with manifest.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self._records.append(json.loads(line))
        self._idx = 0
        self._opened = True
        self._prev_ts_ns = None
        self._prev_wall = None

    def read(self) -> FramePacket | None:
        if not self._opened or self._idx >= len(self._records):
            return None
        rec = self._records[self._idx]
        self._idx += 1

        ts_ns = int(rec["timestamp_ns"])
        if self.realtime_throttle and self._prev_ts_ns is not None and self._prev_wall is not None:
            target_dt = max(0.0, (ts_ns - self._prev_ts_ns) * 1e-9)
            elapsed = time.perf_counter() - self._prev_wall
            if target_dt > elapsed:
                time.sleep(target_dt - elapsed)
        self._prev_ts_ns = ts_ns
        self._prev_wall = time.perf_counter()

        img_path = self.dataset_dir / rec["image_relpath"]
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to load replay frame: {img_path}")

        return FramePacket(
            frame_id=int(rec["frame_id"]),
            timestamp_ns=ts_ns,
            wall_time_s=float(rec.get("wall_time_s", 0.0)),
            image=img,
            source_id=f"replay:{self.dataset_dir.name}",
            encoder_delta_m=rec.get("encoder_delta_m"),
            metadata=rec.get("metadata", {}),
        )

    def close(self) -> None:
        self._opened = False


class DatasetRecorder:
    """Records synchronized raw frames, timestamps, and optional ground-truth metadata."""

    def __init__(self, output_dir: str | Path, image_ext: str = ".png") -> None:
        self.output_dir = Path(output_dir)
        self.frames_dir = self.output_dir / "frames"
        self.image_ext = image_ext
        self._manifest_file: Any = None

    def open(self) -> None:
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self._manifest_file = (self.output_dir / "frames.jsonl").open("w", encoding="utf-8")

    def write(self, packet: FramePacket, extra_metadata: dict[str, Any] | None = None) -> None:
        if self._manifest_file is None:
            self.open()
        rel = f"frames/frame_{packet.frame_id:06d}{self.image_ext}"
        cv2.imwrite(str(self.output_dir / rel), packet.image)
        meta = dict(packet.metadata)
        if extra_metadata:
            meta.update(extra_metadata)
        rec = {
            "frame_id": packet.frame_id,
            "timestamp_ns": packet.timestamp_ns,
            "wall_time_s": packet.wall_time_s,
            "image_relpath": rel,
            "encoder_delta_m": packet.encoder_delta_m,
            "metadata": meta,
        }
        self._manifest_file.write(json.dumps(rec) + "\n")

    def close(self) -> None:
        if self._manifest_file is not None:
            self._manifest_file.close()
            self._manifest_file = None


def create_source(cfg: CameraSourceConfig) -> OpenCVCameraSource | ReplaySource:
    if cfg.kind == "replay":
        return ReplaySource(str(cfg.source), realtime_throttle=cfg.realtime_throttle)
    if isinstance(cfg.source, str) and (Path(cfg.source) / "frames.jsonl").exists():
        return ReplaySource(cfg.source, realtime_throttle=cfg.realtime_throttle)
    return OpenCVCameraSource(cfg)
