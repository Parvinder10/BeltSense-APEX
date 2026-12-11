from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.sources import DatasetRecorder, OpenCVCameraSource
from core.config import CameraSourceConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Record timestamped conveyor dataset for deterministic replay.")
    parser.add_argument("--source", type=str, default="0", help="Camera index or video file path")
    parser.add_argument("--out", type=str, default="experiments/demo_capture", help="Output dataset directory")
    parser.add_argument("--seconds", type=float, default=15.0, help="Recording duration in seconds")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()

    src_val: int | str = int(args.source) if args.source.isdigit() else args.source
    cam = OpenCVCameraSource(
        CameraSourceConfig(source=src_val, width=args.width, height=args.height, target_fps=args.fps)
    )
    rec = DatasetRecorder(args.out)
    cam.open()
    rec.open()
    t0 = time.monotonic()
    count = 0
    try:
        while (time.monotonic() - t0) < args.seconds:
            pkt = cam.read()
            if pkt is None:
                break
            rec.write(pkt)
            count += 1
    finally:
        cam.close()
        rec.close()
    print(f"Recorded {count} frames to {args.out}")


if __name__ == "__main__":
    main()
