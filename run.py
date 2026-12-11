from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import uvicorn

cv2.setNumThreads(2)

from adapters.sources import ReplaySource, create_source
from app.pipeline import BeltSensePipeline
from app.server import create_app
from calibration.charuco import (
    calibrate_extrinsics_from_board,
    calibrate_intrinsics_from_images,
    generate_charuco_board,
)
from core.config import InstallationProfile, load_profile


def cmd_run(args: argparse.Namespace) -> None:
    profile = load_profile(args.profile) if args.profile else InstallationProfile()
    if args.source is not None:
        profile.camera.source = int(args.source) if args.source.isdigit() else args.source
    if args.mode:
        profile.runtime.ui_mode = args.mode

    pipeline = BeltSensePipeline(profile)
    if args.no_ui or not profile.runtime.enable_ui:
        source = create_source(profile.camera)
        source.open()
        writer: cv2.VideoWriter | None = None
        try:
            while True:
                pkt = source.read()
                if pkt is None:
                    break
                render_flag = bool(args.save_video)
                snap = pipeline.process_frame(pkt, render_ui_frame=render_flag)
                if args.save_video and snap.annotated_frame is not None:
                    if writer is None:
                        out_p = Path(args.save_video)
                        out_p.parent.mkdir(parents=True, exist_ok=True)
                        fh, fw = snap.annotated_frame.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*("mp4v" if out_p.suffix.lower() == ".mp4" else "MJPG"))
                        fps_out = profile.camera.target_fps if profile.camera.target_fps > 0 else 30.0
                        writer = cv2.VideoWriter(str(out_p), fourcc, fps_out, (fw, fh))
                    writer.write(snap.annotated_frame)
                if pkt.frame_id % 30 == 0:
                    obj_spds = [f"#{t.track_id}:{t.speed_mps:.2f}" for t in snap.tracks]
                    print(
                        f"frame={snap.frame_id} belt={snap.belt_motion.speed_mps:.3f}m/s "
                        f"({snap.belt_motion.validity.value}) objs={obj_spds} "
                        f"counts={snap.total_counts_by_line} lat={snap.diagnostics.latency_ms:.1f}ms"
                    )
        finally:
            if writer is not None:
                writer.release()
            source.close()
            pipeline.stop()
    else:
        app = create_app(pipeline, auto_start_pipeline=True)
        uvicorn.run(app, host=profile.runtime.ui_host, port=profile.runtime.ui_port, log_level="info")


def cmd_calibrate_board(args: argparse.Namespace) -> None:
    _, img = generate_charuco_board(
        squares_x=args.squares_x,
        squares_y=args.squares_y,
        square_length_m=args.square_m,
        marker_length_m=args.marker_m,
        output_path=args.out,
    )
    print(f"Saved ChArUco board ({img.shape[1]}x{img.shape[0]}) to {args.out}")


def cmd_calibrate(args: argparse.Namespace) -> None:
    imgs = [cv2.imread(str(p)) for p in sorted(Path(args.images_dir).glob("*.png"))]
    imgs += [cv2.imread(str(p)) for p in sorted(Path(args.images_dir).glob("*.jpg"))]
    imgs = [i for i in imgs if i is not None]
    K, dist, rmse, (w, h) = calibrate_intrinsics_from_images(
        imgs, squares_x=args.squares_x, squares_y=args.squares_y,
        square_length_m=args.square_m, marker_length_m=args.marker_m,
    )
    belt_img = cv2.imread(args.belt_image)
    if belt_img is None:
        raise FileNotFoundError(args.belt_image)
    roi = np.array([[40, 40], [w - 40, 40], [w - 40, h - 40], [40, h - 40]], dtype=np.float32)
    cal = calibrate_extrinsics_from_board(
        belt_img, K, dist, roi, squares_x=args.squares_x, squares_y=args.squares_y,
        square_length_m=args.square_m, marker_length_m=args.marker_m,
    )
    cal.save(args.out)
    print(f"Saved calibration to {args.out} | intr_rmse={rmse:.3f}px | extr_rmse={cal.reprojection_rmse_px:.3f}px | plane_rmse={cal.plane_rmse_m*1000:.2f}mm")


def cmd_replay(args: argparse.Namespace) -> None:
    profile = load_profile(args.profile) if args.profile else InstallationProfile()
    pipeline = BeltSensePipeline(profile)
    src = ReplaySource(args.dataset, realtime_throttle=False)
    src.open()
    t0 = time.perf_counter()
    n = 0
    last_snap = None
    try:
        while True:
            pkt = src.read()
            if pkt is None:
                break
            last_snap = pipeline.process_frame(pkt, render_ui_frame=False)
            n += 1
    finally:
        src.close()
        pipeline.stop()
    elapsed = time.perf_counter() - t0
    if last_snap is not None:
        print(
            f"Replayed {n} frames in {elapsed:.2f}s ({n / max(elapsed, 1e-6):.1f} FPS) | "
            f"Counts={last_snap.total_counts_by_line} | LastBelt={last_snap.belt_motion.speed_mps:.3f}m/s "
            f"({last_snap.belt_motion.validity.value})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="BeltSense APEX Industrial Conveyor Intelligence")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run live or video conveyor monitoring")
    p_run.add_argument("--profile", type=str, default="configs/profiles/tabletop_webcam.yaml")
    p_run.add_argument("--source", type=str, default=None, help="Override camera index, video path, or replay dir")
    p_run.add_argument("--mode", type=str, choices=["operator", "engineer"], default=None)
    p_run.add_argument("--no-ui", action="store_true")
    p_run.add_argument("--save-video", type=str, default=None, help="Optional path (.avi/.mp4) to save annotated HUD video in --no-ui mode")
    p_run.set_defaults(func=cmd_run)

    p_brd = sub.add_parser("calibrate-board", help="Generate printable ChArUco board")
    p_brd.add_argument("--out", type=str, default="assets/charuco_board.png")
    p_brd.add_argument("--squares-x", type=int, default=7)
    p_brd.add_argument("--squares-y", type=int, default=5)
    p_brd.add_argument("--square-m", type=float, default=0.04)
    p_brd.add_argument("--marker-m", type=float, default=0.028)
    p_brd.set_defaults(func=cmd_calibrate_board)

    p_cal = sub.add_parser("calibrate", help="Run ChArUco intrinsic + SE(3) extrinsic calibration")
    p_cal.add_argument("--images-dir", type=str, required=True)
    p_cal.add_argument("--belt-image", type=str, required=True)
    p_cal.add_argument("--out", type=str, default="configs/calibration/site.yaml")
    p_cal.add_argument("--squares-x", type=int, default=7)
    p_cal.add_argument("--squares-y", type=int, default=5)
    p_cal.add_argument("--square-m", type=float, default=0.04)
    p_cal.add_argument("--marker-m", type=float, default=0.028)
    p_cal.set_defaults(func=cmd_calibrate)

    p_rep = sub.add_parser("replay", help="Run deterministic dataset replay")
    p_rep.add_argument("--dataset", type=str, required=True)
    p_rep.add_argument("--profile", type=str, default="configs/profiles/tabletop_webcam.yaml")
    p_rep.set_defaults(func=cmd_replay)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
