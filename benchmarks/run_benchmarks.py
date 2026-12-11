from __future__ import annotations

from dataclasses import dataclass
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.pipeline import BeltSensePipeline
from calibration.geometry import CalibrationModel
from core.config import (
    AnalyticsConfig,
    ConveyorConfig,
    CountingLineConfig,
    InstallationProfile,
    LaneConfig,
    MotionEstimatorConfig,
    PerceptionConfig,
    RuntimeConfig,
    TrackingConfig,
)
from core.types import BehaviorState, FramePacket, ValidityStatus


@dataclass
class SimObj:
    obj_id: int
    x: float
    y: float
    vx: float
    shape: str
    size: tuple[float, float]
    color: tuple[int, int, int]
    yaw: float = 0.0
    crossed_gt: bool = False


def make_camera(angle_deg: float = 38.0, w: int = 640, h: int = 360) -> CalibrationModel:
    K = np.array([[520.0, 0.0, w * 0.5], [0.0, 520.0, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)
    if angle_deg <= 1.0:
        cam_pos = np.array([0.50, 0.0, 0.95], dtype=np.float64)
        target = np.array([0.50, 0.0, 0.0], dtype=np.float64)
        # Align top-down camera axes cleanly
        R = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        # Use standard orientation: +X_C right -> +X_cam
        R = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    else:
        rad = np.deg2rad(angle_deg)
        dist_cam = 1.05
        target = np.array([0.50, 0.0, 0.0], dtype=np.float64)
        cam_pos = np.array([0.50 - dist_cam * np.sin(rad), 0.0, dist_cam * np.cos(rad)], dtype=np.float64)
        z_cam = target - cam_pos
        z_cam /= np.linalg.norm(z_cam)
        x_cam = np.cross(z_cam, np.array([0.0, 0.0, 1.0]))
        x_cam /= np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)
        R = np.vstack([x_cam, y_cam, z_cam])
    t = -R @ cam_pos.reshape(3, 1)

    roi_c = np.array([[0.05, 0.24], [0.95, 0.24], [0.95, -0.24], [0.05, -0.24]], dtype=np.float64)
    tmp = CalibrationModel((w, h), K, dist, R, t, np.zeros((4, 2), dtype=np.float32))
    roi_px = tmp.project_conveyor_to_pixel(roi_c).astype(np.float32)
    return CalibrationModel((w, h), K, dist, R, t, roi_px, calibration_version=f"bench-{int(angle_deg)}deg")


def draw_obj(img: np.ndarray, cal: CalibrationModel, o: SimObj) -> None:
    if o.shape == "circle":
        ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        r = o.size[0] * 0.5
        pts = np.column_stack([o.x + r * np.cos(ang), o.y + r * np.sin(ang)])
    elif o.shape == "poly":
        l, w = o.size[0] * 0.5, o.size[1] * 0.5
        pts = np.array([[o.x - l, o.y - w * 0.7], [o.x + l * 0.8, o.y - w], [o.x + l, o.y + w * 0.6], [o.x - l * 0.6, o.y + w]])
    else:
        l, w = o.size[0] * 0.5, o.size[1] * 0.5
        c, s = np.cos(o.yaw), np.sin(o.yaw)
        local = np.array([[-l, -w], [l, -w], [l, w], [-l, w]])
        pts = (np.array([[c, -s], [s, c]]) @ local.T).T + np.array([o.x, o.y])
    px = np.round(cal.project_conveyor_to_pixel(pts)).astype(np.int32)
    cv2.fillPoly(img, [px], o.color)
    cv2.polylines(img, [px], True, (20, 20, 20), 1)


def run_scenario(
    name: str,
    cal: CalibrationModel,
    motion_cfg: MotionEstimatorConfig,
    n_frames: int = 90,
    dt: float = 1.0 / 30.0,
    belt_texture_mode: str = "textured",
    camera_shake_px: float = 0.0,
    camera_bump_frame: int | None = None,
    shadow_enabled: bool = False,
    lighting_ramp: bool = False,
    blur_sigma: float = 0.0,
    stop_start: bool = False,
    slip_and_stall: bool = False,
    touching_and_uneven: bool = False,
    overhead_occlusion: bool = False,
    speed_variation: bool = False,
    processing_scale: float = 1.0,
) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    w, h = cal.image_size
    if belt_texture_mode == "textured":
        belt_gray = cv2.GaussianBlur(rng.integers(45, 130, size=(650, 3500), dtype=np.uint8), (3, 3), 0.7)
    else:
        belt_gray = np.full((650, 3500), 95, dtype=np.uint8)
    belt_bgr = cv2.cvtColor(belt_gray, cv2.COLOR_GRAY2BGR)
    bg_tex = cv2.cvtColor(
        cv2.GaussianBlur(rng.integers(30, 190, size=(h, w), dtype=np.uint8), (3, 3), 0.7),
        cv2.COLOR_GRAY2BGR,
    )
    belt_mask = cal.build_belt_mask((h, w))
    H_c_to_px = cal.belt_plane_homography_c_to_px()

    line_x = 0.55
    profile = InstallationProfile(
        profile_name=name,
        conveyor=ConveyorConfig(
            lanes=[LaneConfig(lane_id="main", y_min_m=-0.25, y_max_m=0.25)],
            counting_lines=[
                CountingLineConfig(
                    line_id="gate_main", lane_id="main", p1_c=(line_x, -0.25), p2_c=(line_x, 0.25)
                )
            ],
        ),
        motion=motion_cfg,
        perception=PerceptionConfig(method="hybrid_classical", shadow_suppression=True),
        tracking=TrackingConfig(min_hits_confirm=3),
        analytics=AnalyticsConfig(persistence_frames=4),
        runtime=RuntimeConfig(processing_scale=processing_scale),
    )
    pipe = BeltSensePipeline(profile, calibration=cal)

    if slip_and_stall:
        objs = [
            SimObj(1, 0.14, 0.10, 0.50, "circle", (0.09, 0.09), (210, 180, 50)),
            SimObj(2, 0.14, -0.10, 0.24, "poly", (0.11, 0.09), (55, 140, 230)),   # slipping
            SimObj(3, 0.40, 0.00, 0.00, "rect", (0.10, 0.08), (185, 80, 180)),    # stalled
        ]
    elif touching_and_uneven:
        objs = [
            # Touching pair with slight pinch (two 9 cm diameter cans spaced 8.6 cm apart)
            SimObj(1, 0.14, 0.04, 0.50, "circle", (0.09, 0.09), (210, 180, 50)),
            SimObj(2, 0.226, 0.04, 0.50, "circle", (0.09, 0.09), (70, 200, 180)),
            # Unevenly spaced following objects
            SimObj(3, -0.02, 0.04, 0.50, "rect", (0.10, 0.08), (195, 130, 60), yaw=0.15),
            SimObj(4, -0.52, 0.04, 0.50, "poly", (0.11, 0.08), (60, 120, 230)),
        ]
    else:
        objs = [
            SimObj(1, 0.12, 0.09, 0.55, "rect", (0.11, 0.08), (195, 140, 65), yaw=0.25),
            SimObj(2, 0.18, -0.10, 0.55, "circle", (0.085, 0.085), (70, 195, 175)),
            SimObj(3, -0.25, 0.02, 0.55, "poly", (0.12, 0.09), (60, 120, 235)),
            SimObj(4, -0.60, -0.05, 0.55, "rect", (0.10, 0.09), (215, 200, 80), yaw=-0.4),
        ]

    belt_shift = 0.0
    belt_err_list: list[float] = []
    obj_err_list: list[float] = []
    latencies: list[float] = []
    cpu_samples: list[float] = []
    mem_samples: list[float] = []
    unknown_belt_frames = 0
    cam_moved_frames = 0
    beh_detected: set[str] = set()
    gt_crossings = 0

    t_wall_start = time.perf_counter()
    last_snap = None
    for k in range(n_frames):
        # Compute ground-truth belt speed
        if k < 5:
            v_belt = 0.0
        elif stop_start:
            if k < 30:
                v_belt = 0.55
            elif k < 55:
                v_belt = 0.0
            else:
                v_belt = 0.45
        elif speed_variation:
            if k < 30:
                v_belt = 0.35
            elif k < 60:
                v_belt = 0.72
            else:
                v_belt = 0.42
        elif slip_and_stall or touching_and_uneven:
            v_belt = 0.50
        else:
            v_belt = 0.55

        if k >= 5:
            belt_shift += v_belt * dt
            for o in objs:
                prev_x = o.x
                cur_vx = v_belt if (not slip_and_stall) else o.vx
                o.vx = cur_vx
                o.x += cur_vx * dt
                if not o.crossed_gt and prev_x < line_x <= o.x and 0.05 <= o.x <= 0.95:
                    o.crossed_gt = True
                    gt_crossings += 1

        A_tex_to_c = np.array(
            [[0.001, 0.0, -2.0 + belt_shift], [0.0, -0.001, 0.35], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        warped = cv2.warpPerspective(belt_bgr, H_c_to_px @ A_tex_to_c, (w, h))
        frame = bg_tex.copy()
        frame[belt_mask > 0] = warped[belt_mask > 0]

        if k >= 5:
            for o in objs:
                if 0.05 <= o.x <= 0.93:
                    draw_obj(frame, cal, o)
                    if shadow_enabled:
                        sh_c = np.array([[o.x - 0.08, o.y - 0.08], [o.x - 0.01, o.y - 0.08], [o.x - 0.01, o.y - 0.14], [o.x - 0.08, o.y - 0.14]])
                        sh_px = np.round(cal.project_conveyor_to_pixel(sh_c)).astype(np.int32)
                        smask = np.zeros((h, w), dtype=np.uint8)
                        cv2.fillPoly(smask, [sh_px], 255)
                        frame[smask > 0] = (frame[smask > 0].astype(np.float32) * 0.65).astype(np.uint8)

        if overhead_occlusion:
            # Stationary overhead sensor bridge/bar occluding x in [0.36, 0.45] across entire belt
            bar_c = np.array([[0.36, 0.25], [0.45, 0.25], [0.45, -0.25], [0.36, -0.25]])
            bar_px = np.round(cal.project_conveyor_to_pixel(bar_c)).astype(np.int32)
            cv2.fillPoly(frame, [bar_px], (45, 50, 55))

        if lighting_ramp:
            # Smooth then step lighting shift (0.65x dim -> 1.25x bright)
            gain = 0.70 if 25 <= k < 55 else (1.25 if k >= 55 else 1.0)
            frame = np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)

        if blur_sigma > 0:
            frame = cv2.GaussianBlur(frame, (5, 5), blur_sigma)

        sx = camera_shake_px * np.sin(k * 0.7) if camera_shake_px > 0 else 0.0
        sy = camera_shake_px * 0.7 * np.cos(k * 0.6) if camera_shake_px > 0 else 0.0
        if camera_bump_frame is not None and k >= camera_bump_frame:
            sx += 22.0
            sy += 8.0
        if sx != 0.0 or sy != 0.0:
            frame = cv2.warpAffine(frame, np.float32([[1, 0, sx], [0, 1, sy]]), (w, h), borderMode=cv2.BORDER_REFLECT)

        pkt = FramePacket(frame_id=k + 1, timestamp_ns=int((k + 1) * dt * 1e9), image=frame)
        snap = pipe.process_frame(pkt, render_ui_frame=False)
        last_snap = snap
        latencies.append(snap.diagnostics.latency_ms)
        cpu_samples.append(snap.diagnostics.cpu_percent)
        mem_samples.append(snap.diagnostics.memory_mb)

        if snap.belt_motion.validity == ValidityStatus.UNKNOWN:
            unknown_belt_frames += 1
        elif k >= 8 and (camera_bump_frame is None or k < camera_bump_frame):
            belt_err_list.append(abs(snap.belt_motion.speed_mps - v_belt))

        if snap.camera_motion.status == ValidityStatus.CAMERA_MOVED:
            cam_moved_frames += 1

        for be in snap.behavior_events:
            beh_detected.add(be.behavior.value)

        # Match confirmed active tracks in visible region to nearest GT object for speed MAE
        if k >= 10 and (camera_bump_frame is None or k < camera_bump_frame):
            vis_gt = [o for o in objs if 0.12 <= o.x <= 0.88]
            for trk in snap.tracks:
                if trk.hits >= 5 and vis_gt:
                    nearest = min(vis_gt, key=lambda g: float(np.hypot(g.x - trk.position_c[0], g.y - trk.position_c[1])))
                    if np.hypot(nearest.x - trk.position_c[0], nearest.y - trk.position_c[1]) < 0.08:
                        obj_err_list.append(abs(trk.speed_mps - abs(nearest.vx)))

    total_wall = time.perf_counter() - t_wall_start
    pred_count = last_snap.total_counts_by_line["gate_main"] if last_snap else 0
    id_sw = pipe.tracker.total_id_switches
    frags = pipe.tracker.total_fragmentations
    pipe.stop()
    del pipe, belt_bgr, belt_gray, bg_tex
    gc.collect()
    return {
        "scenario": name,
        "frames": n_frames,
        "gt_count": gt_crossings,
        "pred_count": pred_count,
        "count_error": abs(pred_count - gt_crossings),
        "belt_speed_mae_mps": round(float(np.mean(belt_err_list)), 4) if belt_err_list else None,
        "belt_speed_rmse_mps": round(float(np.sqrt(np.mean(np.square(belt_err_list)))), 4) if belt_err_list else None,
        "obj_speed_mae_mps": round(float(np.mean(obj_err_list)), 4) if obj_err_list else None,
        "obj_speed_rmse_mps": round(float(np.sqrt(np.mean(np.square(obj_err_list)))), 4) if obj_err_list else None,
        "unknown_belt_pct": round(100.0 * unknown_belt_frames / n_frames, 1),
        "cam_moved_frames": cam_moved_frames,
        "behaviors_detected": sorted(beh_detected),
        "fps": round(n_frames / max(total_wall, 1e-6), 1),
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "cpu_percent_mean": round(float(np.mean(cpu_samples[1:])) if len(cpu_samples) > 1 else 0.0, 1),
        "memory_mb_peak": round(float(np.max(mem_samples)) if mem_samples else 0.0, 1),
        "id_switches": id_sw,
        "fragmentations": frags,
    }


def _build_suite_specs() -> tuple[list[tuple[str, dict[str, Any]]], list[tuple[str, dict[str, Any]]]]:
    oblique_cal = make_camera(38.0)
    topdown_cal = make_camera(0.0)
    scenarios: list[tuple[str, dict[str, Any]]] = [
        ("oblique_38deg_mixed_objects", dict(cal=oblique_cal, motion_cfg=MotionEstimatorConfig(method="hybrid_consensus"))),
        ("topdown_0deg_mixed_objects", dict(cal=topdown_cal, motion_cfg=MotionEstimatorConfig(method="hybrid_consensus"))),
        ("stop_start_conveyor", dict(cal=oblique_cal, motion_cfg=MotionEstimatorConfig(method="hybrid_consensus"), stop_start=True)),
        ("slip_and_stall_physics", dict(cal=oblique_cal, motion_cfg=MotionEstimatorConfig(method="hybrid_consensus"), slip_and_stall=True)),
        ("shadows_and_motion_blur", dict(cal=oblique_cal, motion_cfg=MotionEstimatorConfig(method="hybrid_consensus"), shadow_enabled=True, blur_sigma=1.1)),
        ("lighting_changes", dict(cal=oblique_cal, motion_cfg=MotionEstimatorConfig(method="hybrid_consensus"), lighting_ramp=True)),
        ("touching_and_uneven_spacing", dict(cal=oblique_cal, motion_cfg=MotionEstimatorConfig(method="hybrid_consensus"), touching_and_uneven=True)),
        ("overhead_gantry_occlusion", dict(cal=oblique_cal, motion_cfg=MotionEstimatorConfig(method="hybrid_consensus"), overhead_occlusion=True)),
        ("speed_ramp_and_variation", dict(cal=oblique_cal, motion_cfg=MotionEstimatorConfig(method="hybrid_consensus"), speed_variation=True)),
        ("camera_jitter_and_bump", dict(cal=oblique_cal, motion_cfg=MotionEstimatorConfig(method="hybrid_consensus"), camera_shake_px=2.0, camera_bump_frame=55)),
        ("featureless_belt_honesty", dict(cal=oblique_cal, motion_cfg=MotionEstimatorConfig(method="hybrid_consensus"), belt_texture_mode="blank")),
        ("edge_cpu_scaled_0.65", dict(cal=oblique_cal, motion_cfg=MotionEstimatorConfig(method="multi_region_lk", grid_rows=2, grid_cols=3, max_features_per_cell=25), processing_scale=0.65)),
    ]
    ablations: list[tuple[str, dict[str, Any]]] = []
    for m in ("multi_region_lk", "phase_corr", "dense_dis", "hybrid_consensus"):
        ablations.append((f"ablation_motion_{m}", dict(cal=oblique_cal, motion_cfg=MotionEstimatorConfig(method=m))))
    for comp_on in (True, False):
        ablations.append((f"ablation_cam_comp_{comp_on}", dict(cal=oblique_cal, motion_cfg=MotionEstimatorConfig(method="multi_region_lk", enable_camera_compensation=comp_on), camera_shake_px=2.5)))
    for alpha in (1.0, 0.35):
        ablations.append((f"ablation_temporal_ema_{alpha}", dict(cal=oblique_cal, motion_cfg=MotionEstimatorConfig(method="hybrid_consensus", temporal_ema_alpha=alpha), camera_shake_px=1.5)))
    return scenarios, ablations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--single", type=str, default=None, help="Run a single named scenario and print JSON line")
    args = parser.parse_args()

    scenarios, ablations = _build_suite_specs()
    if args.single is not None:
        all_map = {n: kw for n, kw in scenarios + ablations}
        kw = all_map[args.single]
        print(json.dumps(run_scenario(args.single, **kw)))
        return

    results: dict[str, Any] = {"scenarios": [], "ablations": []}
    cv2.setNumThreads(2)
    for bucket, items in [("scenarios", scenarios), ("ablations", ablations)]:
        for name, kw in items:
            results[bucket].append(run_scenario(name, **kw))
            gc.collect()

    out_path = ROOT / "benchmarks" / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
