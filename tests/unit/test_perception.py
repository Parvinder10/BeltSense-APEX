from __future__ import annotations

import cv2
import numpy as np

from calibration.geometry import CalibrationModel
from core.config import PerceptionConfig
from perception.classical import HybridClassicalPerceiver


def _oblique_cal(w: int = 640, h: int = 360) -> CalibrationModel:
    K = np.array([[520.0, 0.0, w * 0.5], [0.0, 520.0, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)
    cam_pos = np.array([-0.35, 0.0, 0.85], dtype=np.float64)
    target = np.array([0.45, 0.0, 0.0], dtype=np.float64)
    z_cam = target - cam_pos
    z_cam /= np.linalg.norm(z_cam)
    x_cam = np.cross(z_cam, np.array([0.0, 0.0, 1.0]))
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    R = np.vstack([x_cam, y_cam, z_cam])
    t = -R @ cam_pos.reshape(3, 1)

    roi_c = np.array([[0.05, 0.22], [0.90, 0.22], [0.90, -0.22], [0.05, -0.22]], dtype=np.float64)
    tmp = CalibrationModel((w, h), K, dist, R, t, np.zeros((4, 2), dtype=np.float32))
    roi_px = tmp.project_conveyor_to_pixel(roi_c).astype(np.float32)
    return CalibrationModel((w, h), K, dist, R, t, roi_px)


def _belt_background(w: int = 640, h: int = 360) -> np.ndarray:
    rng = np.random.default_rng(11)
    # Neutral gray-charcoal belt with mild grain
    base = np.full((h, w, 3), 90, dtype=np.int16)
    noise = rng.integers(-6, 7, size=(h, w, 1), dtype=np.int16)
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    return img


def test_diverse_unseen_objects_and_shadow_suppression() -> None:
    cal = _oblique_cal()
    belt_mask = cal.build_belt_mask((360, 640))
    perc = HybridClassicalPerceiver(cal, PerceptionConfig(shadow_suppression=True))

    # Warm up background on empty belt
    for _ in range(5):
        perc.perceive(_belt_background(), belt_mask)

    frame = _belt_background()
    # 1) Circular cyan bottle cap (radius 4 cm) at (0.35, 0.10)
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    circ_c = np.column_stack([0.35 + 0.04 * np.cos(ang), 0.10 + 0.04 * np.sin(ang)])
    circ_px = np.round(cal.project_conveyor_to_pixel(circ_c)).astype(np.int32)
    cv2.fillPoly(frame, [circ_px], (210, 180, 40))

    # 2) Irregular orange pouch at (0.60, -0.08)
    pouch_c = np.array([[0.55, -0.04], [0.68, -0.02], [0.66, -0.14], [0.54, -0.12]])
    pouch_px = np.round(cal.project_conveyor_to_pixel(pouch_c)).astype(np.int32)
    cv2.fillPoly(frame, [pouch_px], (45, 130, 225))

    # 3) Pure cast shadow on belt (darkened luminance only, same neutral hue, no texture)
    shadow_c = np.array([[0.22, -0.05], [0.34, -0.05], [0.34, -0.15], [0.22, -0.15]])
    shadow_px = np.round(cal.project_conveyor_to_pixel(shadow_c)).astype(np.int32)
    shadow_mask = np.zeros((360, 640), dtype=np.uint8)
    cv2.fillPoly(shadow_mask, [shadow_px], 255)
    frame[shadow_mask > 0] = (frame[shadow_mask > 0].astype(np.float32) * 0.65).astype(np.uint8)

    dets, _ = perc.perceive(frame, belt_mask)
    assert len(dets) == 2  # shadow suppressed, both distinct unseen shapes detected
    sizes = sorted([d.obb_size_m[0] for d in dets])
    assert 0.06 <= sizes[0] <= 0.11  # ~8 cm circle diameter
    assert 0.11 <= sizes[1] <= 0.18  # ~14 cm pouch


def test_evidence_gated_touching_split_vs_single_elongated() -> None:
    cal = _oblique_cal()
    belt_mask = cal.build_belt_mask((360, 640))
    perc = HybridClassicalPerceiver(cal, PerceptionConfig(enable_watershed_split=True))
    for _ in range(5):
        perc.perceive(_belt_background(), belt_mask)

    # Case A: Two touching circular cans with visible neck constriction
    frame_touch = _belt_background()
    ang = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    c1 = np.column_stack([0.40 + 0.055 * np.cos(ang), 0.0 + 0.055 * np.sin(ang)])
    c2 = np.column_stack([0.505 + 0.055 * np.cos(ang), 0.0 + 0.055 * np.sin(ang)])
    cv2.fillPoly(frame_touch, [np.round(cal.project_conveyor_to_pixel(c1)).astype(np.int32)], (50, 200, 180))
    cv2.fillPoly(frame_touch, [np.round(cal.project_conveyor_to_pixel(c2)).astype(np.int32)], (50, 200, 180))
    dets_touch, _ = perc.perceive(frame_touch, belt_mask)
    assert len(dets_touch) == 2

    # Case B: Single elongated rectangular parcel (must NOT be blindly split)
    perc.reset()
    for _ in range(5):
        perc.perceive(_belt_background(), belt_mask)
    frame_long = _belt_background()
    rect_c = np.array([[0.35, 0.05], [0.58, 0.05], [0.58, -0.05], [0.35, -0.05]])
    cv2.fillPoly(frame_long, [np.round(cal.project_conveyor_to_pixel(rect_c)).astype(np.int32)], (190, 140, 80))
    dets_long, _ = perc.perceive(frame_long, belt_mask)
    assert len(dets_long) == 1


def test_stalled_object_does_not_melt_into_background() -> None:
    cal = _oblique_cal()
    belt_mask = cal.build_belt_mask((360, 640))
    perc = HybridClassicalPerceiver(cal, PerceptionConfig(bg_history=50))
    for _ in range(5):
        perc.perceive(_belt_background(), belt_mask)

    stalled_c = np.array([[0.40, 0.06], [0.52, 0.06], [0.52, -0.06], [0.40, -0.06]])
    stalled_px = np.round(cal.project_conveyor_to_pixel(stalled_c)).astype(np.int32)

    dets = []
    for _ in range(45):
        frame = _belt_background()
        cv2.fillPoly(frame, [stalled_px], (180, 90, 180))
        dets, _ = perc.perceive(frame, belt_mask)

    assert len(dets) == 1


def test_global_lighting_shift_no_false_detections() -> None:
    cal = _oblique_cal()
    belt_mask = cal.build_belt_mask((360, 640))
    perc = HybridClassicalPerceiver(cal, PerceptionConfig())
    for _ in range(8):
        perc.perceive(_belt_background(), belt_mask)

    # Sudden 30% drop then 25% boost on empty belt must not spawn phantom objects
    dim_frame = np.clip(_belt_background().astype(np.float32) * 0.70, 0, 255).astype(np.uint8)
    dets_dim, _ = perc.perceive(dim_frame, belt_mask)
    assert len(dets_dim) == 0

    bright_frame = np.clip(_belt_background().astype(np.float32) * 1.25, 0, 255).astype(np.uint8)
    dets_bright, _ = perc.perceive(bright_frame, belt_mask)
    assert len(dets_bright) == 0
