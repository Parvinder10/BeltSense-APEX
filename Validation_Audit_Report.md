# BeltSense APEX — Independent Validation & Audit Report

**Role**: Independent Industrial Computer-Vision Validation Audit  
**Scope**: Full-stack audit covering geometry/calibration, capture/replay/CLI/API, camera compensation, markerless conveyor motion, object-agnostic perception, world-frame tracking, kinematics/counting/behaviour, diagnostics, and memory stability.

---

## 1. Validation Tiers & Honesty Separation

| Validation Tier | Execution Status | Evidence Basis |
| :--- | :---: | :--- |
| **Tier 1: Synthetic & Recorded-Video Simulation** | **EXECUTED** | `25/25` pytest cases + `12` benchmark scenarios + `8` ablations (`benchmarks/results.json`), plus `.avi` video file ingestion, background threading, and WebSocket streaming. |
| **Tier 2: Physical Tabletop Prototype** | **NOT EXECUTED** | Host webcam `0` verified openable (`1280x720`), printable ChArUco board generated (`assets/charuco_board.png`), but `experiments/` contains **zero physical recordings** and **zero ruler/tachometer physical ground-truth measurements**. |
| **Tier 3: Factory / Industrial Line** | **NOT EXECUTED** | Zero factory camera streams, zero rotary encoder/PLC runs, and zero multi-shift environmental endurance runs executed. |

> **Deployment-Readiness Verdict**: **PRE-TABLETOP PROTOTYPE READY — NOT FACTORY READY.** Core mathematics, counting, tracking, diagnostics, and synthetic accuracy are verified, but industrial readiness cannot be claimed without Tier 2 physical tabletop and Tier 3 factory validation.

---

## 2. Verification of the Three Required Outputs (Tier 1 Evidence)

1. **Unique Object Count**: `0` count errors across all `12` scenarios (`gt_count == pred_count` on every run, including touching pairs, 5-frame full overhead gantry occlusion, speed variations, stop/restart, lighting jumps, shadows, and camera bump).
2. **Individual Physical Object Speeds**: `0.0114–0.1504 m/s` MAE (`0.0321–0.2150 m/s` RMSE) with `0` ID switches and `0` track fragmentations across all `20` benchmark/ablation runs. Highest error (`0.1504 m/s` MAE) occurs during instantaneous `0.55 -> 0.0 -> 0.45 m/s` step changes due to Kalman velocity lag.
3. **Independent Conveyor Speed**: `0.0014–0.0106 m/s` MAE (`0.0018–0.0265 m/s` RMSE) across `38°` oblique, `0°` top-down, speed-ramp, stop/restart, shadow, lighting, occlusion, and camera-vibration scenarios; `100.0%` honest `UNKNOWN` output on textureless blank belts.

---

## 3. Complete Post-Fix Scenario & Stress Results (`benchmarks/results.json`)

| Scenario | GT / Pred Count | Belt MAE / RMSE (m/s) | Obj MAE / RMSE (m/s) | Unknown Belt % | ID Sw / Frag | FPS | p50 / p95 Lat (ms) | Mean CPU %* | Peak RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `oblique_38deg_mixed_objects` | 4 / 4 | 0.0016 / 0.0056 | 0.0384 / 0.0826 | 1.1% | 0 / 0 | 9.5 | 92.60 / 121.09 | 133.4% | 116.0 |
| `topdown_0deg_mixed_objects` | 4 / 4 | 0.0015 / 0.0054 | 0.0114 / 0.0343 | 1.1% | 0 / 0 | 9.1 | 97.07 / 129.26 | 134.8% | 115.1 |
| `stop_start_conveyor` | 3 / 3 | 0.0106 / 0.0265 | 0.1504 / 0.2150 | 1.1% | 0 / 0 | 10.9 | 83.62 / 101.93 | 132.8% | 116.8 |
| `slip_and_stall_physics` | 2 / 2 | 0.0014 / 0.0050 | 0.0117 / 0.0321 | 1.1% | 0 / 0 | 10.7 | 84.52 / 105.60 | 135.3% | 117.5 |
| `shadows_and_motion_blur` | 4 / 4 | 0.0019 / 0.0057 | 0.0385 / 0.0836 | 1.1% | 0 / 0 | 11.2 | 75.47 / 103.65 | 137.7% | 120.2 |
| `lighting_changes` | 4 / 4 | 0.0016 / 0.0056 | 0.0385 / 0.0821 | 3.3% | 0 / 0 | 10.9 | 79.79 / 98.60 | 138.0% | 120.3 |
| `touching_and_uneven_spacing` | 4 / 4 | 0.0015 / 0.0050 | 0.0300 / 0.0715 | 1.1% | 0 / 0 | 10.9 | 81.76 / 104.40 | 136.7% | 121.8 |
| `overhead_gantry_occlusion` | 4 / 4 | 0.0018 / 0.0057 | 0.0766 / 0.1089 | 1.1% | 0 / 0 | 11.1 | 80.43 / 107.28 | 136.0% | 120.9 |
| `speed_ramp_and_variation` | 4 / 4 | 0.0069 / 0.0176 | 0.1176 / 0.1623 | 1.1% | 0 / 0 | 10.9 | 83.05 / 103.35 | 138.6% | 121.0 |
| `camera_jitter_and_bump` | 4 / 4 | 0.0071 / 0.0099 | 0.0564 / 0.1091 | 1.1% | 0 / 0 | 11.4 | 78.46 / 103.62 | 138.2% | 120.5 |
| `featureless_belt_honesty` | 4 / 4 | N/A (`UNKNOWN`) | 0.0377 / 0.0825 | **100.0%** | 0 / 0 | 16.8 | 49.91 / 73.70 | 126.6% | 120.6 |
| `edge_cpu_scaled_0.65` | 4 / 4 | 0.0016 / 0.0055 | 0.0381 / 0.0821 | 1.1% | 0 / 0 | **31.0** | **24.67 / 33.16** | 133.3% | **97.2** |

*\*`psutil` process CPU% across 12 logical cores with `cv2.setNumThreads(2)` (`~133%` $\approx 11\%$ total host CPU).*

---

## 4. Audit Findings, Root Causes & Before-vs-After Evidence

Baseline snapshot preserved in [benchmarks/results_before_audit_fixes.json](benchmarks/results_before_audit_fixes.json); post-fix results in [benchmarks/results.json](benchmarks/results.json).

1. **False `DIRECTION_REVERSAL` on Stalled Objects & False `SLIPPING` on ROI-Clipped Entry**
   - *Root Cause*: Stationary stalled object noise (`-0.045 m/s`) crossed `-0.04 m/s` over only `2` frames, while entering objects clipped by the belt ROI edge moved at apparent half-centroid speed.
   - *Fix*: Added `is_roi_clipped` + `unclipped_hits >= 9` settle gate in `BehaviorAnalyzer` and tightened `DIRECTION_REVERSAL` (`< -0.06 m/s`, full `persistence_frames`).
   - *Before -> After*:
     - `slip_and_stall_physics`: `["CONGESTION", "DIRECTION_REVERSAL", "IRREGULAR_SPACING", "SLIPPING", "STALLED"]` $\rightarrow$ `["CONGESTION", "IRREGULAR_SPACING", "SLIPPING", "STALLED"]` (false reversal eliminated).
     - `topdown_0deg_mixed_objects`: `["IRREGULAR_SPACING", "SLIPPING"]` $\rightarrow$ `["IRREGULAR_SPACING"]` (false slip eliminated).
2. **Memory Pressure / OOM & `scipy` Import Overhead Under Tight Host RAM (`93%` used)**
   - *Root Cause*: `scipy.optimize.linear_sum_assignment` loaded ~60 MB of DLLs (`numpy.f2py` `MemoryError`), `_suppress_shadows` duplicated full-frame LAB/grayscale/Sobel allocations, `float32 * np.clip(...)` promoted to `float64`, and OpenCV allocated 12-thread scratch pools.
   - *Fix*: Implemented exact pure-NumPy $O(n^3)$ Hungarian assignment (`_linear_sum_assignment`), cropped shadow Sobel checks to `fg_mask` bounding box, switched brightness scaling to `cv2.convertScaleAbs`, and shared background GPU memory polling.
   - *Before -> After*:
     - Peak RAM across scenarios: `153.7–293.3 MB` $\rightarrow$ **`97.2–121.8 MB`** (`~2.4x` peak reduction).
     - `edge_cpu_scaled_0.65` throughput: `11.0 FPS` (`71.25 ms` p50) $\rightarrow$ **`31.0 FPS`** (`24.67 ms` p50, `33.16 ms` p95).
3. **Silent Background Thread Crash & CLI/API Validation Gaps**
   - *Root Cause*: `_process_loop` in `app/pipeline.py` lacked exception recovery; `/api/mode` accepted arbitrary strings; `create_source()` did not auto-detect `ReplaySource` directories.
   - *Fix*: Added `try/except` recovery + `frame_errors` counter in `_process_loop`, strict `Literal["operator", "engineer"]` validation on `/api/mode`, and `frames.jsonl` auto-detection in `create_source()`.
4. **Regression Verification**: Re-ran full `pytest` after final code edits — **25 / 25 passed in 11.75s**.

---

## 5. Unresolved Limitations
1. **Zero Physical Site Evidence**: No physical tabletop conveyor runs or factory line videos with independent physical measurements (ruler, stopwatch/tachometer, rotary encoder) have been captured or evaluated yet.
2. **Transient `SLIPPING` in `oblique_38deg_mixed_objects`**: Immediately after ROI entry settling on oblique views, Kalman velocity convergence lag (`~0.06–0.08 m/s` transient difference) still triggers a brief `SLIPPING` event in `oblique_38deg_mixed_objects`.
3. **Monocular Physical Limits**: Unconstrained 3D height $h$, object mass, and friction coefficient $\mu$ are unobservable; tall objects incur radial parallax bias on $Z_C=0$; featureless belts report `UNKNOWN` and require an encoder.
4. **Unverified Production Integrations**: Pretrained site ONNX weights (`onnx_generic` / `hybrid_fused`), GigE/GenICam cameras, and PLC/OPC-UA hardware interfaces are not yet tested against physical hardware.
5. **Full-Resolution CPU Latency**: Unscaled `640x360` CPU execution runs at `~9–11 FPS` under `cv2.setNumThreads(2)`; `processing_scale <= 0.65` (`31.0 FPS`) or GPU ONNX inference is needed for `>= 30 FPS` real-time operation.
