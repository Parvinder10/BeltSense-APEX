# Validation Audit, Experiments & Limitations


---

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

---

# BeltSense APEX — Benchmark & Ablation Report

> **Honesty & Provenance Statement**: All quantitative metrics below are **measured** outputs from executing `benchmarks/run_benchmarks.py` on physics-rendered synthetic conveyor sequences (`640x360`, 90 frames/scenario at 30 Hz nominal) on this host (`12` logical CPU cores, `NVIDIA GeForce RTX 3050 Laptop GPU 4096 MiB`). Live physical tabletop/factory footage metrics remain **untested** until physical recordings are captured via `scripts/record_demo.py`.

---

## 1. Scenario Evaluation Results (`benchmarks/results.json`)

| Scenario | GT / Pred Count | Belt MAE / RMSE (m/s) | Obj MAE / RMSE (m/s) | Unknown Belt % | ID Sw / Frag | p50 / p95 Lat (ms) | Mean CPU % | Peak RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `oblique_38deg_mixed_objects` | 4 / 4 | 0.0016 / 0.0055 | 0.0382 / 0.0788 | 1.1% | 0 / 0 | 110.04 / 161.07 | 273.5% | 153.7 |
| `topdown_0deg_mixed_objects` | 4 / 4 | 0.0015 / 0.0054 | 0.0124 / 0.0335 | 1.1% | 0 / 0 | 99.90 / 142.09 | 305.5% | 155.7 |
| `stop_start_conveyor` | 3 / 3 | 0.0106 / 0.0266 | 0.1349 / 0.2029 | 1.1% | 0 / 0 | 87.69 / 116.60 | 320.2% | 156.5 |
| `slip_and_stall_physics` | 2 / 2 | 0.0013 / 0.0050 | 0.0124 / 0.0322 | 1.1% | 0 / 0 | 95.01 / 217.47 | 311.3% | 157.6 |
| `shadows_and_motion_blur` | 4 / 4 | 0.0021 / 0.0057 | 0.0402 / 0.0800 | 1.1% | 0 / 0 | 205.70 / 233.23 | 280.8% | 157.5 |
| `lighting_changes` | 4 / 4 | 0.0017 / 0.0056 | 0.0389 / 0.0794 | 3.3% | 0 / 0 | 241.53 / 356.41 | 235.6% | 293.3 |
| `touching_and_uneven_spacing` | 4 / 4 | 0.0014 / 0.0050 | 0.0279 / 0.0649 | 1.1% | 0 / 0 | 233.44 / 273.58 | 252.8% | 273.8 |
| `camera_jitter_and_bump` | 4 / 4 | 0.0072 / 0.0100 | 0.0597 / 0.1035 | 1.1% | 0 / 0 | 227.61 / 275.65 | 276.2% | 126.1 |
| `featureless_belt_honesty` | 4 / 4 | N/A (`UNKNOWN`) | 0.0394 / 0.0785 | **100.0%** | 0 / 0 | 190.34 / 217.65 | 242.4% | 126.6 |
| `edge_cpu_scaled_0.65` | 4 / 4 | 0.0015 / 0.0054 | 0.0398 / 0.0794 | 1.1% | 0 / 0 | 71.25 / 121.14 | 285.8% | 101.8 |

*Isolated single-scenario throughput measurement (outside long batch thermal throttling): `13.4 FPS` at `1.0x` (`640x360`, `multi_region_lk`) and **`33.0 FPS`** at `processing_scale = 0.65`.*

---

## 2. Ablation Studies (`benchmarks/results.json`)

### 2.1 Conveyor Motion Estimator Comparison (38° Oblique View)
| Estimator | Belt MAE / RMSE (m/s) | Batch p50 / p95 Lat (ms) | Notes |
| :--- | :---: | :---: | :--- |
| `multi_region_lk` | 0.0016 / 0.0055 | 78.07 / 108.35 | Strong spatial outlier rejection; resilient to local occlusion. |
| `phase_corr` (BEV) | **0.0013 / 0.0016** | 66.56 / 96.08 | Lowest variance on planar belt; vulnerable to slat aliasing without pitch guard. |
| `dense_dis` (BEV) | 0.0038 / 0.0045 | **65.08 / 92.32** | Fast dense field; slightly higher MAE near masked object edges. |
| `hybrid_consensus` | 0.0016 / 0.0055 | 86.65 / 132.38 | Combines LK occlusion resilience with Phase Correlation cross-check agreement. |

### 2.2 Camera Motion Compensation Ablation (±2.5 px Continuous Vibration)
| Configuration | Belt MAE (m/s) | Belt RMSE (m/s) | Impact |
| :--- | :---: | :---: | :--- |
| `enable_camera_compensation: True` | **0.0023** | **0.0055** | **11.4x lower belt speed MAE** under camera vibration |
| `enable_camera_compensation: False` | 0.0262 | 0.0295 | Vibration directly corrupts belt velocity estimate |

### 2.3 Temporal EMA Filtering Ablation (±1.5 px Vibration)
| EMA $\alpha$ | Belt MAE (m/s) | Belt RMSE (m/s) | Impact |
| :--- | :---: | :---: | :--- |
| `alpha = 1.0` (raw) | 0.0071 | 0.0075 | Higher frame-to-frame velocity noise |
| `alpha = 0.35` (filtered) | **0.0051** | 0.0075 | **28% reduction in MAE** while jump-adaptive gain tracks stops/restarts |

---

# BeltSense APEX — Engineering Experiment Log

## Entry 001 — Environment & Wheel Compatibility Inspection
- **Observation**: Host has Python `3.14.10` on `PATH` and Python `3.11.0` installed separately, plus `NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB)` and `12` logical CPU cores.
- **Decision**: Created isolated `.venv` on Python `3.11.0` (`opencv-contrib-python 5.1.0.95`, `onnxruntime-gpu 1.32.0`, `scipy 1.17.1`, `numpy 2.4.6`, `fastapi 0.166.0`, `pytest 9.2.0`) to guarantee prebuilt binary wheel stability for CUDA/ONNX and OpenCV ArUco.

## Entry 002 — Calibration Pose Initialization Fix
- **Symptom**: `cv2.solvePnP(..., SOLVEPNP_ITERATIVE)` on $\ge 5$ coplanar ($Z_C=0$) points hit a mirror local minimum in synthetic oblique camera tests.
- **Resolution**: Replaced raw iterative initialization in `CalibrationModel.from_planar_correspondences` with undistorted homography decomposition enforcing positive $Z_{\text{cam}}$ followed by `cv2.solvePnPRefineLM`. Unit reprojection RMSE dropped to `< 0.2 px` (`plane_rmse < 1 mm`).

## Entry 003 — Evidence-Gated Touching-Object Split Tuning
- **Symptom**: `9x9` morphological closing filled sharp pinch crevices between touching circular cans, causing `_evidence_gated_split` to conservatively flag ambiguity instead of splitting.
- **Resolution**: Reduced closing kernel to `5x5` and calibrated constriction neck ratio threshold to `0.82` (retaining `>= 0.95` rejection for single elongated rectangles). Verified touching cans split into `2` instances while single elongated boxes remain `1` instance.

## Entry 004 — Profiling & Optimization (`cProfile`)
- **Measurement (Before Optimization)**: `oblique_38deg_mixed_objects` ran at `9.5 FPS` (`p50=64.56 ms`, `p95=96.39 ms`). `cProfile` revealed two root causes:
  1. `subprocess.run(["nvidia-smi", ...])` inside `SelfDiagnosticsMonitor._poll_gpu_mem_mb()` blocked the synchronous pipeline thread for `~889 ms` every 2.5 s (`47%` of total 30-frame runtime).
  2. `MarkerlessConveyorEstimator._estimate_multi_region_lk` invoked `cv2.goodFeaturesToTrack` 12 separate times per frame (`183 ms` across 30 frames), and `_suppress_shadows` recomputed background Sobel gradients every frame.
- **Optimization Applied**:
  - Moved `nvidia-smi` polling into a non-blocking daemon thread (`5.0 s` interval).
  - Replaced 12 per-cell `goodFeaturesToTrack` calls with 1 vectorized call + NumPy spatial cell bucketing.
  - Cached background Sobel magnitude `_bg_grad_mag` in `HybridClassicalPerceiver`.
- **Measurement (After Optimization)**: `oblique_38deg_mixed_objects` improved from `9.5 FPS` (`p95=96.39 ms`) to `16.2 FPS` (`p95=62.31 ms`), and `multi_region_lk` reached `18.0 FPS` (`p50=48.84 ms`, `p95=58.96 ms`).

## Entry 005 — Synthetic Belt Canvas Boundary Discovery
- **Observation**: In the initial benchmark run, frames `74..89` reported `UNKNOWN` (`insufficient_unoccluded_belt_area`) with `belt_speed_rmse = 0.1284 m/s`. Inspection proved the synthetic belt texture canvas (`x_origin = -0.5 m`) had scrolled past the camera FOV, turning the simulated belt solid black (`gray < 6`), which the estimator honestly flagged as `UNKNOWN`.
- **Resolution**: Extended synthetic canvas origin to `-3.0 m` in `benchmarks/run_benchmarks.py`. Re-running yielded `belt_speed_mae = 0.0016 m/s`, `rmse = 0.0055 m/s`, and `unknown_belt_pct = 1.1%` (warmup frame 0 only).

## Entry 006 — Global Illumination Invariance, `processing_scale` & Rolling Cue
- **Lighting Jump Fix**: Global `0.70x` -> `1.25x` brightness shifts initially caused MOG2 foreground flooding (`12` vs `4` counts). Normalizing MOG2 input back to initial belt reference luminance `_init_med_L` and rescaling `_bg_lab[..., 0]` reduced `lighting_changes` count error to `0` (`4/4`, belt MAE `0.0017 m/s`).
- **Resolution Scaling (`processing_scale=0.65`)**: Wired `CalibrationModel.scaled(scale)` into `BeltSensePipeline`, maintaining `0` count errors and `0.0015 m/s` belt MAE while achieving `33.0 FPS` isolated CPU throughput (`101.8 MB` peak RAM) vs `13.4 FPS` at `1.0x`.
- **Rolling Surface-Flow Cue**: Added backward LK interior-feature tracking inside object masks (`_estimate_object_surface_flow`), verified in `tests/integration/test_video_streaming_and_scaling.py` alongside `.avi` video ingestion and WebSocket `/ws/telemetry` streaming (`23/23` tests passing).

---

# Known Limitations & Future Research Directions

## 1. Fundamental Physical Limitations (Monocular RGB)
1. **Height-Parallax Bias**: Without a depth sensor (RGB-D/stereo/laser), points elevated at $h > 0$ above $Z_C = 0$ shift radially outward when projected onto the belt plane. While BeltSense APEX uses base-plane contours and reports metric uncertainty, tall overhanging objects viewed at steep oblique angles exhibit residual $(X_C, Y_C)$ bias proportional to $h / C_{C,z}$.
2. **Featureless / Mirror-Smooth Belts**: If a belt surface has zero visual micro-texture (e.g., clean glossy white PVC under uniform lighting) or is 100% occluded by objects, markerless optical motion is physically unobservable. BeltSense APEX honestly reports `UNKNOWN` rather than fabricating a belt speed; a hardware encoder (`method: encoder`) is required in such installations.
3. **Unobservable Physical Quantities**: Ordinary RGB video cannot measure mass, normal force, static/kinetic friction coefficients $\mu$, internal package integrity, or motor bearing torque—only kinematic manifestations (slip, stall, judder, collision impulse).
4. **Heavy Rolling-Shutter Distortion**: Consumer webcams with long row readout times ($>15\text{ ms}$) shear fast-moving objects ($>0.8\text{ m/s}$), biasing aspect ratio and orientation. Global-shutter cameras are recommended for high-speed industrial belts.

## 2. Algorithmic & System Scope Boundaries
1. **ONNX Learned Model Weights**: `OnnxGenericPerceiver` and `HybridFusedPerceiver` provide the production ONNX Runtime CUDA/CPU execution path, while no proprietary pretrained weights are bundled in this repository; out-of-the-box runs use `HybridClassicalPerceiver` until a site ONNX model path is configured.
2. **Touching Object Separation**: Evidence-gated watershed splits touching clusters with distinct neck constrictions or gradient seams, and marks dense indistinguishable piles as `TRACK_AMBIGUOUS`. Separating tightly stacked identical boxes with zero visible edge seam requires depth discontinuity or learned instance segmentation.
3. **Passive Roller Conveyors**: On unpowered gravity rollers without visible spinning roller surface ROIs, belt velocity is reported as `UNKNOWN` and objects moving across rollers are tracked in $\mathcal{F}_C$ as `INDEPENDENT_MOTION` rather than generating spurious relative slip alarms.
4. **Tabletop Validation Scope**: Physical live webcam/tabletop factory footage from the target deployment site has not yet been captured in this workspace; current quantitative benchmarks in [benchmarks/results.json](../benchmarks/results.json) measure the full pipeline on physics-rendered synthetic sequences, leaving physical site validation as the next operational step.

## 3. Future Research Directions
- **RGB-D / Stereo Sensor Adapter**: Add `DepthFrameSource` to compute RANSAC belt-plane subtraction and true 3D $(L, W, H)$ OBBs immune to height parallax.
- **GenICam / GigE Vision & OPC-UA Industrial Adapter**: Direct hardware-triggered acquisition with PTP timestamps and PLC rejector actuation delay compensation.
- **Self-Supervised Slat/Roller Pitch Estimator**: Automatic FFT temporal anti-aliasing for periodic slat and chain conveyors.
- **Multi-Camera Curved Conveyor Stitching**: Continuous arc-length $\mathcal{F}_{C,\text{path}}$ handoff across transfer points.
