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
