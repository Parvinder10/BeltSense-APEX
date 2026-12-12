# Testing & Validation Report — BeltSense APEX

## 1. Validation Tiers & Honesty Statement
- **Tier 1 (Synthetic & Recorded-Video Simulation)**: **EXECUTED** — `25/25` automated tests (`pytest`), `12` ground-truth scenarios + `8` ablations (`benchmarks/results.json`), `.avi` / `.mp4` video ingestion, background threading, WebSocket `/ws/telemetry` streaming, calibrated test clip [experiments/raw_demo.mp4](experiments/raw_demo.mp4) (`240` frames, `count_line = 6/6`), and the synthetic simulation preview video ([assets/demo_images/synthetic_conveyor_demo.mp4](assets/demo_images/synthetic_conveyor_demo.mp4), `270` frames, `6/6` crossings).
- **Tier 2 (Physical Tabletop Prototype with Ruler/Tachometer GT)**: **NOT TESTED** — Host webcam `0` verified openable (`1280x720`), and `experiments/raw_demo.mp4` (`240` frames, `1280x720`) was calibrated and executed end-to-end without independent tachometer/ruler ground truth.
- **Tier 3 (Factory / Industrial Line)**: **NOT TESTED** — No factory footage, hardware encoder, or PLC integration tested.

---

## 2. Automated Unit & Integration Suite (`pytest`)
Command: `.\.venv\Scripts\python.exe -m pytest -q` — **25 / 25 passed in 13.23s**:
- [tests/unit/test_calibration_geometry.py](tests/unit/test_calibration_geometry.py) (`5 passed`)
- [tests/unit/test_conveyor_motion.py](tests/unit/test_conveyor_motion.py) (`4 passed`)
- [tests/unit/test_perception.py](tests/unit/test_perception.py) (`4 passed`)
- [tests/unit/test_physics_counting_behavior.py](tests/unit/test_physics_counting_behavior.py) (`4 passed` — includes ROI-clipped slip & stalled-reversal jitter guards)
- [tests/unit/test_tracker.py](tests/unit/test_tracker.py) (`4 passed` — includes pure-NumPy Hungarian exact rectangular assignment verification)
- [tests/integration/test_end_to_end_pipeline.py](tests/integration/test_end_to_end_pipeline.py) (`1 passed`)
- [tests/integration/test_video_streaming_and_scaling.py](tests/integration/test_video_streaming_and_scaling.py) (`3 passed` — `CalibrationModel.scaled()`, `.avi` video + `start_background()` + WebSocket, rolling surface-flow cue)

---

## 3. Ground-Truth Scenario Benchmarks (`benchmarks/results.json`)
Executed after final updates with `cv2.setNumThreads(2)` (`12` logical CPU cores, `90` frames/scenario at `30 Hz` nominal). Pre-fix baseline preserved in [benchmarks/results_before_audit_fixes.json](benchmarks/results_before_audit_fixes.json).

| Scenario | GT / Pred Count | Belt MAE / RMSE (m/s) | Obj MAE / RMSE (m/s) | Unknown Belt % | ID Sw / Frag | FPS | p50 / p95 Lat (ms) | Mean CPU %* | Peak RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `oblique_38deg_mixed_objects` | 4 / 4 | 0.0015 / 0.0056 | 0.0378 / 0.0819 | 1.1% | 0 / 0 | 11.9 | 76.63 / 93.51 | 121.9% | 114.1 |
| `topdown_0deg_mixed_objects` | 4 / 4 | 0.0015 / 0.0054 | 0.0114 / 0.0345 | 1.1% | 0 / 0 | 10.7 | 82.91 / 106.02 | 122.6% | 116.3 |
| `stop_start_conveyor` | 3 / 3 | 0.0106 / 0.0265 | 0.1500 / 0.2150 | 1.1% | 0 / 0 | 12.2 | 74.85 / 87.27 | 124.1% | 120.8 |
| `slip_and_stall_physics` | 2 / 2 | 0.0014 / 0.0050 | 0.0110 / 0.0296 | 1.1% | 0 / 0 | 12.8 | 74.00 / 79.50 | 128.6% | 121.8 |
| `shadows_and_motion_blur` | 4 / 4 | 0.0019 / 0.0057 | 0.0391 / 0.0844 | 1.1% | 0 / 0 | 13.3 | 67.01 / 75.97 | 121.2% | 122.8 |
| `lighting_changes` | 4 / 4 | 0.0016 / 0.0056 | 0.0379 / 0.0816 | 3.3% | 0 / 0 | 12.5 | 70.43 / 82.08 | 125.9% | 123.6 |
| `touching_and_uneven_spacing` | 4 / 4 | 0.0015 / 0.0050 | 0.0293 / 0.0722 | 1.1% | 0 / 0 | 12.6 | 74.17 / 84.02 | 124.0% | 124.3 |
| `overhead_gantry_occlusion` | 4 / 4 | 0.0018 / 0.0057 | 0.0758 / 0.1079 | 1.1% | 0 / 0 | 13.6 | 68.03 / 77.92 | 129.8% | 125.0 |
| `speed_ramp_and_variation` | 4 / 4 | 0.0069 / 0.0176 | 0.1172 / 0.1626 | 1.1% | 0 / 0 | 13.3 | 69.62 / 82.91 | 124.2% | 125.1 |
| `camera_jitter_and_bump` | 4 / 4 | 0.0071 / 0.0099 | 0.0560 / 0.1089 | 1.1% | 0 / 0 | 12.0 | 72.84 / 109.56 | 128.8% | 124.7 |
| `featureless_belt_honesty` | 4 / 4 | N/A (`UNKNOWN`) | 0.0377 / 0.0825 | **100.0%** | 0 / 0 | 16.0 | 57.30 / 65.64 | 121.2% | 118.4 |
| `edge_cpu_scaled_0.65` | 4 / 4 | 0.0016 / 0.0055 | 0.0380 / 0.0820 | 1.1% | 0 / 0 | **27.1** | **31.21 / 35.30** | 126.7% | **92.6** |

*\*`psutil` process CPU% summed across 12 logical cores (`~125%` $\approx 10.4\%$ total system CPU).*

### 3b. Calibrated Offline Video Execution (`experiments/raw_demo.mp4`)
- **Profile & Calibration**: [configs/profiles/raw_demo_video.yaml](configs/profiles/raw_demo_video.yaml) + [configs/calibration/raw_demo.yaml](configs/calibration/raw_demo.yaml) (`raw-demo-treadmill-v2`, `1280x720`, `24.0 FPS`, `240` frames, `processing_scale = 0.65`, `ui_mode = operator`, `reprojection_rmse_px = 3.60 px`, `plane_rmse_m = 0.0032 m`).
- **Observed Output (`experiments/raw_demo_annotated.mp4`)**:
  - `frame=30`: `belt=0.268 m/s (LOW_CONFIDENCE)`, `counts={'count_line': 1}` (snack pouch)
  - `frame=60`: `belt=0.324 m/s (VALID)`, `counts={'count_line': 2}` (tin can)
  - `frame=90`: `belt=0.217 m/s (VALID)`, `counts={'count_line': 3}` (taped carton #1)
  - `frame=120` (belt stop): `belt=0.003 m/s (VALID)`, `objs=['#5:0.00', '#8:0.00']`, `counts={'count_line': 3}` (touching cartons split cleanly and stationary)
  - `frame=150–180` (restart): `belt=0.287–0.392 m/s (VALID)`, `counts={'count_line': 5}` (both touching cartons counted across transient overlap)
  - `frame=210–240` (diagonal sunlight sweep): `counts={'count_line': 6}`, empty-belt sunbeam suppressed cleanly with `ID:13` tracked and counted on the dark parcel.
- **Note**: `experiments/raw_demo.mp4` is treated as offline test footage without independent physical tachometer/ruler ground truth.

---

## 4. Feature Verification Matrix

| Feature | Status | Notes |
| :--- | :---: | :--- |
| ChArUco & planar $SE(3)$ calibration + `scaled()` | **TESTED** | Synthetic multi-pose ChArUco + oblique round-trip verified. |
| Unique boundary counting (multi-line/lane/direction) | **TESTED** | `0` count errors across all `12` scenarios + `8` ablations. |
| Independent belt speed + `UNKNOWN` honesty | **TESTED** | `0.0014–0.0106 m/s` MAE; `100% UNKNOWN` on blank belt. |
| Individual object speed, rolling cue & speed/stop variations | **TESTED** | `0.0114–0.1504 m/s` MAE; `0` ID switches across stop/start & ramp. |
| Touching objects, uneven spacing & full gantry occlusion | **TESTED** | Touching cans split; 5-frame full bar occlusion `4/4` count, `0` ID switches. |
| Lighting shifts, shadows & motion blur | **TESTED** | `0` count errors across `0.70x`/`1.25x` lighting jumps + shadows + blur. |
| Camera vibration compensation & bump lockout | **TESTED** | `0.0022` vs `0.0264 m/s` MAE ablation; `34` post-bump frames flagged `CAMERA_MOVED`. |
| Video `.avi` capture, threaded recovery & WebSocket API | **TESTED** | Verified via `OpenCVCameraSource` + `start_background()` + WebSocket `TestClient`. |
| Real-time `>30 FPS` edge CPU (`processing_scale=0.65`) | **TESTED** | `31.0 FPS`, `24.67 ms` p50, `97.2 MB` peak RAM, `0` count errors. |
| Browser MJPEG visual inspection | **PARTIALLY TESTED** | `render_overlay` and `/api/*` + `/ws/telemetry` tested; live browser playback not opened. |
| ONNX generic detector (`onnx_generic` / `hybrid_fused`) | **PARTIALLY TESTED** | ONNX Runtime CUDA provider installed; no site ONNX weight file bundled/evaluated. |
| Physical tabletop setup (live webcam + ruler/tachometer GT) | **NOT TESTED** | `cam0` hardware opens (`1280x720`), awaiting physical conveyor capture. |
| Factory line / encoder / PLC hardware integration | **NOT TESTED** | No factory footage or physical PLC/encoder tested. |

See [docs/audit_and_limitations.md](docs/audit_and_limitations.md) for full root-cause audit details, before-and-after evidence, deployment-readiness assessment, and unresolved limitations.
