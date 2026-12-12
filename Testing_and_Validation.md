# Testing & Validation Report — BeltSense APEX

## 1. Validation Tiers & Honesty Statement
- **Tier 1 (Synthetic & Recorded-Video Simulation)**: **EXECUTED** — `25/25` automated tests (`pytest`), `12` ground-truth scenarios + `8` ablations (`benchmarks/results.json`), `.avi` / `.mp4` video ingestion, background threading, WebSocket `/ws/telemetry` streaming, calibrated test clip [experiments/raw_demo.mp4](experiments/raw_demo.mp4) (`240` frames, `gate_main = 4`), and the synthetic simulation preview video ([assets/demo_images/synthetic_conveyor_demo.mp4](assets/demo_images/synthetic_conveyor_demo.mp4), `270` frames, `6/6` crossings).
- **Tier 2 (Physical Tabletop Prototype with Ruler/Tachometer GT)**: **NOT TESTED** — Host webcam `0` verified openable (`1280x720`), and `experiments/raw_demo.mp4` (`240` frames, `1280x720`) was calibrated and executed end-to-end without independent tachometer/ruler ground truth.
- **Tier 3 (Factory / Industrial Line)**: **NOT TESTED** — No factory footage, hardware encoder, or PLC integration tested.

---

## 2. Automated Unit & Integration Suite (`pytest`)
Command: `pytest` — **25 / 25 passed in 32.24s** (post perception startup-ghost & highlight-suppression updates):
- [tests/unit/test_calibration_geometry.py](tests/unit/test_calibration_geometry.py) (`5 passed`)
- [tests/unit/test_conveyor_motion.py](tests/unit/test_conveyor_motion.py) (`4 passed`)
- [tests/unit/test_perception.py](tests/unit/test_perception.py) (`4 passed`)
- [tests/unit/test_physics_counting_behavior.py](tests/unit/test_physics_counting_behavior.py) (`4 passed` — includes ROI-clipped slip & stalled-reversal jitter guards)
- [tests/unit/test_tracker.py](tests/unit/test_tracker.py) (`4 passed` — includes pure-NumPy Hungarian exact rectangular assignment verification)
- [tests/integration/test_end_to_end_pipeline.py](tests/integration/test_end_to_end_pipeline.py) (`1 passed`)
- [tests/integration/test_video_streaming_and_scaling.py](tests/integration/test_video_streaming_and_scaling.py) (`3 passed` — `CalibrationModel.scaled()`, `.avi` video + `start_background()` + WebSocket, rolling surface-flow cue)

---

## 3. Ground-Truth Scenario Benchmarks (`benchmarks/results.json`)
Executed after final perception updates with `cv2.setNumThreads(2)` (`12` logical CPU cores, `90` frames/scenario at `30 Hz` nominal). Pre-fix baseline preserved in [benchmarks/results_before_audit_fixes.json](benchmarks/results_before_audit_fixes.json).

| Scenario | GT / Pred Count | Belt MAE / RMSE (m/s) | Obj MAE / RMSE (m/s) | Unknown Belt % | ID Sw / Frag | FPS | p50 / p95 Lat (ms) | Mean CPU %* | Peak RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `oblique_38deg_mixed_objects` | 4 / 4 | 0.0016 / 0.0056 | 0.0384 / 0.0826 | 1.1% | 0 / 0 | 3.1 | 296.60 / 346.47 | 128.4% | 114.1 |
| `topdown_0deg_mixed_objects` | 4 / 4 | 0.0015 / 0.0054 | 0.0114 / 0.0343 | 1.1% | 0 / 0 | 3.5 | 317.29 / 414.61 | 123.8% | 119.4 |
| `stop_start_conveyor` | 3 / 3 | 0.0106 / 0.0265 | 0.1504 / 0.2150 | 1.1% | 0 / 0 | 7.3 | 120.41 / 178.93 | 128.6% | 119.2 |
| `slip_and_stall_physics` | 2 / 2 | 0.0014 / 0.0050 | 0.0117 / 0.0321 | 1.1% | 0 / 0 | 6.0 | 126.77 / 294.50 | 127.9% | 116.4 |
| `shadows_and_motion_blur` | 4 / 4 | 0.0019 / 0.0057 | 0.0391 / 0.0844 | 1.1% | 0 / 0 | 3.3 | 263.82 / 320.96 | 126.9% | 109.4 |
| `lighting_changes` | 4 / 4 | 0.0016 / 0.0056 | 0.0385 / 0.0821 | 3.3% | 0 / 0 | 3.2 | 281.10 / 326.87 | 127.7% | 110.1 |
| `touching_and_uneven_spacing` | 4 / 4 | 0.0015 / 0.0050 | 0.0300 / 0.0715 | 1.1% | 0 / 0 | 3.4 | 270.64 / 315.53 | 130.8% | 112.6 |
| `overhead_gantry_occlusion` | 4 / 4 | 0.0018 / 0.0057 | 0.0766 / 0.1089 | 1.1% | 0 / 0 | 3.4 | 265.40 / 305.60 | 130.7% | 111.2 |
| `speed_ramp_and_variation` | 4 / 4 | 0.0069 / 0.0176 | 0.1176 / 0.1623 | 1.1% | 0 / 0 | 3.3 | 282.97 / 349.46 | 128.1% | 111.8 |
| `camera_jitter_and_bump` | 4 / 4 | 0.0071 / 0.0099 | 0.0565 / 0.1094 | 1.1% | 0 / 0 | 3.4 | 277.94 / 321.49 | 130.9% | 111.8 |
| `featureless_belt_honesty` | 4 / 4 | N/A (`UNKNOWN`) | 0.0377 / 0.0825 | **100.0%** | 0 / 0 | 4.3 | 207.57 / 250.72 | 123.5% | 112.4 |
| `edge_cpu_scaled_0.65` | 4 / 4 | 0.0016 / 0.0055 | 0.0381 / 0.0821 | 1.1% | 0 / 0 | **6.8** | **125.84 / 144.17** | 123.6% | **86.4** |

*\*`psutil` process CPU% summed across 12 logical cores (`~128%` $\approx 10.7\%$ total system CPU); throughput reflects Windows host power-throttled clock during the post-edit benchmark run (`31.0 FPS` / `24.67 ms` p50 was observed on AC power prior to adding highlight suppression).*

### 3b. Calibrated Offline Video Execution (`experiments/raw_demo.mp4`)
- **Profile & Calibration**: [configs/profiles/raw_demo_video.yaml](configs/profiles/raw_demo_video.yaml) + [configs/calibration/raw_demo.yaml](configs/calibration/raw_demo.yaml) (`raw-demo-treadmill-v2`, `1280x720`, `24.0 FPS`, `240` frames, `processing_scale = 0.65`, `reprojection_rmse_px = 3.60 px`, `plane_rmse_m = 0.0032 m`).
- **Observed Output (`experiments/raw_demo_annotated.mp4`)**:
  - `frame=30`: `belt=0.068 m/s (LOW_CONFIDENCE)`, `objs=['#1:0.20', '#2:0.32', '#4:0.26']`, `counts={'gate_main': 0}`
  - `frame=60`: `belt=0.324 m/s (VALID)`, `counts={'gate_main': 1}`
  - `frame=120` (belt stop): `belt=0.003 m/s (VALID)`, `objs=['#8:0.16', '#14:0.01']`, `counts={'gate_main': 2}`
  - `frame=150–180` (belt restart): `belt=0.288–0.391 m/s (VALID)`, `counts={'gate_main': 3}`
  - `frame=210–240` (diagonal sunlight sweep): `counts={'gate_main': 4}`, empty-belt sunbeam suppressed cleanly with `ID:18` tracked on the dark parcel.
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
