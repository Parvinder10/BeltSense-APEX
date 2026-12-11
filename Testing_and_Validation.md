# Testing & Validation Report — BeltSense APEX

## 1. Validation Tiers & Honesty Statement
- **Tier 1 (Synthetic & Recorded-Video Simulation)**: **EXECUTED** — `25/25` automated tests (`pytest`), `12` ground-truth scenarios + `8` ablations (`benchmarks/results.json`), `.avi` video ingestion, background threading, WebSocket `/ws/telemetry` streaming, and an annotated synthetic simulation demo video ([assets/demo_images/synthetic_conveyor_demo.mp4](assets/demo_images/synthetic_conveyor_demo.mp4), `270` frames, `6/6` crossings).
- **Tier 2 (Physical Tabletop Prototype)**: **NOT TESTED** — Host webcam `0` verified openable (`1280x720`), but zero physical conveyor videos or ruler/tachometer ground-truth datasets exist in `experiments/` yet.
- **Tier 3 (Factory / Industrial Line)**: **NOT TESTED** — No factory footage, hardware encoder, or PLC integration tested.

---

## 2. Automated Unit & Integration Suite (`pytest`)
Command: `pytest` — **25 / 25 passed in 11.75s**:
- [tests/unit/test_calibration_geometry.py](tests/unit/test_calibration_geometry.py) (`5 passed`)
- [tests/unit/test_conveyor_motion.py](tests/unit/test_conveyor_motion.py) (`4 passed`)
- [tests/unit/test_perception.py](tests/unit/test_perception.py) (`4 passed`)
- [tests/unit/test_physics_counting_behavior.py](tests/unit/test_physics_counting_behavior.py) (`4 passed` — includes ROI-clipped slip & stalled-reversal jitter guards)
- [tests/unit/test_tracker.py](tests/unit/test_tracker.py) (`4 passed` — includes pure-NumPy Hungarian exact rectangular assignment verification)
- [tests/integration/test_end_to_end_pipeline.py](tests/integration/test_end_to_end_pipeline.py) (`1 passed`)
- [tests/integration/test_video_streaming_and_scaling.py](tests/integration/test_video_streaming_and_scaling.py) (`3 passed` — `CalibrationModel.scaled()`, `.avi` video + `start_background()` + WebSocket, rolling surface-flow cue)

---

## 3. Ground-Truth Scenario Benchmarks (`benchmarks/results.json`)
Executed post-fix with `cv2.setNumThreads(2)` (`12` logical CPU cores, `90` frames/scenario at `30 Hz` nominal). Pre-fix baseline preserved in [benchmarks/results_before_audit_fixes.json](benchmarks/results_before_audit_fixes.json).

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

*\*`psutil` process CPU% summed across 12 logical cores (`~133%` $\approx 11\%$ total system CPU).*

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
