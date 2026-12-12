# BeltSense APEX
**Physics-Aware, Markerless Industrial Conveyor Intelligence**

BeltSense APEX is a modular, real-time computer-vision system that observes conveyor-based material transport in calibrated metric **Conveyor Coordinates ($\mathcal{F}_C$)**. It estimates independent conveyor surface velocity, individual object speeds and relative motion, deterministic boundary counts, camera vibration/shift, and physics-aware behaviour anomalies with explicit measurement validity (`VALID`, `LOW_CONFIDENCE`, `UNKNOWN`, `TRACK_AMBIGUOUS`, `CAMERA_MOVED`, `CALIBRATION_INVALID`, `TRACK_LOST`).

> [!NOTE]
> **Demo & Validation Scope — Synthetic Simulation Only**: All demo previews, videos, and benchmark metrics currently in this repository are generated from **calibrated synthetic conveyor simulations** processed end-to-end by `BeltSensePipeline`. Live physical tabletop webcam and factory-line recordings are **not yet executed**; see [Demo_Guide.md](Demo_Guide.md) and [Testing_and_Validation.md](Testing_and_Validation.md) for physical recording and ground-truth instructions.

---

## Demo & Visual Previews (Synthetic Simulation)

![Synthetic Conveyor Simulation Demo](assets/demo_images/synthetic_conveyor_demo.gif)

- **Full-Resolution Synthetic Simulation Demo Video (`30 FPS`, `9 s`)**: [assets/demo_images/synthetic_conveyor_demo.mp4](assets/demo_images/synthetic_conveyor_demo.mp4) — demonstrates unique boundary counting (`gate_main: 6`), individual object speeds, independent belt speed, touching circular objects, belt stop/restart (`0.000 m/s`), lighting shift (`0.72x`), and `[SLIPPING]` / `[STALLED]` detection (*synthetic simulation, not physical camera footage*).

| Engineer Mode (`38°` Oblique View, Flow Vectors & Metric Tracks) | Operator Mode (Slip & Stall Physics Detection) |
| :---: | :---: |
| ![Engineer Mode HUD](assets/demo_images/engineer_hud_oblique_38deg.png) | ![Operator Mode HUD](assets/demo_images/operator_hud_slip_stall.png) |

- Printable ChArUco calibration target: [assets/charuco_board.png](assets/charuco_board.png)
- Physical CCTV-style tabletop recording & validation guide: [Demo_Guide.md](Demo_Guide.md)

---

## Architecture Overview

```text
Camera / Replay / Video ──► FramePacket (t_mono_ns, frame_id)
                                │
        ┌───────────────────────┴───────────────────────┐
        ▼                                               ▼
CameraMotionCompensator                     CalibrationModel (K, dist, SE(3))
(static exterior anchors)                               │
        │                                               ▼
        ├──► ObjectPerception (belt ROI, track-frozen MOG2 + Lab + shadow suppression + optional ONNX)
        │       └──► MetricDetections (F_C) + union object_mask
        │
        ├──► MarkerlessConveyorEstimator (unoccluded belt ROI, multi-region LK + BEV phase corr)
        │       └──► v_belt (m/s) + observability + ValidityStatus
        │
        └──► WorldFrameTracker (6-state F_C Kalman + NumPy Hungarian + ambiguity guard)
                ├──► PhysicsKinematicsEngine (v_rel = v_obj - v_belt, rolling cue, spacing)
                ├──► CountingEngine (deterministic crossing FSM, audit log)
                ├──► BehaviorAnalyzer (slip, stall, reversal, congestion, spacing)
                └──► SelfDiagnosticsMonitor ──► FastAPI / WebSocket / MJPEG Dashboard
```

---

## Installation

```powershell
git clone https://github.com/Parvinder10/BeltSense-APEX.git
cd BeltSense-APEX
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Execution

- **Run unit & integration tests (`25` tests)**:
  ```powershell
  pytest
  ```
- **Run reproducible benchmarks & ablations (`12` scenarios + `8` ablations)**:
  ```powershell
  python benchmarks/run_benchmarks.py
  ```
- **Generate printable ChArUco calibration board**:
  ```powershell
  python run.py calibrate-board --out assets/charuco_board.png
  ```
- **Run ChArUco intrinsic + $SE(3)$ belt-plane calibration**:
  ```powershell
  python run.py calibrate --images-dir assets/calib_imgs --belt-image assets/belt_plane.png --out configs/calibration/site.yaml
  ```
- **Run live camera with FastAPI Dashboard (`http://127.0.0.1:8080`)**:
  ```powershell
  python run.py run --profile configs/profiles/tabletop_webcam.yaml --source 0
  ```
- **Run calibrated test video (`experiments/raw_demo.mp4`) without webcam**:
  ```powershell
  .\.venv\Scripts\python.exe run.py run --profile configs/profiles/raw_demo_video.yaml --no-ui --mode engineer --save-video experiments/raw_demo_annotated.mp4
  ```
- **Export annotated CCTV-style demo video / deterministic replay**:
  ```powershell
  python run.py run --profile configs/profiles/tabletop_webcam.yaml --source experiments/cctv_demo_01 --no-ui --mode engineer --save-video experiments/cctv_demo_annotated.mp4
  python run.py replay --dataset experiments/cctv_demo_01 --profile configs/profiles/tabletop_webcam.yaml
  ```

---

## Configuration

Installations are configured via YAML profiles under [configs/profiles/](configs/profiles/) validated by `InstallationProfile` ([core/config.py](core/config.py)):
- [configs/profiles/raw_demo_video.yaml](configs/profiles/raw_demo_video.yaml): Calibrated offline video profile paired with [configs/calibration/raw_demo.yaml](configs/calibration/raw_demo.yaml) (`raw-demo-treadmill-v2`, `1280x720`, `24 FPS`, `processing_scale: 0.65`).
- [configs/profiles/tabletop_webcam.yaml](configs/profiles/tabletop_webcam.yaml): USB webcam / tabletop setup (`hybrid_consensus` + `hybrid_classical`, Engineer UI).
- [configs/profiles/industrial_flat_belt.yaml](configs/profiles/industrial_flat_belt.yaml): Multi-lane 1080p60 deployment (`hybrid_fused` ONNX + classical, Operator UI).
- [configs/profiles/industrial_edge_cpu.yaml](configs/profiles/industrial_edge_cpu.yaml): CPU-only edge deployment (`processing_scale: 0.75`, `multi_region_lk`).
- [configs/profiles/roller_conveyor.yaml](configs/profiles/roller_conveyor.yaml): Passive/powered roller conveyor (`UNKNOWN` passive surface fallback without false slip alarms).

---

## Documentation

| Document | Purpose |
| :--- | :--- |
| [Plan_of_Action.md](Plan_of_Action.md) | Engineering approach and architectural rationale |
| [Task_Explanation.md](Task_Explanation.md) | Physics reasoning, observability limits & project summary |
| [Testing_and_Validation.md](Testing_and_Validation.md) | Test cases, ground-truth errors, FPS, latency, CPU/RAM & status matrix |
| [Demo_Guide.md](Demo_Guide.md) | CCTV-style physical setup, calibration & recording walkthrough |
| [docs/architecture_and_physics.md](docs/architecture_and_physics.md) | Full architecture, state machines, projection math & algorithm trade-offs |
| [docs/setup_and_deployment.md](docs/setup_and_deployment.md) | Camera calibration, physical ground-truth procedure & deployment profiles |
| [docs/audit_and_limitations.md](docs/audit_and_limitations.md) | Full-stack validation audit, ablations, experiment log & limitations |
