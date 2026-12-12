# BeltSense APEX
**Physics-Aware, Markerless Industrial Conveyor Intelligence**

BeltSense APEX is a modular, real-time computer-vision system that observes conveyor-based material transport in calibrated metric **Conveyor Coordinates ($\mathcal{F}_C$)**. It estimates independent conveyor surface velocity, individual object speeds and relative motion, deterministic boundary counts, camera vibration/shift, and physics-aware behaviour anomalies with explicit measurement validity (`VALID`, `LOW_CONFIDENCE`, `UNKNOWN`, `TRACK_AMBIGUOUS`, `CAMERA_MOVED`, `CALIBRATION_INVALID`, `TRACK_LOST`).

> [!NOTE]
> **Demo & Validation Scope**: The **Practical Implementation** section below shows BeltSense APEX running on an offline calibrated test video ([experiments/raw_demo_annotated.mp4](experiments/raw_demo_annotated.mp4), without independent physical ruler/tachometer ground truth). Benchmark metrics (`benchmarks/results.json`) and HUD previews under **Synthetic Simulation** come from calibrated OpenCV synthetic runs. Physical line / PLC integration remains unverified; see [Testing_and_Validation.md](Testing_and_Validation.md) and [Demo_Guide.md](Demo_Guide.md).

---

## Practical Implementation

![Practical Implementation Demo](assets/demo_images/raw_demo_annotated.gif)

*Clean operator-mode output (`560x315` preview loop) showing live `BELT` speed (`m/s`), unique boundary `COUNT` (`6/6`), and per-object speeds without clutter.*

### Direct Demo Video & Configuration Links
- **Annotated Output Video (`24 FPS`, `10 s`, Clean Operator HUD):**
  - GitHub Viewer: https://github.com/Parvinder10/BeltSense-APEX/blob/main/experiments/raw_demo_annotated.mp4
  - Direct MP4 Download: https://github.com/Parvinder10/BeltSense-APEX/raw/main/experiments/raw_demo_annotated.mp4
  - Video Profile & Calibration: [configs/profiles/raw_demo_video.yaml](configs/profiles/raw_demo_video.yaml) | [configs/calibration/raw_demo.yaml](configs/calibration/raw_demo.yaml) (`plane_rmse_m = 0.0032 m`, `reprojection_rmse_px = 3.60 px`)
- **Observed Results on Test Clip (`240` frames):**
  - **Unique Boundary Count (`count_line`)**: **`6 / 6`** (`snack pouch -> tin can -> taped carton #1 -> small carton #2 + taped carton #3 -> dark parcel`).
  - **Independent Belt Speed & Stop/Restart**: Tracks `0.324 m/s` moving, drops to `0.003 m/s (VALID)` during conveyor pause, and recovers to `0.392 m/s` on restart.
  - **Challenging Conditions**: Splits uneven-sized touching cardboard boxes, preserves crossings through transient overlaps, and suppresses sweeping diagonal sunlight glare.

---

## Synthetic Simulation Previews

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
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## Execution

```powershell
# 1. Run unit & integration tests (25 tests)
.\.venv\Scripts\python.exe -m pytest -q

# 2. Run calibrated offline test video in clean operator mode
.\.venv\Scripts\python.exe run.py run --profile configs/profiles/raw_demo_video.yaml --no-ui --mode operator --save-video experiments/raw_demo_annotated.mp4

# 3. Run reproducible benchmark & ablation suite (12 scenarios + 8 ablations)
.\.venv\Scripts\python.exe benchmarks/run_benchmarks.py

# 4. Generate printable ChArUco board & run SE(3) belt-plane calibration
.\.venv\Scripts\python.exe run.py calibrate-board --out assets/charuco_board.png
.\.venv\Scripts\python.exe run.py calibrate --images-dir assets/calib_imgs --belt-image assets/belt_plane.png --out configs/calibration/site.yaml

# 5. Live camera FastAPI dashboard (http://127.0.0.1:8080) & deterministic replay
.\.venv\Scripts\python.exe run.py run --profile configs/profiles/tabletop_webcam.yaml --source 0
.\.venv\Scripts\python.exe run.py replay --dataset experiments/cctv_demo_01 --profile configs/profiles/tabletop_webcam.yaml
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

## Repository Structure

```text
BeltSense-APEX/
├── adapters/      # Camera, video & deterministic replay sources
├── analytics/     # Crossing counting FSM & physics behaviour rules
├── app/           # Threaded pipeline, HUD overlay & FastAPI/WebSocket server
├── assets/        # Printable ChArUco board & demo previews
├── benchmarks/    # Ground-truth scenario suite & measured JSON outputs
├── calibration/   # Intrinsics, ChArUco & planar SE(3) ray-plane geometry
├── configs/       # Site calibration YAMLs & deployment profiles
├── core/          # Config schemas, monotonic clocks & telemetry models
├── diagnostics/   # Self-diagnostics, validity states & JSONL audit logging
├── docs/          # Architecture, setup & audit documentation
├── experiments/   # Annotated output video (raw inputs excluded via .gitignore)
├── motion/        # Camera compensation & markerless belt speed estimators
├── perception/    # Track-frozen MOG2 + Lab segmentation & ONNX interface
├── physics/       # Conveyor-frame kinematics & relative motion
├── scripts/       # Dataset capture utility
├── tests/         # 25 unit & integration tests (pytest)
├── tracking/      # 6-state Kalman filter & Hungarian multi-object tracker
└── run.py         # CLI entrypoint (run, calibrate, calibrate-board, replay)
```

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
