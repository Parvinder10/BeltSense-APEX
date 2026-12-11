# BeltSense APEX
**Physics-Aware, Markerless Industrial Conveyor Intelligence**

BeltSense APEX is a modular, real-time computer-vision system that observes conveyor-based material transport in calibrated metric **Conveyor Coordinates ($\mathcal{F}_C$)**. It estimates independent conveyor velocity, per-object velocity and relative motion, deterministic boundary counts, camera vibration/shift, and physics-aware behaviour anomalies with explicit measurement validity (`VALID`, `LOW_CONFIDENCE`, `UNKNOWN`, `TRACK_AMBIGUOUS`, `CAMERA_MOVED`, `CALIBRATION_INVALID`, `TRACK_LOST`).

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
        └──► WorldFrameTracker (6-state F_C Kalman + 2-stage Hungarian + ambiguity guard)
                ├──► PhysicsKinematicsEngine (v_rel = v_obj - v_belt, lane spacing)
                ├──► CountingEngine (deterministic crossing FSM, audit log)
                ├──► BehaviorAnalyzer (slip, stall, reversal, congestion, spacing)
                └──► SelfDiagnosticsMonitor ──► FastAPI / WebSocket / MJPEG Dashboard
```

Detailed module breakdown: [architecture.md](architecture.md), [physics_and_measurement.md](physics_and_measurement.md), [algorithm_decisions.md](algorithm_decisions.md).

---

## Installation

Tested on Windows with Python `3.11.0` (`NVIDIA GeForce RTX 3050 Laptop GPU 4096 MiB`, `12` logical CPU cores):

```powershell
cd "d:\guardex ai\BeltSense-APEX"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Execution

- **Run unit & integration tests (20 tests)**:
  ```powershell
  pytest
  ```
- **Run reproducible benchmarks & ablations**:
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
- **Run video / deterministic replay**:
  ```powershell
  python run.py run --profile configs/profiles/tabletop_webcam.yaml --source path/to/video.mp4 --no-ui
  python run.py replay --dataset experiments/demo_capture --profile configs/profiles/tabletop_webcam.yaml
  ```

---

## Configuration

Installations are configured via YAML profiles in `configs/profiles/` validated by `InstallationProfile` ([core/config.py](core/config.py)):
- `configs/profiles/tabletop_webcam.yaml`: USB webcam / tabletop development (`hybrid_consensus` + `hybrid_classical`, Engineer UI).
- `configs/profiles/industrial_flat_belt.yaml`: Multi-lane 1080p60 deployment (`hybrid_fused` ONNX + classical, Operator UI).
- `configs/profiles/industrial_edge_cpu.yaml`: CPU-only edge deployment (`processing_scale: 0.75`, `multi_region_lk`).
- `configs/profiles/roller_conveyor.yaml`: Passive/powered roller conveyor (`UNKNOWN` passive surface fallback without false slip alarms).

Key configuration sections: `camera`, `calibration`, `conveyor` (`conveyor_type`, `lanes`, `counting_lines`), `motion`, `perception`, `tracking`, `analytics`, and `runtime`.
