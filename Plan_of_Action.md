# Plan of Action — BeltSense APEX

## 1. Problem Framing
Industrial conveyor monitoring fails when algorithms operate in raw pixels, assume a fixed overhead camera, hardcode object classes (e.g. brown cardboard boxes), or equate object speed with belt speed. **BeltSense APEX** solves this by projecting all visual measurements into a calibrated metric **Conveyor Reference Frame ($\mathcal{F}_C$)** and decoupling four distinct physical signals:
1. Camera movement / vibration.
2. Independent conveyor surface movement.
3. Individual object translation on the conveyor.
4. Relative motion and behaviour anomalies ($v_{\text{rel}} = v_{\text{obj}} - v_{\text{belt}}$).

---

## 2. Implemented Approach & Rationale

1. **Angle-Invariant Metric Geometry (`calibration/`)**
   - *Approach*: Full pinhole intrinsics ($K$, Brown–Conrady distortion) + $SE(3)$ camera-to-belt extrinsics solved via ChArUco (`solvePnP` + LM) or planar homography-initialized `solvePnP` correspondences. Pixel observations intersect the $Z_C=0$ support plane via ray-plane intersection.
   - *Why*: Eliminates perspective foreshortening distortion across arbitrary camera angles so tracking, spacing, and counting lines remain physically invariant in meters and $\text{m/s}$.

2. **Camera Motion Separation (`motion/camera_compensation.py`)**
   - *Approach*: Track static exterior background features outside the dilated belt ROI using forward-backward Lucas–Kanade + RANSAC similarity, with ORB matching fallback against the initial reference frame.
   - *Why*: Prevents camera shake from corrupting belt speed estimates and detects persistent camera bumps (`CAMERA_MOVED`) before invalid coordinates corrupt downstream counts.

3. **Markerless Conveyor Speed Estimation (`motion/conveyor_estimator.py`, `motion/conveyor_models.py`)**
   - *Approach*: Sample only unoccluded, non-glare belt pixels (excluding dilated object masks and optionally restricting to roller sub-ROIs). Run `multi_region_lk` (single-pass vectorized Shi–Tomasi + grid-cell bucketing + forward-backward check + metric RANSAC) alongside bird's-eye rectified `phase_corr`, fused in `hybrid_consensus`.
   - *Why*: Rejects moving/stalled objects on the belt, survives partial occlusion, cross-checks two independent estimators, and outputs `UNKNOWN` when belt texture or coverage is insufficient instead of fabricating a speed.

4. **Object-Agnostic Adaptive Perception (`perception/`)**
   - *Approach*: Track-frozen adaptive background modelling (MOG2 + CIE $L^*a^*b^*$ appearance distance) with global reference-luminance normalization, Lab/gradient shadow suppression, evidence-gated watershed splitting (requiring constriction/edge seam evidence), and an optional ONNX Runtime GPU/CPU fusion hook (`HybridFusedPerceiver`).
   - *Why*: Detects arbitrary unseen package shapes, colors, and sizes without hardcoded category filters, keeps stalled objects visible, resists lighting shifts/shadows, and avoids blindly over-splitting single elongated packages.

5. **World-Frame Tracking, Counting & Behaviour Analytics (`tracking/`, `physics/`, `analytics/`)**
   - *Approach*: 6-state $\mathcal{F}_C$ Kalman filter (`[x, y, vx, vy, ax, ay]`) using true monotonic `dt_s`, two-stage Hungarian association with appearance re-ID, explicit `TRACK_AMBIGUOUS` flagging on unresolved merged blobs, deterministic segment-crossing counting FSM (`CountingEngine`), and persistence-gated `BehaviorAnalyzer` (`MEASURED` vs `SUSPECTED`).
   - *Why*: Preserves object identity across brief occlusions, prevents duplicate/jitter boundary counts, and separates physical faults (slip, stall, congestion, reversal) from transient noise.

6. **Self-Diagnostics, Replay & Profiling (`diagnostics/`, `app/`, `benchmarks/`)**
   - *Approach*: Real-time `SelfDiagnosticsMonitor`, JSONL `AuditLogger`, deterministic `DatasetRecorder`/`ReplaySource`, FastAPI + WebSocket/MJPEG UI (Operator & Engineer modes), and `cProfile`-guided optimization (moving `nvidia-smi` polling off the frame loop and vectorizing corner detection).
   - *Why*: Guarantees measurable latency, reproducible ground-truth validation, and honest operational trust indicators.
