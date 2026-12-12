# Task Explanation — Guardex Task 1 (BeltSense APEX)

## 1. Core Engineering Problem
Detecting bounding boxes in pixel space is insufficient for industrial conveyor analytics:
- Oblique camera mounting makes pixel-per-millimeter scale spatially non-uniform across the belt.
- Camera vibration or bumps create apparent image motion unrelated to belt or package movement.
- Real packaging lines transport arbitrary unseen shapes, sizes, and materials that can slip, stall, touch, roll, or experience sudden stops and lighting shifts.

**BeltSense APEX** resolves this by mapping visual measurements into a calibrated metric **Conveyor Reference Frame ($\mathcal{F}_C$)** and independently estimating camera motion, conveyor surface velocity, individual object kinematics, and deterministic boundary counts with explicit validity states (`VALID`, `LOW_CONFIDENCE`, `UNKNOWN`, `TRACK_AMBIGUOUS`, `CAMERA_MOVED`, `CALIBRATION_INVALID`, `TRACK_LOST`).

---

## 2. First-Principles Physics & Engineering Reasoning
1. **Metric Ray-Plane Projection ($\mathcal{F}_C$)**: Undistorted pixel coordinates intersect the $Z_C = 0$ support plane via $SE(3)$ camera-to-belt geometry ($\mathbf{X}_C = \mathbf{C}_C + \lambda \mathbf{d}_C$). Velocity uses monotonic elapsed frame timestamps ($\mathbf{v} = d\mathbf{p}/dt$).
2. **Monocular Physical Limits**: A single RGB camera cannot measure mass, friction coefficient $\mu$, or unconstrained height $h$ of unknown objects; elevated edges incur radial parallax bias, and textureless belts have unobservable surface motion (`UNKNOWN`).
3. **Hybrid Decoupled Architecture**:
   - **Camera Compensation**: Static exterior anchors outside the belt ROI isolate camera jitter/bumps (`CAMERA_MOVED`).
   - **Belt Speed**: Unoccluded belt texture is tracked via multi-region forward-backward Lucas–Kanade + RANSAC and cross-checked with bird's-eye rectified phase correlation.
   - **Object-Agnostic Discovery**: Track-frozen MOG2 + reference-luminance-normalized CIE $L^*a^*b^*$ + shadow suppression segments unseen objects without hardcoded classes, with optional ONNX Runtime fusion.
   - **Tracking & Counting**: A 6-state $\mathcal{F}_C$ Kalman filter with pure-NumPy Hungarian assignment and ROI-clipping/ambiguity guards feeds a duplicate-proof finite-segment crossing FSM.

---

## 3. Architecture & Engineering Summary

BeltSense APEX separates camera motion, independent conveyor surface velocity, and individual package motion inside calibrated metric conveyor coordinates ($\mathcal{F}_C$). After ChArUco or planar $SE(3)$ calibration, static exterior anchors compensate for camera shake and flag persistent shifts (`CAMERA_MOVED`). Object discovery remains category-agnostic using track-frozen MOG2, luminance-normalized CIE $L^*a^*b^*$ appearance, shadow/highlight suppression, and evidence-gated watershed splitting (with an optional ONNX Runtime interface). Excluding dilated object masks, belt motion fuses multi-region forward-backward Lucas–Kanade optical flow with bird's-eye rectified phase correlation and RANSAC, reporting `UNKNOWN` when belt texture is unobservable. A 6-state $\mathcal{F}_C$ Kalman tracker with Hungarian assignment feeds deterministic boundary-crossing counts and persistence-gated relative-velocity analytics ($v_{\text{rel}} = v_{\text{obj}} - v_{\text{belt}}$).

---

## 4. Validation & Observed Trade-Offs

The pipeline passes `25` automated unit and integration tests (`pytest`, `13.23 s`), `12` synthetic ground-truth scenarios plus `8` ablations ([benchmarks/results.json](benchmarks/results.json)), and an offline calibrated test video ([experiments/raw_demo_annotated.mp4](experiments/raw_demo_annotated.mp4), `240` frames, `count_line = 6/6`) covering oblique (`38°`) and top-down (`0°`) angles, touching pairs, 5-frame gantry occlusion, speed ramps, stop/restart, lighting steps, diagonal sunlight highlights, cast shadows, camera vibration/bumps, and featureless belts. Across synthetic benchmarks, the system achieved `0` count errors, `0` ID switches, belt speed MAE of `0.0014–0.0106 m/s`, and `27.1 FPS` (`31.2 ms` p50, `92.6 MB` peak RAM) at `0.65x` scaling. Auditing identified and resolved ROI-entry false `SLIPPING` flags, stalled-jitter `DIRECTION_REVERSAL` noise, frame-1 startup ghosts, diagonal highlight false foreground, transient-ambiguity crossing drops, silent worker-thread crashes, and `scipy` memory overhead. Remaining boundaries: physical ruler/tachometer ground truth and factory camera runs are unverified, single-camera RGB cannot measure unconstrained 3D height or mass/friction, and textureless belts require a hardware encoder.
