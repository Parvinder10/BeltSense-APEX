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

## 3. Candidate Drafts for Mandatory Form Answers
> **Important Note**: Rewrite both drafts below in your own words before submitting. All technical claims and metrics match the verified implementation and [Testing_and_Validation.md](Testing_and_Validation.md).

### Mandatory Form Answer 1 — Technical Approach & Architecture
> *Draft (rewrite in your own words):*  
> I built **BeltSense APEX**, a calibrated, markerless conveyor perception pipeline that separates camera motion, independent belt surface velocity, and individual object motion in metric conveyor coordinates ($\mathcal{F}_C$). After ChArUco/planar $SE(3)$ calibration, static background features outside the belt ROI compensate for camera jitter and flag persistent shifts (`CAMERA_MOVED`). Object discovery runs without hardcoded categories using track-frozen MOG2, luminance-normalized CIE $L^*a^*b^*$ appearance, shadow suppression, and evidence-gated watershed splitting (with an optional ONNX detector interface). Excluding inflated object masks, the belt estimator fuses multi-region forward-backward Lucas–Kanade optical flow with bird's-eye rectified phase correlation and RANSAC—reporting `UNKNOWN` when belt texture is absent rather than guessing. Finally, a 6-state $\mathcal{F}_C$ Kalman tracker feeds a deterministic boundary-crossing FSM and persistence-gated relative-velocity analytics (`v_rel = v_obj - v_belt`).

### Mandatory Form Answer 2 — Validation, Challenges & Limitations
> *Draft (rewrite in your own words):*  
> I validated the full pipeline across `25` automated unit/integration tests (`pytest` passed in `32.24 s`), `12` synthetic ground-truth scenarios plus `8` ablations (`benchmarks/results.json`), and an offline calibrated test clip (`experiments/raw_demo.mp4`, `240` frames, `gate_main = 4`) covering oblique (`38°`) and top-down (`0°`) angles, touching pairs, 5-frame gantry occlusion, speed ramps, stop/restart, lighting steps, diagonal sunlight highlights, cast shadows, camera vibration/bumps, and featureless belts. Across the synthetic runs, the system achieved `0` count errors, `0` ID switches, belt speed MAE of `0.0014–0.0106 m/s`, and `86.4–97.2 MB` peak RAM at `0.65x` edge-CPU scaling. During auditing, I caught and fixed ROI-entry false `SLIPPING` flags, stalled-jitter `DIRECTION_REVERSAL` noise, frame-1 startup ghosts, diagonal highlight false foreground, silent worker-thread crash risk, and `scipy` memory overhead under tight RAM. Key remaining limitations: independent physical ruler/tachometer ground truth and factory camera runs are not yet executed, single-camera RGB cannot measure unconstrained 3D height or mass/friction, and featureless belts require a hardware encoder.
