# Architecture, Physics & Algorithm Decisions


---

# BeltSense APEX — System Architecture

## 1. Architectural Principles
1. **Metric-First Separation**: Pixel coordinates never leak into tracking, kinematics, counting, or behaviour analytics. All downstream logic executes in calibrated **Conveyor Coordinates ($\mathcal{F}_C$)** with monotonic hardware/system timestamps.
2. **Plugin & Hardware Abstraction**: Camera sources, conveyor mechanism estimators, object perceivers, and event sinks implement clean Python Protocols (`interfaces/`), allowing tabletop webcams, recorded videos, GigE/USB3 industrial cameras, and future RGB-D sensors to share the exact same core engine.
3. **Honest Observability**: Every measurement carries a `MeasurementValidity` status (`VALID`, `LOW_CONFIDENCE`, `UNKNOWN`, `TRACK_AMBIGUOUS`, `CAMERA_MOVED`, `CALIBRATION_INVALID`, `TRACK_LOST`) backed by quantitative evidence.
4. **Real-Time Bounded Execution**: Capture, processing, and UI/API serving run on decoupled threads/async loops connected by bounded queues with timestamp preservation and explicit drop-oldest backpressure under overload.

---

## 2. High-Level System Architecture Diagram

```text
+------------------------------------------------------------------------------+
|                         1. ADAPTERS & INGEST LAYER                           |
|  [OpenCV USB/RTSP Cam]  [Video/Dataset Replayer]  [Future GigE / RGB-D]      |
|  [Encoder / PLC / Simulator Input]  --->  FramePacket (frame, t_mono, seq)   |
+--------------------------------------+---------------------------------------+
                                       | Bounded Frame Queue (maxsize=4, drop-oldest)
                                       v
+------------------------------------------------------------------------------+
|                    2. CALIBRATION & CAMERA COMPENSATION                      |
|  * CalibrationModel (K, dist, SE(3) cam<->belt, belt ROI & lane geometry)    |
|  * CameraMotionCompensator (static background anchor tracking + RANSAC)      |
|    -> Emits camera_shift_px, vibration_rms, CAMERA_MOVED / CALIB_INVALID     |
+------------------+-----------------------------------+-----------------------+
                   | Undistorted + Compensated Frame   | Static BG Mask + Shift
                   v                                   v
+----------------------------------+   +---------------------------------------+
|  3A. MARKERLESS CONVEYOR MOTION  |   |  3B. OBJECT-AGNOSTIC PERCEPTION       |
|  * ConveyorModelPlugin:          |   |  * Adaptive Belt-Background Subtractor|
|    - FlatBeltEstimator (Multi-   |   |  * Shadow / Reflection Suppression    |
|      Region LK + FB Check +      |   |  * Generic Instance / Contour Proposal|
|      Phase Corr + RANSAC)        |   |  * Optional ONNX/Open-Set Refiner     |
|    - Roller/Slat/Curved Modes    |   |  * Motion-Assisted Object Discovery   |
|  * Excludes Object Masks + Cam   |   +-------------------+-------------------+
|    Motion -> v_belt, confidence  |                       | Metric Detections
+------------------+---------------+                       | (base polygon, bbox,
                   |                                       |  appearance feat)
                   v                                       v
+------------------------------------------------------------------------------+
|                    4. WORLD-FRAME MULTI-OBJECT TRACKING                      |
|  * F_C Kalman Filter [x, y, vx, vy, ax, ay] (belt-coupled & independent)     |
|  * Two-Stage Hungarian Association (Mahalanobis + Metric IoU + Appearance)   |
|  * Touching-Object Ambiguity & Split-Guard Engine (no blind splitting)       |
+--------------------------------------+---------------------------------------+
                                       | TrackedObjects (ID, state, cov, hist)
                                       v
+------------------------------------------------------------------------------+
|                5. PHYSICS KINEMATICS, COUNTING & BEHAVIOUR                   |
|  * KinematicsEstimator: v_obj, a_obj, v_rel = v_obj - v_belt, yaw, roll cue  |
|  * CountingEngine: Multi-line, lane & direction-aware event state machine    |
|  * BehaviourAnalyzer: Slip, stall, congestion, reversal, collision, decel    |
+--------------------------------------+---------------------------------------+
                                       | FrameTelemetrySnapshot
                                       v
+------------------------------------------------------------------------------+
|                6. DIAGNOSTICS, UI & INDUSTRIAL INTERFACES                    |
|  * HealthMonitor (blur, texture, occlusion, FPS, latency, drift, drops)      |
|  * FastAPI + WebSocket Telemetry / Operator & Engineer UI Dashboard          |
|  * Deterministic Dataset Recorder / JSONL Audit Exporter                     |
+------------------------------------------------------------------------------+
```

---

## 3. Data-Flow Diagram (Per Frame Tick)

```text
[Camera / Replay] --(FramePacket: img, t_ns, frame_id)--> [Capture Queue]
   |
   +--> [Diagnostics: Frame Timing & Quality (Blur/Exposure/Drop Check)]
   |
   +--> [CameraMotionCompensator] (uses static exterior ROI outside belt)
   |       |-- estimates H_cam(t), dx_cam, dy_cam, rot_cam
   |       |-- flags CAMERA_MOVED if shift > recalibration_threshold
   |
   +--> [ObjectPerceptionEngine] (masked to belt ROI)
   |       |-- produces foreground/instance masks & base-contact contours
   |       |-- projects pixels -> F_C metric coordinates via CalibrationModel
   |       |-- outputs List[MetricDetection] + union_object_mask(t)
   |
   +--> [ConveyorMotionEstimator] (masked to belt ROI MINUS union_object_mask)
   |       |-- warps ROI by inv(H_cam) to cancel camera jitter
   |       |-- runs multi-region sparse LK (FB-checked) + phase correlation
   |       |-- consensus RANSAC -> v_belt (m/s), direction, observability score
   |
   +--> [WorldFrameTracker]
   |       |-- predicts tracks in F_C using elapsed dt = t_k - t_{k-1}
   |       |-- detects merged/touching blobs vs prior track predictions
   |       |-- associates detections -> tracks, updates Kalman & appearance
   |
   +--> [Physics & Behaviour & Counting]
           |-- computes v_rel = v_obj - v_belt, spacing, throughput
           |-- runs deterministic line-crossing FSM -> CountEvents
           |-- evaluates persistent anomaly rules -> Measured/Suspected Alerts
           |-- bundles FrameTelemetrySnapshot -> [UI / WebSocket / Audit Log]
```

---

## 4. Core State Machines

### 4.1 Track Lifecycle State Machine
```text
                  +---> [TENTATIVE] ---(miss >= N_init_drop)---> [TERMINATED]
                  |          |
    (new det,     |   (hits >= min_hits &
     unmatched)   |    valid motion)
                  |          v
             [CONFIRMED] <======(re-associated)====== [OCCLUDED / COASTING]
               |     ^                                      ^       |
    (merged    |     | (clean split /                       |       | (miss > max_age
     contour / |     |  evidence resolved)     (missed det) |       |  or exited ROI)
     ID conflict)    |                                      |       v
               v     |                                 [TERMINATED / EXITED]
            [AMBIGUOUS] ---(unresolved > max_ambig_age)----> [TERMINATED]
```

### 4.2 Counting Boundary Event State Machine (Per Track $\times$ Counting Line)
```text
  [UNSEEN] --(first signed distance d(p, L) known)--> [SIDE_A (pre-line)]
                                                            |
        (crosses L in permitted direction,                  | d crosses 0
         track == CONFIRMED,                                v
         |v_obj| >= v_min_cross)                     [CROSSED_EMITTED]
                                                            |  (emit CountEvent once;
                                                            |   record track_id in
                                                            v   counted_set[line_id])
                                                     [COOLDOWN / LOCKED]
                                                            |
        (re-entry guard: jitter around line cannot re-trigger;
         only resets if track exits & new physical ID enters)
```

### 4.3 Measurement Trust & Diagnostics State Machine
```text
   [VALID] <---(all checks pass for K recovery frames)---+
      |                                                  |
      +--(camera jump > thresh)---------> [CAMERA_MOVED] / [CALIBRATION_INVALID]
      |
      +--(low belt texture / high outlier / blur)---> [LOW_CONFIDENCE]
      |
      +--(0 valid belt features / 100% occluded)----> [UNKNOWN]
      |
      +--(merged contour / ID conflict on track)----> [TRACK_AMBIGUOUS]
      |
      +--(track coasting without detections)--------> [TRACK_LOST]
```

---

## 5. Conveyor-Type Abstraction Design
Instead of a global scalar belt speed, `motion/conveyor_models.py` defines `ConveyorMechanismModel`:
- **`FlatBeltModel`**: Planar homogeneous surface motion $\mathbf{v}_b \in \mathbb{R}^2$ across the ROI, using multi-region texture flow + phase correlation.
- **`InclinedBeltModel`**: Same planar texture estimator in tilted $\mathcal{F}_C$ plus gravity projection vector $\mathbf{g}_C = [g \sin\alpha, 0, -g \cos\alpha]^\top$ used by behaviour analytics to distinguish expected roll-back on stoppages.
- **`SlatChainBeltModel`**: Periodic feature estimator with spatial pitch $P$ guard against temporal wagon-wheel aliasing ($v_b \Delta t \approx m P$).
- **`RollerConveyorModel`**: Masks stationary inter-roller gaps, measures circumferential motion on roller sub-ROIs, and cleanly falls back to `UNKNOWN` for passive gravity rollers when no object/roller texture motion is observable.
- **`CurvedSectionModel`**: Projects velocities onto local path tangents $\hat{\mathbf{t}}(s)$ per conveyor zone/lane.

---

## 6. Real-Time Concurrency & Resource Model
- **Capture Thread**: Reads frames at sensor cadence, stamps `t_mono_ns`, pushes into a bounded queue (`maxsize=4`, dropping oldest unconsumed frame if processing lags while recording dropped frame metrics in `Diagnostics`).
- **Processing Loop**: Strictly single-pipeline deterministic order per frame (`compensate -> perceive -> belt_motion -> track -> physics -> count -> diagnose`) to guarantee frame-aligned state without lock contention.
- **API / UI Server**: Reads immutable `FrameTelemetrySnapshot` copies via thread-safe double-buffered reference and streams MJPEG/JPEG + JSON telemetry over WebSockets without blocking the vision loop.
- **Compute Degradation**: Profile configs (`edge_cpu`, `gpu_balanced`, `high_accuracy`) tune input inference scale, dense vs sparse flow fallback, and optional ONNX segmenter execution.

---

# BeltSense APEX — Physics & Measurement Foundations

## 1. Purpose
This document establishes the physical, geometric, and kinematic equations governing **BeltSense APEX**. Every perception, tracking, metrology, and anomaly detection module in the codebase traces directly back to these invariants so that measurements remain physically meaningful across camera angles, lens focal lengths, belt speeds, object geometries, and conveyor mechanisms.

---

## 2. Coordinate Systems & Projection Geometry

### 2.1 Reference Frames
1. **Image / Pixel Frame ($\mathcal{F}_I$)**: 2D coordinates $\mathbf{u} = [u, v]^\top \in \mathbb{R}^2$ in pixels, origin at top-left, $+u$ right, $+v$ down.
2. **Camera 3D Frame ($\mathcal{F}_{\text{cam}}$)**: 3D metric coordinates $\mathbf{X}_{\text{cam}} = [X_c, Y_c, Z_c]^\top$ in meters, origin at camera optical center, $+Z_c$ along optical axis, $+X_c$ right, $+Y_c$ down.
3. **Conveyor Reference Frame ($\mathcal{F}_C$)**:
   - **Planar Segment**: Metric coordinates $\mathbf{X}_C = [X_C, Y_C, Z_C]^\top$ (meters).
     - $+X_C$: Nominal downstream travel direction along belt centerline.
     - $+Y_C$: Cross-belt lateral axis (forming right-handed frame).
     - $+Z_C$: Upward surface normal to the transport plane ($Z_C = 0$ defines the nominal support surface).
   - **Curved / Multi-Section Generalization ($\mathcal{F}_{C,\text{path}}$)**: Parameterized by arc-length $s$ along a polyline/spline centerline $\mathbf{c}(s)$ on the transport surface, signed lateral offset $d$ normal to $\mathbf{c}'(s)$ in the surface plane, and elevation $n$ above the support surface.
4. **World Reference Frame ($\mathcal{F}_W$)**: Facility/floor coordinate frame linked to $\mathcal{F}_C$ via rigid $SE(3)$ transform $T_{WC}$ (captures conveyor incline/decline angle $\alpha$ and installation pose).
5. **Object-Local Frame ($\mathcal{F}_O$)**: Centered at tracked object's estimated base-plane centroid $\mathbf{p}_C(t) = [X_C, Y_C, 0]^\top$ with $+X_O$ aligned to object principal orientation $\theta(t)$ in the transport plane.

### 2.2 Forward Camera Model
A physical point $\mathbf{X}_C$ maps into the camera frame via rigid extrinsics $(R_{CW}, \mathbf{t}_{CW})$ (or $T_{\text{cam}, C} \in SE(3)$):
$$\mathbf{X}_{\text{cam}} = R \mathbf{X}_C + \mathbf{t} = [X_c, Y_c, Z_c]^\top, \quad Z_c > 0$$

Normalized image coordinates $(x', y') = (X_c / Z_c, Y_c / Z_c)$ undergo Brown–Conrady radial $(k_1, k_2, k_3)$ and tangential $(p_1, p_2)$ distortion:
$$r^2 = x'^2 + y'^2$$
$$x'' = x'(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + 2 p_1 x' y' + p_2(r^2 + 2x'^2)$$
$$y'' = y'(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + p_1(r^2 + 2y'^2) + 2 p_2 x' y'$$

Pixel coordinates are obtained via camera intrinsics $K$:
$$\begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \begin{bmatrix} f_x & s & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} x'' \\ y'' \\ 1 \end{bmatrix}$$

### 2.3 Inverse Mapping (Pixel Ray to Transport Plane)
Given an observed pixel $\mathbf{u}$, we first undistort to normalized ray coordinates $\tilde{\mathbf{x}}' = [x', y', 1]^\top = \text{undistort}(\mathbf{u}, K, \mathbf{d})$.
In $\mathcal{F}_C$:
- Camera optical center: $\mathbf{C}_C = -R^\top \mathbf{t}$
- Unit ray direction: $\mathbf{d}_C = \frac{R^\top \tilde{\mathbf{x}}'}{\|R^\top \tilde{\mathbf{x}}'\|_2}$

Intersecting the ray with a plane parallel to the conveyor surface at elevation $Z_C = h$ (default $h = 0$):
$$\lambda(h) = \frac{h - C_{C,z}}{d_{C,z}}, \quad \mathbf{X}_C(\mathbf{u}, h) = \mathbf{C}_C + \lambda(h)\,\mathbf{d}_C$$
Valid forward intersection requires $\lambda(h) > 0$ and $|d_{C,z}| > \epsilon$ (non-grazing view).

### 2.4 Why Pixel Displacement $\neq$ Physical Displacement
1. **Perspective Foreshortening**: Local Ground Sample Distance ($\text{GSD}$, meters/pixel) varies across the image as $\text{GSD}(\mathbf{u}) \approx \|\mathbf{X}_C(\mathbf{u} + \mathbf{e}_u, 0) - \mathbf{X}_C(\mathbf{u}, 0)\|$. An object moving at constant $v_b = 0.5\text{ m/s}$ traverses fewer pixels/sec near the far edge of an oblique view than near the close edge.
2. **Height Parallax Error**: For an object feature at height $h > 0$ above the belt, projecting its pixel onto $Z_C = 0$ produces radial outward displacement from the camera nadir point $\mathbf{C}_{C,XY}$:
   $$\Delta \mathbf{r}_{XY} = \frac{h}{C_{C,z} - h} (\mathbf{X}_{\text{obj},XY} - \mathbf{C}_{C,XY})$$
   Consequently, BeltSense APEX prefers **belt-contact base contours** (lowest image-projected footprint boundary toward camera view rays) or calibrated object-height priors when depth sensing is unavailable.

---

## 3. Kinematics & Time Synchronization

All derivatives use **monotonic elapsed time** $\Delta t_k = t_k - t_{k-1}$ captured at frame acquisition (never nominal frame rate $1/\text{FPS}$):
- **Object velocity** in $\mathcal{F}_C$: $\mathbf{v}_{\text{obj}}(t) = \frac{d\mathbf{p}_C}{dt} = [v_{x}, v_{y}]^\top$ ($\text{m/s}$)
- **Conveyor velocity** in $\mathcal{F}_C$: $\mathbf{v}_{\text{belt}}(t) = \frac{d\mathbf{b}_C}{dt} = [v_{b,x}, v_{b,y}]^\top$ ($\text{m/s}$)
- **Relative velocity**: $\mathbf{v}_{\text{rel}}(t) = \mathbf{v}_{\text{obj}}(t) - \mathbf{v}_{\text{belt}}(t)$
  - Longitudinal slip component: $v_{\text{rel},\parallel} = \mathbf{v}_{\text{rel}} \cdot \hat{\mathbf{u}}_{\text{belt}}$
  - Lateral drift component: $v_{\text{rel},\perp} = \mathbf{v}_{\text{rel}} \cdot \hat{\mathbf{n}}_{\text{belt}}$

### Interpretation Guardrails
A nonzero $\mathbf{v}_{\text{rel}}$ is **not** automatically classified as a fault:
- Objects entering a faster/slower section accelerate over settling time $\tau_{\text{settle}}$.
- Powered rollers or diverter lanes can impart intentional lateral/longitudinal velocity differences.
- Measurement noise scales with $\sigma_p / \Delta t$; therefore, behavioral anomalies require **Mahalanobis significance** ($\|\mathbf{v}_{\text{rel}}\| > k \cdot \sigma_{v,\text{rel}}$) combined with **temporal persistence** ($N_{\text{min}}$ consecutive observations or duration $T_{\text{min}}$).

---

## 4. Physical Transport Mechanisms

BeltSense APEX models transport mechanisms through an abstract `ConveyorKinematicsModel` interface rather than assuming one flat belt:

| Transport Mechanism | Primary Observable Motion Cues | Motion Constraints & Failure Modes |
| :--- | :--- | :--- |
| **Flat Belt (Rubber / PVC / Fabric)** | Surface micro-texture, seams, splices, wear marks translating rigidly at $\mathbf{v}_b$ | Glossy/featureless black or white belts exhibit low texture SNR; specular reflections remain stationary relative to lights, not belt. |
| **Inclined / Declined Belt** | Same planar surface texture in tilted $\mathcal{F}_C$ ($T_{WC}$ captures incline $\alpha$) | Gravity component $g \sin\alpha$ increases risk of downward sliding/rolling relative to upward belt motion. |
| **Modular Plastic / Slat / Chain** | Periodic repeating geometry (hinges, slats, chain links) | **Temporal aliasing (wagon-wheel effect)**: if belt moves integer multiples of spatial pitch $P$ per frame ($v_b \Delta t \approx m P$), phase correlation/block matching aliases! Tracked features + multi-scale flow + pitch guard mitigate aliasing. |
| **Gravity / Powered Roller Conveyor** | Rollers rotate in place ($\mathbf{v}_{\text{roller,linear}} = 0$ for shaft axis; circumferential surface patches move at $\omega r$); gaps show stationary under-frame | Traditional planar optical flow across whole ROI mixes stationary frame, rotating cylindrical surfaces, and background. Must mask to **roller surface sub-ROIs** or rely on object motion + roller rotation estimators. |
| **Curved / Multi-Section Transfer** | Piecewise planar/arc-length path $\mathbf{c}(s)$; velocity direction $\hat{\mathbf{t}}(s)$ rotates with $s$ | Global single-vector consensus fails across curved arcs or two independent belts at different speeds. Requires **section/lane-partitioned estimation** in $\mathcal{F}_{C,\text{path}}$. |

---

## 5. Object Motion Physics & Monocular Observability Limits

### 5.1 Rigid Translation vs. Rotation vs. Rolling
- **Pure translation**: Surface flow on object top equals centroid velocity $\mathbf{v}_{\text{cm}}$.
- **In-plane yaw rotation ($\dot{\theta}$)**: Object points exhibit $\mathbf{v}(\mathbf{r}) = \mathbf{v}_{\text{cm}} + \dot{\theta}\,\hat{\mathbf{k}} \times \mathbf{r}$; tracking the geometric centroid decouples $\mathbf{v}_{\text{cm}}$ from $\dot{\theta}$.
- **Rolling objects (cylinders, drums, bottles lying sideways)**: For a cylinder of radius $R$ rolling with angular speed $\omega$ on a belt moving at $v_b$, its center translates at $v_{\text{cm}} = v_b - \omega R$ (if rolling backward), while its visible top surface moves at $v_{\text{top}} = v_{\text{cm}} - \omega R$ (or $+ \omega R$ depending on spin sign). Thus, **visible top-surface optical flow on a rolling object does NOT equal object translational velocity**. Centroid/contour tracking estimates $v_{\text{cm}}$; discrepancy between interior surface flow and centroid motion serves as a roll/spin indicator rather than corrupting centroid speed.

### 5.2 Exposure Blur & Rolling Shutter
- Motion blur: $B_{\text{px}} = \frac{\|\mathbf{v}_{\text{obj}}\| \cdot t_{\text{exp}}}{\text{GSD}}$. Above $B_{\text{px}} \approx 2\text{–}4\text{ px}$, edge localization degrades and texture features drop out, directly lowering the diagnostics quality score.
- Rolling shutter skew shifts horizontal coordinates across image rows; global-shutter cameras are recommended for industrial speeds $> 0.5\text{ m/s}$.

### 5.3 What Can and Cannot Be Inferred from a Monocular Camera
**Observable (with calibrated camera & valid texture):**
- 2D metric position $(X_C, Y_C)$ on the calibrated support plane (bounded by height-parallax uncertainty).
- Translational velocity $\mathbf{v}_{\text{obj}}$, direction, and planar acceleration.
- Independent conveyor surface velocity $\mathbf{v}_{\text{belt}}$ (when observable texture/features exist).
- Relative slip/stall/accumulation kinematics and virtual boundary crossing timestamps.
- In-plane projected footprint $(L, W, \theta)$ (exact for flat objects; parallax-biased for tall objects).

**NOT Observable from an unaugmented single monocular RGB camera:**
- Exact object mass, inertia, contact normal force, or static/kinetic friction coefficient $\mu$.
- True unconstrained 3D height $h$ or volume of arbitrary unknown objects from a single frame.
- Internal structural defects, sealed box contents, or mechanical motor torque/bearing failure (only kinematic symptoms such as belt judder/stoppage are observable).
- Conveyor speed on a completely featureless mirror-smooth belt with zero surface variation or when 100% occluded by objects. (In this case, BeltSense APEX explicitly reports `UNKNOWN` rather than fabricating a belt speed.)

---

# BeltSense APEX — Engineering Research & Algorithm Decisions

## 1. Philosophy
Every algorithm in BeltSense APEX is chosen for **physical validity, failure transparency, determinism, and real-time performance on modest edge hardware** (tested here on 12-core CPU + 4 GB RTX 3050 GPU), rather than benchmark-chasing complexity. Where a method fails physically (e.g., featureless belts or touching objects), the pipeline exposes uncertainty rather than fabricating certainty.

---

## 2. Markerless Conveyor Motion Estimation

### 2.1 Methods Evaluated
| Method | Principle | Assumptions | Failure Modes | Compute Cost | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Sparse Lucas–Kanade (LK) + FB Check + RANSAC** | Track Shi-Tomasi / FAST corners across frames; verify forward-backward error $< 1.0\text{ px}$; fit dominant planar translation in $\mathcal{F}_C$ via RANSAC. | Local brightness constancy; trackable micro-texture on belt. | Fails on mirror-smooth textureless PVC; drifts if object masks leak. | **Very Low** (~1–3 ms CPU) | **Primary Estimator (with multi-region grid)** |
| **2. Multi-Region Consensus Grid** | Divide belt ROI (minus object masks) into $R \times C$ spatial cells; compute independent per-cell flow & median/MAD consensus. | Belt undergoes coherent motion across visible cells. | Fails only if nearly all cells are occluded by objects or shadows. | **Low** (wraps #1/#6) | **Selected Consensus Layer** |
| **3. Phase Correlation (FFT)** | Cross-power spectrum peak yields global sub-pixel shift $(\Delta x, \Delta y)$ between consecutive masked belt patches. | Pure image-plane translation (or rectified $\mathcal{F}_C$ bird's-eye patch!). | **Perspective distortion** breaks raw image-space FFT; **periodic slats** cause integer-pitch aliasing. | **Low** (~1–2 ms CPU per patch) | **Selected Secondary Validator (on rectified $\mathcal{F}_C$ patches)** |
| **4. Dense Optical Flow (Farneback / DIS)** | Per-pixel displacement field across belt ROI. | Smooth spatial gradients, brightness constancy. | High CPU cost at HD; smears across sharp shadow boundaries; noisy on low-texture regions. | **Medium–High** (10–30 ms CPU) | **Optional Diagnostic / Ablation Mode (DIS-Fast)** |
| **5. Descriptor Feature Matching (ORB/AKAZE)** | Match discrete keypoints across frames without small-motion prior. | Distinct persistent corners. | Sparser than LK on subtle rubber grain; higher descriptor compute; susceptible to repeating slat mismatches. | **Medium** (5–10 ms) | **Selected for Camera Static-BG Anchor Tracking** |

### 2.2 Selected Architecture: Rectified Multi-Region Hybrid Consensus
1. **Perspective Rectification First**: Warp or project tracked belt pixels into $\mathcal{F}_C$ before velocity aggregation so perspective foreshortening never biases distant vs. near belt patches.
2. **Strict Masking**: Exclude (a) inflated foreground/object masks, (b) specular highlight saturated pixels, and (c) active shadow edges from belt feature sampling.
3. **Camera Motion Subtraction**: Subtract camera displacement estimated from static exterior anchors before evaluating belt speed.
4. **Dual-Estimator Cross-Check**: Primary **Multi-Region Forward-Backward LK** in metric coordinates + Secondary **Rectified-Patch Phase Correlation** (or multi-region consensus). Agreement between estimators feeds directly into the **Observability & Confidence Model**.
5. **Honest `UNKNOWN` Gate**: If valid belt feature count $< N_{\min}$, spatial spread coverage $< C_{\min}$, or RANSAC inlier ratio $< \tau_{\text{inlier}}$, output `UNKNOWN` instead of extrapolating stale speed.

---

## 3. Camera Motion & Environment Compensation

### 3.1 Methods Evaluated
- **Background Anchor Feature Tracking (ORB + LK + RANSAC Affine/Homography)**: Tracks keypoints strictly outside the dilated conveyor ROI (tabletop edges, support struts, floor tiles, wall markers). Fits a 4-DOF similarity (`dx, dy, dtheta, scale`) or homography via RANSAC.
- **Full-Frame Dominant Motion**: *Rejected*—when large objects or wide belts dominate the image, full-frame RANSAC confuses conveyor motion with camera motion.

### 3.2 Motion Decomposition
For any static point $\mathbf{u}$ on the conveyor surface:
$$\Delta \mathbf{u}_{\text{observed}} = \Delta \mathbf{u}_{\text{camera}}(\mathbf{u}) + \Delta \mathbf{u}_{\text{belt}}(\mathbf{u})$$
Subtracting $\Delta \mathbf{u}_{\text{camera}}(\mathbf{u})$ estimated from static exterior anchors isolates true belt motion and stabilizes object trajectories under camera vibration.
- **High-frequency vibration** ($\|\Delta \mathbf{u}_{\text{cam}}\| < \tau_{\text{recalib}}$ returning around baseline): compensated frame-to-frame; flags vibration warning if RMS exceeds threshold.
- **Persistent shift / bump** (cumulative drift $> \tau_{\text{recalib}}$ or homography residual persists across $K$ frames): sets `CAMERA_MOVED` / `CALIBRATION_INVALID` and pauses trusted metric reporting until recalibrated.

---

## 4. Object-Agnostic Perception

### 4.1 Methods Evaluated
| Approach | Generalisation to Unseen Objects | Touching Object Separation | Lighting/Shadow Sensitivity | Compute (CPU / 4GB GPU) | Role in BeltSense APEX |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A. Classical Adaptive BG (MOG2/Running-Median) + Lab Chroma/Edge + Watershed** | **High** (anything visually distinct from empty belt works, no class list!) | Moderate (distance-transform watershed; risk of over/under-splitting) | Medium (mitigated via Lab $a^*b^*$ + illumination normalization + shadow ratio test) | **~3–6 ms CPU** | **Core Baseline & Universal Fallback** |
| **B. Lightweight Generic Detector / Segmenter (ONNX YOLOv8n-seg / YOLO11n)** | Medium–High when collapsed to class-agnostic `"object"`, misses very unusual industrial parts unless fine-tuned | **High** (learned instance boundaries) | **Low** | **~6–12 ms GPU (ONNX CUDA)** | **Optional Learned Proposal Backend** |
| **C. Zero-Shot Foundation Models (SAM / GroundingDINO)** | Very High | High | Low | **150–800 ms**; heavy VRAM | **Rejected for real-time edge loop** (offline benchmark reference only) |

### 4.2 Selected Hybrid Perception Strategy
1. **Default Always-Available Class-Agnostic Pipeline (`hybrid_classical`)**:
   - Adaptive per-pixel belt appearance model (`MOG2` or `RunningMedian` updated *only* outside confirmed object tracks, preventing stationary stalled objects from melting into the background!).
   - **Shadow & Reflection Suppression**: Compare luminance ratio ($L / L_{\text{bg}}$) vs chrominance shift ($\Delta a^*, \Delta b^*$ in CIE Lab) + gradient energy; cast shadows darken $L$ without adding internal texture edges or chroma shift.
   - **Multi-Cue Foreground Fusion**: Combines background residual + Canny/Sobel structural edges + local motion discrepancy (objects moving differently from belt).
   - **Pluggable Learned Backend (`onnx_detector`)**: Clean adapter supporting any ONNX class-agnostic detector/segmenter (e.g., YOLOv8n-seg / custom ONNX), fused with classical foreground so unknown non-COCO objects are **never dropped** even if the neural detector misses them.
2. **No Blind Splitting Rule**: Watershed or peak splitting is applied *only* when supported by multi-cue evidence (clear neck/concavity + high-gradient internal boundary or prior separate track predictions), and otherwise marks `is_merged_ambiguous = True`.

---

## 5. Multi-Object Tracking & Touching-Object Ambiguity

### 5.1 Methods Evaluated
- **Pixel-Space SORT**: Fails under oblique camera perspective (non-linear pixel acceleration) and fails when belt stops/reverses.
- **World-Frame $\mathcal{F}_C$ Kalman Filter + Two-Stage Association (Selected)**:
  - State vector per track: $\mathbf{x} = [X_C, Y_C, v_x, v_y, a_x, a_y]^\top$ plus smoothed physical dimensions $(L, W, \theta)$ and HSV/Lab appearance histogram.
  - **Prediction**: Uses actual $\Delta t$; optionally blends conveyor velocity prior $\mathbf{v}_{\text{belt}}$ when valid (helping objects survive brief occlusion without drifting across lanes).
  - **Association**: ByteTrack-inspired two-stage Hungarian assignment:
    - Stage 1: High-confidence detections matched using combined cost = Mahalanobis distance in $\mathcal{F}_C$ + $(1 - \text{Metric IoU})$ + appearance cosine distance.
    - Stage 2: Low-confidence / fragmented detections matched to remaining active/occluded tracks.
  - **Explicit Ambiguity Management**: When $K \ge 2$ predicted tracks project into a single merged detection footprint without a clean split, tracks transition to `TRACK_AMBIGUOUS`, freeze individual speed confidence, and preserve identity continuity hypotheses until separation re-establishes evidence.

---

## 6. Physics Behaviour Analytics & Counting
- **Counting**: Deterministic signed-distance crossing FSM in $\mathcal{F}_C$ per configured line/lane/direction. A track must be `CONFIRMED`, have valid trajectory history across both sides of the boundary, and not already be in `counted_ids[line_id]`.
- **Behaviour Rules**: Every rule requires (a) valid belt speed (for relative checks), (b) noise-normalized threshold ($\sigma_v$-aware), and (c) temporal persistence ($M$ of $N$ frames / duration $\ge T_{\min}$), distinguishing **MEASURED** anomalies (high-confidence kinematics) from **SUSPECTED** anomalies (low-confidence or ambiguous tracking).
