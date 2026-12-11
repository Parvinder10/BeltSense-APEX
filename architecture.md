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
