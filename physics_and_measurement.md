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
