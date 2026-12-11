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
