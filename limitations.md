# Known Limitations & Future Research Directions

## 1. Fundamental Physical Limitations (Monocular RGB)
1. **Height-Parallax Bias**: Without a depth sensor (RGB-D/stereo/laser), points elevated at $h > 0$ above $Z_C = 0$ shift radially outward when projected onto the belt plane. While BeltSense APEX uses base-plane contours and reports metric uncertainty, tall overhanging objects viewed at steep oblique angles exhibit residual $(X_C, Y_C)$ bias proportional to $h / C_{C,z}$.
2. **Featureless / Mirror-Smooth Belts**: If a belt surface has zero visual micro-texture (e.g., clean glossy white PVC under uniform lighting) or is 100% occluded by objects, markerless optical motion is physically unobservable. BeltSense APEX honestly reports `UNKNOWN` rather than fabricating a belt speed; a hardware encoder (`method: encoder`) is required in such installations.
3. **Unobservable Physical Quantities**: Ordinary RGB video cannot measure mass, normal force, static/kinetic friction coefficients $\mu$, internal package integrity, or motor bearing torque—only kinematic manifestations (slip, stall, judder, collision impulse).
4. **Heavy Rolling-Shutter Distortion**: Consumer webcams with long row readout times ($>15\text{ ms}$) shear fast-moving objects ($>0.8\text{ m/s}$), biasing aspect ratio and orientation. Global-shutter cameras are recommended for high-speed industrial belts.

## 2. Algorithmic & System Scope Boundaries
1. **ONNX Learned Model Weights**: `OnnxGenericPerceiver` and `HybridFusedPerceiver` provide the production ONNX Runtime CUDA/CPU execution path, while no proprietary pretrained weights are bundled in this repository; out-of-the-box runs use `HybridClassicalPerceiver` until a site ONNX model path is configured.
2. **Touching Object Separation**: Evidence-gated watershed splits touching clusters with distinct neck constrictions or gradient seams, and marks dense indistinguishable piles as `TRACK_AMBIGUOUS`. Separating tightly stacked identical boxes with zero visible edge seam requires depth discontinuity or learned instance segmentation.
3. **Passive Roller Conveyors**: On unpowered gravity rollers without visible spinning roller surface ROIs, belt velocity is reported as `UNKNOWN` and objects moving across rollers are tracked in $\mathcal{F}_C$ as `INDEPENDENT_MOTION` rather than generating spurious relative slip alarms.
4. **Tabletop Validation Scope**: Physical live webcam/tabletop factory footage from the target deployment site has not yet been captured in this workspace; current quantitative benchmarks in `benchmark_report.md` measure the full pipeline on physics-rendered synthetic sequences, leaving physical site validation as the next operational step.

## 3. Future Research Directions
- **RGB-D / Stereo Sensor Adapter**: Add `DepthFrameSource` to compute RANSAC belt-plane subtraction and true 3D $(L, W, H)$ OBBs immune to height parallax.
- **GenICam / GigE Vision & OPC-UA Industrial Adapter**: Direct hardware-triggered acquisition with PTP timestamps and PLC rejector actuation delay compensation.
- **Self-Supervised Slat/Roller Pitch Estimator**: Automatic FFT temporal anti-aliasing for periodic slat and chain conveyors.
- **Multi-Camera Curved Conveyor Stitching**: Continuous arc-length $\mathcal{F}_{C,\text{path}}$ handoff across transfer points.
