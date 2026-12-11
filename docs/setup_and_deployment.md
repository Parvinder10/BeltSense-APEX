# Camera Setup, Calibration & Deployment


---

# Camera Setup & Calibration Guide

## 1. Physical Camera Mounting Guidelines
1. **Angle Flexibility**: BeltSense APEX does not require a strict $90^\circ$ top-down nadir mount. Oblique angles ($15^\circ\text{–}50^\circ$ off vertical) work once calibrated, though steeper angles reduce height-parallax bias on tall packages.
2. **Static Exterior Margin**: Leave at least $15\text{–}20\%$ of the image frame outside the conveyor belt showing stationary struts, floor, or tabletop fixtures so `CameraMotionCompensator` can track static anchors and separate camera shake from belt movement.
3. **Shutter & Exposure**:
   - Keep exposure blur below $1.0\text{ px}$: $t_{\text{exp}} \le \frac{\text{GSD}}{v_{\text{belt,max}}}$.
   - For belt speeds above $0.5\text{ m/s}$, prefer a global-shutter industrial camera (USB3 Vision / GigE Vision) to avoid rolling-shutter shear.
4. **Lighting**: Use diffuse overhead or side-angled illumination to minimize specular glare on plastic wrap and harsh directional shadows.

---

## 2. Step-by-Step Calibration Procedure

### Step 1: Print the ChArUco Board
```powershell
python run.py calibrate-board --out assets/charuco_board.png --squares-x 7 --squares-y 5 --square-m 0.04 --marker-m 0.028
```
Mount the printed board onto a rigid flat plate (foamboard/aluminum) and verify printed square width with a caliper.

### Step 2: Capture Intrinsic & Belt-Plane Extrinsic Images
1. Capture **10–15** images of the board tilted at varying angles and positions across the camera FOV into `assets/calib_imgs/`.
2. Place the board **flat on the stationary conveyor surface**, aligned with $+X_C$ downstream along belt travel, and save one image as `assets/belt_plane.png`.

### Step 3: Solve & Save Calibration
```powershell
python run.py calibrate --images-dir assets/calib_imgs --belt-image assets/belt_plane.png --out configs/calibration/site.yaml
```
Verify printed diagnostics:
- `intr_rmse < 0.5 px`
- `extr_rmse < 0.6 px`
- `plane_rmse < 2.0 mm`

### Step 4: Configure Conveyor ROI, Lanes & Counting Boundaries
Point `calibration.calibration_file` in your installation profile YAML (e.g. `configs/profiles/tabletop_webcam.yaml`) to `configs/calibration/site.yaml` and define `belt_roi_px`, `lanes`, and `counting_lines` in meters in $\mathcal{F}_C$.

---

# Independent Ground-Truth Measurement Procedure

To validate BeltSense APEX on a physical tabletop or industrial conveyor without circular validation:

1. **Conveyor Speed Ground Truth**:
   - **Method A (Encoder/Tachometer)**: Log rotary encoder ticks or contact laser tachometer readings synchronized to UTC/monotonic clock.
   - **Method B (Known Belt Length / Timing Gate)**: Place two high-contrast reference marks at exact distance $D_{\text{belt}}$ (e.g. $1.000\text{ m}$) along the belt edge and measure transit time $\Delta T$ with a high-frame-rate stopwatch/video frame count ($v_{\text{belt,gt}} = D_{\text{belt}} / \Delta T$).
2. **Object Speed & Relative Slip Ground Truth**:
   - Place physical distance scale markers beside the belt at $0.10\text{ m}$ intervals.
   - Record synchronized replay datasets (`python scripts/record_demo.py --out experiments/run_01`) and annotate frame indices where an object's leading edge passes $x_1$ and $x_2$ to obtain $v_{\text{obj,gt}} = (x_2 - x_1) / (t_2 - t_1)$.
3. **Count Ground Truth**:
   - Manually tally unique physical objects crossing the marked physical gate line across the full recording, recording separate counts for spaced vs. touching vs. reversed trials.
4. **Reproducible Evaluation**:
   - Run `python run.py replay --dataset experiments/run_01 --profile configs/profiles/tabletop_webcam.yaml` and compare against the ground-truth manifest.

---

# Deployment & Operations Guide

## 1. Installation
Create and activate a Python 3.11+ virtual environment and install dependencies:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Deployment Profiles (`configs/profiles/`)
| Profile | Target Hardware | Key Trade-offs |
| :--- | :--- | :--- |
| `tabletop_webcam.yaml` | Tabletop USB webcam + Laptop/Workstation | `hybrid_consensus` belt estimator, `hybrid_classical` perception, Engineer UI on port `8080`. |
| `industrial_flat_belt.yaml` | 1080p60 camera + NVIDIA GPU | `hybrid_fused` (ONNX CUDA + classical fallback), multi-lane counting, Operator UI. |
| `industrial_edge_cpu.yaml` | Fanless CPU IPC / Edge node | `processing_scale: 0.75`, `multi_region_lk`, low-RAM classical perception. |
| `roller_conveyor.yaml` | Gravity or powered roller line | Roller-safe kinematics context (`UNKNOWN` passive belt fallback, no false slip alerts). |

## 3. Running BeltSense APEX
- **Live Camera + Web Dashboard (`http://127.0.0.1:8080`)**:
  ```powershell
  python run.py run --profile configs/profiles/tabletop_webcam.yaml --source 0
  ```
- **Video File Headless**:
  ```powershell
  python run.py run --profile configs/profiles/tabletop_webcam.yaml --source path/to/conveyor.mp4 --no-ui
  ```
- **Deterministic Replay**:
  ```powershell
  python run.py replay --dataset experiments/demo_capture --profile configs/profiles/tabletop_webcam.yaml
  ```
- **Record Dataset for Ground-Truth Audit**:
  ```powershell
  python scripts/record_demo.py --source 0 --out experiments/demo_capture --seconds 20
  ```

## 4. Verification Commands
- Unit & integration tests: `pytest`
- Full benchmark & ablation suite: `python benchmarks/run_benchmarks.py`
