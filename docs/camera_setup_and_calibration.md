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
