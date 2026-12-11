# CCTV-Style Demo & Physical Recording Guide — BeltSense APEX

## 1. CCTV-Style Camera & Physical Setup
1. **Elevated Oblique CCTV Mounting ($25^\circ\text{–}40^\circ$ off vertical)**:
   - Mount the camera above and slightly upstream/side-angled relative to the conveyor (mimicking an industrial overhead/gantry CCTV camera rather than flat 2D top-down).
   - Frame the belt running diagonally or horizontally across the center, leaving **15–20%** stationary background outside the belt (tabletop/frame rails/floor) so `CameraMotionCompensator` can track static anchors.
2. **Conveyor Surface & Lighting**:
   - Use a belt with natural matte micro-texture (rubber, textured PVC, cloth/tape grain). Avoid glossy mirror surfaces when running markerless estimation without an encoder.
   - Use diffuse lighting; keep exposure fast enough to prevent severe motion blur ($B_{\text{px}} \le 1\text{ px}$).
3. **Mixed Test Objects**:
   - Prepare varied unseen packages: small carton, plastic bottle/can, flexible pouch, dark/bright items, and a touching pair.

---

## 2. Calibration Procedure
1. Print the ChArUco board onto a rigid flat backing:
   ```powershell
   python run.py calibrate-board --out assets/charuco_board.png
   ```
2. Capture 10–15 tilted board views (`assets/calib_imgs/`) plus one image (`assets/belt_plane.png`) with the board flat on the stationary belt aligned with downstream travel ($+X_C$).
3. Solve & save site calibration:
   ```powershell
   python run.py calibrate --images-dir assets/calib_imgs --belt-image assets/belt_plane.png --out configs/calibration/site.yaml
   ```
4. Set `calibration.calibration_file: configs/calibration/site.yaml` in [configs/profiles/tabletop_webcam.yaml](configs/profiles/tabletop_webcam.yaml) and configure `belt_roi_px` and `counting_lines`.

---

## 3. Recording the Final CCTV-Style Demo Video
Ensure the final recorded video **visibly shows all three required outputs** on screen (`BELT: X.XXX m/s (VALID)`, `COUNT: N` at the cyan counting line, and per-object `ID:k X.XXm/s | rel X.XX` labels) plus **at least one challenging condition**:

### Recommended 45-Second Scripted Sequence
1. **0–10 s (Baseline + Mixed Packages)**: Feed 3–4 varied objects at steady belt speed; verify belt speed matches physical stopwatch/ruler ground truth and each item increments `COUNT` once on crossing.
2. **10–20 s (Challenging Condition A — Touching / Uneven Spacing)**: Feed two touching cans/cartons followed by unevenly spaced items; verify split/ambiguity handling (`TRACK_AMBIGUOUS` if unsplit) and `IRREGULAR_SPACING`.
3. **20–32 s (Challenging Condition B — Stop/Restart & Slip/Stall)**: Temporarily hold one object on the moving belt (`STALLED`/`SLIPPING` alert while `BELT` stays nonzero), then stop and restart the belt (`BELT` drops to `0.000 m/s` and recovers).
4. **32–45 s (Challenging Condition C — Lighting Shift & Camera Tap)**: Dim/brighten a desk lamp, then gently tap the camera mount (`CAMERA_MOVED` alert triggers on persistent shift).

### Recording Commands
1. **Capture raw timestamped dataset for deterministic audit**:
   ```powershell
   python scripts/record_demo.py --source 0 --out experiments/cctv_demo_01 --seconds 45 --width 1280 --height 720 --fps 30
   ```
2. **Run live Engineer Dashboard (`http://127.0.0.1:8080`) for screen recording**:
   ```powershell
   python run.py run --profile configs/profiles/tabletop_webcam.yaml --source 0 --mode engineer
   ```
3. **Export annotated CCTV HUD video directly from raw recording or live/video source**:
   ```powershell
   python run.py run --profile configs/profiles/tabletop_webcam.yaml --source experiments/cctv_demo_01 --no-ui --mode engineer --save-video experiments/cctv_demo_annotated.mp4
   ```
   *(You can also run `python run.py replay --dataset experiments/cctv_demo_01 --profile configs/profiles/tabletop_webcam.yaml` to verify deterministic counts and belt speeds.)*
