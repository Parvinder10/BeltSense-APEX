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
