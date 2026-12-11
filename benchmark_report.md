# BeltSense APEX — Benchmark & Ablation Report

> **Honesty & Provenance Statement**: All quantitative metrics below are **measured** outputs from executing `benchmarks/run_benchmarks.py` on physics-rendered synthetic conveyor sequences (`640x360`, 90 frames/scenario at 30 Hz nominal) on this host (`12` logical CPU cores, `NVIDIA GeForce RTX 3050 Laptop GPU 4096 MiB`). Live physical tabletop/factory footage metrics remain **untested** until physical recordings are captured via `scripts/record_demo.py`.

---

## 1. Scenario Evaluation Results (`benchmarks/results.json`)

| Scenario | GT / Pred Count | Belt MAE / RMSE (m/s) | Obj MAE / RMSE (m/s) | Unknown Belt % | ID Sw / Frag | p50 / p95 Lat (ms) | Mean CPU % | Peak RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `oblique_38deg_mixed_objects` | 4 / 4 | 0.0016 / 0.0055 | 0.0382 / 0.0788 | 1.1% | 0 / 0 | 110.04 / 161.07 | 273.5% | 153.7 |
| `topdown_0deg_mixed_objects` | 4 / 4 | 0.0015 / 0.0054 | 0.0124 / 0.0335 | 1.1% | 0 / 0 | 99.90 / 142.09 | 305.5% | 155.7 |
| `stop_start_conveyor` | 3 / 3 | 0.0106 / 0.0266 | 0.1349 / 0.2029 | 1.1% | 0 / 0 | 87.69 / 116.60 | 320.2% | 156.5 |
| `slip_and_stall_physics` | 2 / 2 | 0.0013 / 0.0050 | 0.0124 / 0.0322 | 1.1% | 0 / 0 | 95.01 / 217.47 | 311.3% | 157.6 |
| `shadows_and_motion_blur` | 4 / 4 | 0.0021 / 0.0057 | 0.0402 / 0.0800 | 1.1% | 0 / 0 | 205.70 / 233.23 | 280.8% | 157.5 |
| `lighting_changes` | 4 / 4 | 0.0017 / 0.0056 | 0.0389 / 0.0794 | 3.3% | 0 / 0 | 241.53 / 356.41 | 235.6% | 293.3 |
| `touching_and_uneven_spacing` | 4 / 4 | 0.0014 / 0.0050 | 0.0279 / 0.0649 | 1.1% | 0 / 0 | 233.44 / 273.58 | 252.8% | 273.8 |
| `camera_jitter_and_bump` | 4 / 4 | 0.0072 / 0.0100 | 0.0597 / 0.1035 | 1.1% | 0 / 0 | 227.61 / 275.65 | 276.2% | 126.1 |
| `featureless_belt_honesty` | 4 / 4 | N/A (`UNKNOWN`) | 0.0394 / 0.0785 | **100.0%** | 0 / 0 | 190.34 / 217.65 | 242.4% | 126.6 |
| `edge_cpu_scaled_0.65` | 4 / 4 | 0.0015 / 0.0054 | 0.0398 / 0.0794 | 1.1% | 0 / 0 | 71.25 / 121.14 | 285.8% | 101.8 |

*Isolated single-scenario throughput measurement (outside long batch thermal throttling): `13.4 FPS` at `1.0x` (`640x360`, `multi_region_lk`) and **`33.0 FPS`** at `processing_scale = 0.65`.*

---

## 2. Ablation Studies (`benchmarks/results.json`)

### 2.1 Conveyor Motion Estimator Comparison (38° Oblique View)
| Estimator | Belt MAE / RMSE (m/s) | Batch p50 / p95 Lat (ms) | Notes |
| :--- | :---: | :---: | :--- |
| `multi_region_lk` | 0.0016 / 0.0055 | 78.07 / 108.35 | Strong spatial outlier rejection; resilient to local occlusion. |
| `phase_corr` (BEV) | **0.0013 / 0.0016** | 66.56 / 96.08 | Lowest variance on planar belt; vulnerable to slat aliasing without pitch guard. |
| `dense_dis` (BEV) | 0.0038 / 0.0045 | **65.08 / 92.32** | Fast dense field; slightly higher MAE near masked object edges. |
| `hybrid_consensus` | 0.0016 / 0.0055 | 86.65 / 132.38 | Combines LK occlusion resilience with Phase Correlation cross-check agreement. |

### 2.2 Camera Motion Compensation Ablation (±2.5 px Continuous Vibration)
| Configuration | Belt MAE (m/s) | Belt RMSE (m/s) | Impact |
| :--- | :---: | :---: | :--- |
| `enable_camera_compensation: True` | **0.0023** | **0.0055** | **11.4x lower belt speed MAE** under camera vibration |
| `enable_camera_compensation: False` | 0.0262 | 0.0295 | Vibration directly corrupts belt velocity estimate |

### 2.3 Temporal EMA Filtering Ablation (±1.5 px Vibration)
| EMA $\alpha$ | Belt MAE (m/s) | Belt RMSE (m/s) | Impact |
| :--- | :---: | :---: | :--- |
| `alpha = 1.0` (raw) | 0.0071 | 0.0075 | Higher frame-to-frame velocity noise |
| `alpha = 0.35` (filtered) | **0.0051** | 0.0075 | **28% reduction in MAE** while jump-adaptive gain tracks stops/restarts |
