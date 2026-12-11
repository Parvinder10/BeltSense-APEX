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
