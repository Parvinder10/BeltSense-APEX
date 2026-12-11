# Guardex Task 1 — Final Submission Checklist

Verify each item before manual submission (do **not** submit automatically):

- [x] **Runnable source code verified**: `pytest` (`25/25 passed in 11.75s`) and `python benchmarks/run_benchmarks.py` (`12` scenarios + `8` ablations) verified after final code edits.
- [x] **Three required outputs verified**: Unique object count, individual physical object speeds (`m/s`), and independent conveyor speed (`m/s` + `ValidityStatus`) verified via CLI, replay, and FastAPI/WebSocket API.
- [x] **Clean `requirements.txt`**: Audited and stripped unused dependencies (`scipy`, `scikit-learn`, `matplotlib`), leaving exact required packages.
- [x] **Required documentation complete & honest**:
  - [x] `README.md` (overview, architecture, installation, execution, configuration)
  - [x] `Plan_of_Action.md` (concise approach and engineering rationale)
  - [x] `Task_Explanation.md` (physics reasoning + rewritten-ready drafts for the two mandatory form answers)
  - [x] `Testing_and_Validation.md` & `Validation_Audit_Report.md` (exact measured metrics, `TESTED`/`PARTIALLY TESTED`/`NOT TESTED` tags, before/after evidence, limitations)
  - [x] `Demo_Guide.md` (CCTV-style physical setup, calibration, scripted challenging-condition recording, and `--save-video` export)
- [x] **Clean submission ZIP created**: Excludes `.venv/`, `.pytest_cache/`, `__pycache__/`, `*.pyc`, temporary files, and raw experiment media.
- [x] **Working project & timestamped backup preserved**: Original `BeltSense-APEX/` working folder intact and timestamped backup archive saved under `backups/`.
- [ ] **Candidate manual actions remaining before submitting**:
  - [ ] Capture and review physical CCTV-style tabletop demo video per `Demo_Guide.md` (optional/recommended to move Tier 2 physical validation from `NOT TESTED` to `TESTED`).
  - [ ] Rewrite the two mandatory form answer drafts from `Task_Explanation.md` in your own words.
  - [ ] Upload the clean submission ZIP and demo video manually on the Guardex portal.
