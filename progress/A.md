## 2026-12-05 21:07 A/codex — A-00
Done: Added Member A dependency declarations and C1/C2 contract test stubs. Existing source conversion and official splits were inspected; the downloaded source data was not modified.
Evidence: `git status --short --branch` → clean `main`; `nvidia-smi` → NVIDIA GeForce RTX 2050 4 GB detected; C1/C2 smoke command currently cannot run because `pytest` is not installed. Training smoke is not yet available because `ai/training/train.py` is absent.
Next: Finish A-00 smoke validation when pytest is available, then run A-02 at the specified image sizes.
Gotchas: `git pull --rebase` failed because access to `.git/FETCH_HEAD` is denied. The explicit allowed-file list does not include `TEAM_TASKS.md`, so the task line was not changed. Python 3.14 environment has NumPy, Pillow, PyYAML, and OpenCV, but no PyTorch, Ultralytics, or pytest.

## 2026-12-05 21:10 A/codex — A-01
Done: Copied the existing Roboflow v1 export to Git-ignored `data/raw/` without editing the Downloads source; added the canonical `data/classes.yaml` mapping and documented the raw/detection distinction.
Evidence: source export → `data.yaml` reports the Roboflow project, 12 classes, and train/valid/test; the conversion report records matching class IDs and 5,323 source images; `data/classes.yaml` is committed in this task commit.
Next: Resume A-00 smoke validation when pytest is available, then run A-02 at the specified 640/160/128/96 input sizes.
Gotchas: the Roboflow `data.yaml` has `../train/images` style paths, so the original export metadata is preserved unchanged; use `data/processed/detection/data.yaml` for the validated converted dataset until a correct training copy is prepared. `TEAM_TASKS.md` remains unchanged under the explicit allowed-file list.
