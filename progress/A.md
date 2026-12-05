## 2026-12-05 21:07 A/codex — A-00
Done: Added Member A dependency declarations and C1/C2 contract test stubs. Existing source conversion and official splits were inspected; the downloaded source data was not modified.
Evidence: `git status --short --branch` → clean `main`; `nvidia-smi` → NVIDIA GeForce RTX 2050 4 GB detected; C1/C2 smoke command currently cannot run because `pytest` is not installed; setup committed as `1bef20e`. Training smoke is not yet available because `ai/training/train.py` is absent.
Next: Finish A-00 smoke validation when pytest is available, then run A-02 at the specified image sizes.
Gotchas: `git pull --rebase` failed because access to `.git/FETCH_HEAD` is denied. The explicit allowed-file list does not include `TEAM_TASKS.md`, so the task line was not changed. Python 3.14 environment has NumPy, Pillow, PyYAML, and OpenCV, but no PyTorch, Ultralytics, or pytest.

## 2026-12-05 21:10 A/codex — A-01
Done: Copied the existing Roboflow v1 export to Git-ignored `data/raw/` without editing the Downloads source; added the canonical `data/classes.yaml` mapping and documented the raw/detection distinction.
Evidence: Python/PyYAML comparison → IDs 0–11 match both raw and converted `data.yaml`; raw splits contain 3,726/1,065/532 images and labels; copied `data.yaml` is byte-identical to Downloads source; class map committed as `221be0d`.
Next: Resume A-00 smoke validation when pytest is available, then run A-02 at the specified 640/160/128/96 input sizes.
Gotchas: the Roboflow `data.yaml` has `../train/images` style paths, so the original export metadata is preserved unchanged; use `data/processed/detection/data.yaml` for the validated converted dataset until a correct training copy is prepared. `TEAM_TASKS.md` remains unchanged under the explicit allowed-file list.

## 2026-12-05 20:45 A/codex — A-02
Done: EDA, polygon comparison, report and figures.
Evidence: python ai/evaluation/eda.py → 5,323 images/15,286 boxes; independent source polygon check → 15,286 matches, zero discrepancies, zero image hash mismatches; 61,144 CSV rows. 128px median box 8.0×6.6px; 45.5% longest side <8px.
Next: A-03, preserve locked test membership.
Gotchas: pytest unavailable; validated using standalone Python/Pillow/PyYAML/NumPy comparison. Pull error: error: cannot open '.git/FETCH_HEAD': Permission denied.


## 2026-12-05 21:20 A/codex — A-03
Done: Balanced C1 tree with 894 training-only augmented samples; test COCO ground truth and manifest validated.
Evidence: independent Python audit → aug labels/provenance 894/894, val/test unchanged hashes, COCO 532/1407, box matches 1407, clips 24 (max 9.600001e-8 px), residual 0; manifest 12,436/12,436 hashes valid. pytest unavailable: No module named pytest.
Next: A-04/A-05 remain before training.
Gotchas: fish remains 46 train images after capped augmentation; report explains residual class imbalance. No test data altered.


## 2026-12-05 A/codex — A-04
Done: Audited existing train-only balancing without regenerating samples; added figure experiments/figures/a04_train_balance.png.
Evidence: standalone Python audit → 894 provenance entries/files; 0 flip geometry errors; val/test filenames and hashes 0 differences; YAML paths/classes valid. Train counts after: 8,328 class-image incidences and 14,730 instances. Residual instance deficits vs mean: fish 423, shells 449, sponge 449, bag 450, glass 46, plastic bottle 450, can 446, net 450, tire 20. Ultralytics unavailable so acceptance load/train check unverified.


## 2026-12-05 A/codex — A-05
Done: Audited and retained 60 benchmark JPEGs; no source/test files changed.
Evidence: Pillow/CSV/SHA256 check → 60 JPEGs, all decode 640x640, all source/output hashes match manifest; each maps to unique locked test filename. Python stdlib JSON audit → COCO 532 images/1,407 annotations and valid references/positive boxes. pycocotools unavailable, loader check unverified.

