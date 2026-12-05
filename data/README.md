# Dataset location

`raw/` contains a local, Git-ignored copy of the Roboflow SmallTrash-Net
segmentation export (workspace `adem-ghalleb`, project `detect-underwater`,
version 1, CC BY 4.0). The downloaded source remains in Downloads and was not
modified. Keep the raw polygon labels unchanged; detection models use the
separate conversion in `processed/detection/`.

`classes.yaml` is the canonical class-ID mapping. Its IDs and names match the
Roboflow `data.yaml` and the validated detection conversion report.

The analysis pipeline is read-only. Its default dataset location is configured
in `scripts/analysis_utils.py`; set `SMALLTRASH_DATASET` or pass `--dataset`
to analyze a different dataset. The dataset directory must contain
`data.yaml`; split names and class names are read from that file, and absent
optional splits are skipped.

Analysis reports and generated visual samples belong in
`reports/dataset_analysis/`.
