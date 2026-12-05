# Dataset location

Keep the Roboflow SmallTrash-Net export outside this repository. The analysis
pipeline is read-only and does not copy, rename, delete, or edit dataset files.
The downloaded dataset is not tracked by Git.

The default dataset location is configured once in
`scripts/analysis_utils.py`. For a different location, set
`SMALLTRASH_DATASET` or pass `--dataset` to an analysis script. The dataset
directory must contain `data.yaml`; split names and class names are read from
that file, and absent optional splits are skipped.

Analysis reports and generated visual samples belong in
`reports/dataset_analysis/`, not in this directory.
