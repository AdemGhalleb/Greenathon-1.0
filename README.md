# SmallTrash-Net

SmallTrash-Net is an underwater waste object-detection challenge project. This
repository includes a read-only dataset audit and exploratory analysis pipeline;
it does not train a model or modify the source dataset.

## Dataset analysis

The downloaded Roboflow export should remain outside this repository. By
default, analysis tools use the dataset path configured in
[`scripts/analysis_utils.py`](scripts/analysis_utils.py). Override it for
another checkout with the `SMALLTRASH_DATASET` environment variable or the
`--dataset` command-line option.

Install the analysis dependencies:

```powershell
python -m pip install -r requirements-analysis.txt
```

Set the dataset location and run an individual report:

```powershell
$env:SMALLTRASH_DATASET = 'C:\Users\adgha\Downloads\detect underwater.v1i.yolov11'
python scripts\audit_dataset.py
python scripts\analyze_distribution.py
python scripts\analyze_bboxes.py
python scripts\analyze_image_quality.py
python scripts\check_duplicates.py --perceptual
python scripts\visualize_annotations.py --seed 42
```

Equivalent direct path configuration is available on every command:

```powershell
python scripts\audit_dataset.py --dataset 'D:\datasets\smalltrash-export'
```

Launch the full notebook workflow with:

```powershell
jupyter lab notebooks\01_dataset_analysis.ipynb
```

Outputs are written to `reports/dataset_analysis/` by default; set
`--output-dir` to change this. The pipeline detects split directories from
`data.yaml`, supports optional splits, and accepts YOLO detection boxes and
YOLO segmentation polygons. For polygon labels, box statistics use the
axis-aligned enclosing box; visualization draws both the polygon and that box.
Object-size cutoffs and image-quality flags are exploratory heuristics, not
official standards or definitive labels. Perceptual duplicate matches are
candidates for manual review.

The complete experimental workflow, dynamically generated summaries, plots,
tables, and annotated examples are in
[`notebooks/01_dataset_analysis.ipynb`](notebooks/01_dataset_analysis.ipynb).
Open it from this repository and run all cells. Set `SMALLTRASH_DATASET` in the
Jupyter kernel environment if using a dataset path other than the configured
default.

Dataset handling notes are in [`data/README.md`](data/README.md).
