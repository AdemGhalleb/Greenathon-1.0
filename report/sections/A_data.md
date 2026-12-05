# Member A — Dataset analysis (A-02)

## Dataset composition

The Roboflow export contains 5,323 images: 3,726 train, 1,065 validation, and 532 test. The detection conversion contains 15,286 boxes; class image counts and instance counts are distinct measures. Instance imbalance is 7.20× (animal_urchin 4,049; bag_plastic 562). `animal_fish` appears in only 42 images although it has 580 instances.

| Class | Images containing class | Instances |
|---|---:|---:|
| animal_etc | 1,257 | 2,366 |
| animal_fish | 42 | 580 |
| animal_shells | 342 | 674 |
| animal_sponge | 462 | 698 |
| animal_urchin | 1,241 | 4,049 |
| bag_plastic | 544 | 562 |
| bottle_glass | 797 | 1,364 |
| bottle_plastic | 693 | 773 |
| can_metal | 500 | 703 |
| net_plastic | 580 | 617 |
| rope_fiber | 874 | 1,333 |
| tire_rubber | 1,392 | 1,567 |

## Box sizes after square letterbox resize

Dimensions are the axis-aligned polygon-extrema boxes transformed with the same isotropic scale as letterboxing. Areas are width × height in pixels. Percentiles below summarize the longest box side.

| Input | Median width × height | Median area | Longest side median (P10–P90) | Longest side <8 px | <16 px |
|---:|---:|---:|---:|---:|---:|
| 640 | 40.00 × 33.00 | 1353.33 | 45.67 (16.33–179.33) | 0.7% | 9.3% |
| 160 | 10.00 × 8.25 | 84.58 | 11.42 (4.08–44.83) | 37.1% | 59.5% |
| 128 | 8.00 × 6.60 | 54.13 | 9.13 (3.27–35.87) | 45.5% | 66.5% |
| 96 | 6.00 × 4.95 | 30.45 | 6.85 (2.45–26.90) | 54.5% | 75.9% |

At 128 px, the median box is 8.0 × 6.6 px (54.13 px² median area). Longest-side median is 9.13 px (P10 3.27, P90 35.87); 45.5% of boxes have a longest side below 8 px and 66.5% below 16 px.

### Pico implications

At 128 px, nearly half the boxes have longest side under 8 px; at 96 px this rises to 54.5%. Small objects will occupy few model-input pixels, so localization and recall are likely difficult. This is a scale-based risk indicator, not measured Pico accuracy; B should consider the sizing grid and report resolution tradeoffs.

## Figures and method

- `experiments/figures/eda_box_sizes.png` — longest-side distributions at all four inputs.
- `experiments/figures/eda_classes.png` — instance count by class.
- `experiments/figures/eda_samples.jpg` — representative train images with boxes.
- `experiments/eda_boxes.csv` and `experiments/eda_summary.json` — row-level and aggregate results.

Raw annotations are YOLO segmentation polygons, not detection boxes. The existing converter computes min/max polygon extrema and emits normalized `cx cy w h`. Analysis converts these back to normalized corners, then uses `scale=min(S/W,S/H)` for square letterboxing; padding does not change box dimensions. The source export and official split membership were preserved. Independent comparison across all annotations found 15,286/15,286 matching class IDs and boxes, zero coordinate discrepancies, and zero image SHA-256 mismatches between the source and local raw copy. Split image counts match 3,726/1,065/532.

Limitations: this is descriptive annotation geometry, not a claim of independent-scene generalization. Existing leakage review found unresolved perceptual cross-split candidates. Image-class counts mean images containing at least one instance; empty labels remain in image totals.


# A-03 — Balanced C1 dataset

## Split and balancing protocol

The derived detection dataset preserves the official Roboflow image membership: train 3,726, validation 1,065, test 532. Only training received generated samples. All original training images and labels remain present. Balancing added 894 samples, one at most per selected source image, using horizontal flip and mild brightness jitter (seed 20261205). Flip labels use cx_new=1−cx; cy, width, height and class are retained. Validation and test were not modified.

| Class | Train images before | Instances before | Train images after | Instances after |
|---|---:|---:|---:|---:|
| animal_etc | 873 | 1630 | 1103 | 2032 |
| animal_fish | 29 | 462 | 46 | 805 |
| animal_shells | 235 | 456 | 352 | 779 |
| animal_sponge | 337 | 506 | 475 | 779 |
| animal_urchin | 859 | 2899 | 1087 | 3517 |
| bag_plastic | 376 | 389 | 752 | 778 |
| bottle_glass | 552 | 937 | 705 | 1182 |
| bottle_plastic | 500 | 556 | 676 | 778 |
| can_metal | 360 | 512 | 512 | 782 |
| net_plastic | 387 | 410 | 732 | 778 |
| rope_fiber | 621 | 963 | 796 | 1312 |
| tire_rubber | 993 | 1108 | 1092 | 1208 |

Residual imbalance remains by design: fish has only 46 training images after augmentation, and several classes remain below the approximate mean instance target because each source image is augmented at most once. This avoids uncontrolled duplication. Full provenance is `experiments/train_balance_provenance.json`.

## COCO test ground truth

`data/balanced/test_coco.json` contains 532 images and 1,407 annotations with the canonical 12 categories. Independent conversion from original YOLO labels matched all 1,407 categories and boxes. Twenty-four boxes had tiny boundary overrun from decimal rounding (maximum 9.600001e-8 px); COCO corners were clipped to image bounds and dimensions recomputed. YOLO labels remain byte-identical. The earlier count of 23 was a partial diagnostic; exhaustive per-label scan identified 24, listed in `experiments/coco_clipping_diagnostics.csv`.

## Validation

Independent validation: 532 images, 1,407 annotations, unique IDs, valid categories and positive in-bounds boxes; 1,407/1,407 YOLO comparisons matched after the stated clipping; residual mismatches 0. Manifest covers 12,436 files, including COCO, with 0 missing, extra, or hash-mismatched entries; manifest excludes itself. Validation/test filenames and SHA-256 hashes match the converted source exactly. `pytest tests/contracts -k c1 -q` could not run because pytest is unavailable; independent C1 checks passed.

No model training was performed.
