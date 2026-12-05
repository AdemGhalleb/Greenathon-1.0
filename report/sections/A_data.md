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
