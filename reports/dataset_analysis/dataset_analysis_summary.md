# SmallTrash-Net dataset analysis summary

## Verified findings
- Dataset contains 5,323 images across 3 configured split(s); 5,323 were readable by the image audit.
- 12 configured classes and 15,286 valid-class annotation instances were counted. Annotation formats observed: ['segmentation'].
- Most common image dimensions: 1920x1080 (5,323); see the audit JSON for per-split image formats.
- Largest / smallest non-zero class ratios: 33.14 by image presence and 7.20 by object instances. Least frequent classes by instance count: bag_plastic (562), animal_fish (580), net_plastic (617); most frequent: animal_urchin (4049), animal_etc (2366), tire_rubber (1567).
- 15,286 positive-size boxes were summarized; 59.1% fall below the exploratory 1% normalized-area cutoff.
- Of 5,323 measurable images, 0.0% meet the low-illumination screening threshold and 91.6% meet the low-contrast screening threshold. Median Laplacian variance: 18.798.
- Exact duplicate groups spanning splits: 0. Perceptual cross-split candidate pairs at Hamming distance <= 6: 10417.

## Integrity checks and annotation observations
- train: 620 empty label files.
- valid: 192 empty label files.
- test: 101 empty label files.
- 913 empty annotation files were found. Empty YOLO label files can represent intentional negative images; verify the dataset's annotation policy rather than counting them as malformed by default.
- Combined annotation issue count across the checked invalid-line, invalid-class, out-of-range, and non-positive-box categories: 0 (categories can overlap for the same row).

## Strengths
- The configured dataset metadata defines 12 named classes and 3 split(s); 5,323/5,323 images were readable.
- Class presence and instance counts are reported separately for each split, and 15,286 derived/annotated boxes support scale-aware inspection.

## Weaknesses and leakage interpretation
- No missing annotation files were reported.
- 913 annotation files are empty; these may be valid negatives, but their intended meaning should be confirmed.
- Exact duplicates across splits: 0; perceptual candidates across splits: 10417. Manually inspect these groups before treating split independence as established.

## Underwater image observations (heuristic measurements)
- Mean grayscale intensity below 60 was observed in 0.0% of measurable images; grayscale standard deviation below 30 in 91.6%. These thresholds only screen for potentially dim/low-contrast images.
- Laplacian variance median was 18.798; the metric is content- and resolution-dependent and is not a definitive blur label.
- Hypothesis to test by visual review: low contrast, uneven illumination, color casts, haze, and suspended particles may affect object visibility. The scalar measurements here cannot verify color casts or local visibility on their own.

## Recommended next steps (no transformations applied)
1. Review the exported annotation examples and all audit problem lists; resolve confirmed annotation issues in a versioned copy, never in the downloaded source.
2. Inspect exact and perceptual cross-split matches. If source video/scene metadata exists, use it to assess group leakage before revising any split.
3. Preserve a baseline. If visual inspection confirms illumination or contrast problems, compare documented, train-fitted preprocessing against the unmodified baseline; do not tune using test data.
4. If class counts are materially imbalanced, evaluate training-only class-aware sampling or targeted augmentation after annotation review; keep validation/test distributions unchanged and report image counts separately from instance counts.
5. Use the per-box size and resolution distributions to choose input scaling and sampling experiments; treat the size cutoffs as exploratory and report sensitivity to alternative cutoffs.

All generated counts and measurements are in the adjacent JSON/CSV/PNG artifacts. Perceptual matches and image-quality flags require human review.
