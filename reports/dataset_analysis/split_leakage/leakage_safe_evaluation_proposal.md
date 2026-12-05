# Leakage-safe evaluation proposal

## Current status

This is a proposal only. The original Roboflow export and the converted
`data/processed/detection/` dataset still retain the official source
train/validation/test assignment. No candidate images have been moved, removed,
or silently reassigned.

The full cross-split review identified 10,417 perceptual candidates, including
3,290 train-test, 6,199 train-validation, and 928 validation-test pairs.
SHA-256 found no byte-identical duplicate groups. Five cluster representatives
were manually inspected: four were judged likely near-identical or adjacent
frames across splits (including train-test and train-validation examples), and
one was similar-looking but not confidently the same frame. See
`manual_review_decisions.csv`; all other candidate relationships require
further review. The largest connected component is transitive and must not be
treated as one verified duplicate group.

## Proposed train/validation resolution

1. Establish source groups from video/scene provenance wherever possible.
   The export contains video-like filename sequences and embedded camera
   timestamps. Use those original IDs/timestamps, not pHash alone, as the
   grouping authority.
2. Manually resolve high-confidence near-identical/adjacent-frame candidates
   and add confirmed group membership to a versioned manifest containing
   source path, source split, group ID, evidence, and reviewer decision.
3. Create a separate, versioned development split in a new derived output
   directory. Assign each confirmed source group wholly to train **or**
   validation; never let frames from a confirmed group span both. Preserve
   class coverage as a constraint, while documenting any changes to counts
   and class frequencies.
4. Do not merge a whole connected component solely because of transitive
   pHash edges. Inspect component edges and source provenance; retain
   merely similar independent scenes as separate groups.
5. Keep the current Roboflow train/validation split available as a baseline.
   Record the exact manifest and split seed for any group-aware alternative.

## Proposed handling of possible test leakage

- Preserve the supplied test split byte-for-byte and keep its membership fixed
  for the official challenge protocol. Do not transfer test files into train
  or validation, delete them, or use their labels for model selection.
- Clearly qualify official test results with the observed cross-split
  similarity risk; do not describe them as a confirmed independent-scene
  estimate until source groups have been checked.
- If provenance confirms overlap, create a **separate supplementary**
  group-isolated evaluation manifest or test variant with a distinct name,
  documented inclusion/exclusion reasons, and no replacement of the official
  test results. Ideally, obtain a held-out source video/scene group that was
  never used in training or validation.
- Do not tune thresholds, preprocessing, or hyperparameters against either
  official test labels or a supplementary test set.

## Changes actually made in this task

1. Added an analysis script that scores every existing cross-split candidate,
   records cluster IDs and contact-sheet references, and leaves pending status
   for unreviewed pairs.
2. Generated 261 contact sheets for all 10,417 pairs and four representative
   sheets for the 125 candidate components.
3. Recorded full-resolution manual decisions for representatives C0001,
   C0002, C0007, C0024, and C0069. Only those five clusters are marked as
   manually reviewed; other candidate edges are not automatically cleared.
4. Converted segmentation annotations into a separate detection-format copy
   under `data/processed/detection/`, preserving the original split assignment
   and all empty label files. This conversion is **not** a leakage-safe
   resplit.

No source data or official split membership was modified.
