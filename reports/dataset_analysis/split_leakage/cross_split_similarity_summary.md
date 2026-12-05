# Cross-split similarity review

## Scope and outputs

The review processed all **10,417** cross-split perceptual-hash candidate pairs
from `reports/dataset_analysis/duplicate_report.json`. It computed grayscale
pixel differences and correlation for every candidate, assigned connected
component IDs, and generated 261 pair contact sheets covering every candidate
plus four smaller sheets covering representatives of all 125 components.

- `cross_split_similarity.csv`: pair paths/splits, pHash distance, pixel
  metrics, screening category, cluster ID, contact sheet, and manual-review
  status.
- `similarity_clusters.csv`: component sizes, split membership, and
  representative-pair ID.
- `cluster_representatives.csv`: one strongest scored edge for each component.
- `manual_review_decisions.csv`: explicitly recorded decisions for five
  representative clusters. Other representatives and pair edges are not
  represented as manually cleared.

## Findings

- **0** SHA-256 exact duplicate groups were reported.
- pHash distances: 572 at distance 0, 1,960 at 2, 3,084 at 4, and 4,801 at 6.
- Heuristic pixel comparison categorized 3,080 pairs as likely near-identical
  frames, 6,043 as likely same-scene/adjacent-frame candidates, and 1,294 as
  visually similar candidates requiring review.
- Candidate split combinations: train/validation 6,199; train/test 3,290;
  validation/test 928.
- At the maximum candidate distance of 6, the cross-split graph has 125
  connected components. Its largest component contains 768 images and 4,984
  candidate edges. Because components are transitive, this large component
  does **not** mean every pair among its 768 members is a duplicate.

The gray metrics are computed after resizing each source image to 256x144.
“Near-identical” uses pHash distance <=6, mean absolute gray difference <=3,
and correlation >=0.97. “Same-scene/adjacent” uses the remaining candidates
with mean absolute difference <=7 and correlation >=0.90. These deliberately
serve as triage heuristics, not ground-truth labels; underwater sand, haze, and
low contrast can make unrelated frames hash similarly.

## Manually inspected examples

Five cluster representatives were compared at full resolution and recorded in
`manual_review_decisions.csv`:

- **C0002 / P00001 (train-test, pHash 0):** nearly identical seafloor
  composition; likely repeated-frame leakage, despite no byte-identical SHA.
- **C0007 / P00573 (validation-test, pHash 2):** near-identical camera view
  with adjacent embedded timestamps; likely adjacent-frame leakage.
- **C0024 / P00231 (train-test, pHash 0):** near-identical frames from a
  video-like filename sequence; the largest candidate component, making it a
  strong test-contamination concern.
- **C0069 / P01357 (train-validation, pHash 2):** nearly identical content
  and matching embedded camera timestamp; likely train/validation leakage.
- **C0001 / P05617 (validation-test, pHash 6):** broadly similar seafloor
  scenes, but visible composition differs; not classified as a duplicate.

These are reviewed examples, not exhaustive manual verification. The four
cluster-representative sheets provide a human-review queue for all 125
components; the 261 pair sheets provide the complete candidate evidence.
Candidate edges outside the five recorded representatives remain pending or
are explicitly marked as not individually reviewed.

## Interpretation

Near-identical cross-split frames and common video-like source naming support
a material leakage risk, especially for validation and test. Similar
underwater backgrounds alone are insufficient evidence to merge unrelated
images. Confirm source-video/group provenance and review all high-risk clusters
before constructing a grouped evaluation split. No source image was removed or
moved during this analysis.
