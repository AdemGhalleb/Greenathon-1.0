---
name: coco-submission
description: Produce, validate and fuse the P4 test-set predictions in COCO JSON (<Team>_predictions.json), compute local mAP50-95/recall, and fuse seeds with WBF. Use for P4 submissions #1–#5, for checking a predictions file before upload, or for evaluating any model on the locked test split.
---

# P4 submission (member A)

**Limit: 5 submissions in total, and only the last one counts.** Every upload needs the human's OK. Keep the counter on the A-09 / A-14 / A-21 lines of `TEAM_TASKS.md`.

## Produce predictions
1. Load `data/balanced/test_coco.json`. Its `images[].id` and `file_name` **must** be reused exactly; the jury matches on them.
2. Run the model on every test image at **640×640**. Use a low confidence threshold (`conf=0.001`, as COCO eval expects) and keep up to 100–300 detections per image.
3. Convert each box to COCO format `[x, y, width, height]` in **original image pixels**, not normalized, not xyxy.
4. `category_id` must follow the dataset's COCO categories. Map YOLO class index → COCO `category_id` through `test_coco.json["categories"]`. **Never assume they're equal**; Roboflow COCO exports often start at 1 or include a superclass with id 0.
5. Write a flat list `[{"image_id", "category_id", "bbox", "score"}, ...]` to `submissions/<Team>_predictions.json`.

## Validate before uploading
```python
from pycocotools.coco import COCO; from pycocotools.cocoeval import COCOeval
gt = COCO("data/balanced/test_coco.json"); dt = gt.loadRes("submissions/<Team>_predictions.json")
E = COCOeval(gt, dt, "bbox"); E.evaluate(); E.accumulate(); E.summarize()   # stats[0]=mAP50-95, stats[8]=AR@100
```
- `loadRes` must not raise. Every `image_id` must exist in the ground truth. Scores must be in [0, 1].
- Sanity check: local mAP50-95 must be close to the Ultralytics val number of the same model. A big gap almost always means a bbox format or category-mapping bug.
- Log the local test mAP50-95 and recall via C4 (`mAP50_95` on the test split, labeled `split:"test"` in the note).

## Fusing seeds (final submission)
- Use Weighted Boxes Fusion (`pip install ensemble-boxes`). Boxes must be normalized to [0, 1] per image, fused per image with `weights=[1]*n_seeds`, `iou_thr≈0.55`, `skip_box_thr≈0.001`, then de-normalized back to COCO pixels.
- Keep the WBF file only if its local mAP50-95 ≥ the best single seed. Otherwise submit the best single seed.

## File name and delivery
`<Team>_predictions.json`: confirm the official team name with the human. Upload to the team Drive folder given by the organizers, then record ` — ✅ submission #N uploaded <HH:MM>, local mAP50-95=...` on the task line.
