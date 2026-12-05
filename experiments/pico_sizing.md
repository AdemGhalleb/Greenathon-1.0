# AquaLens-Pico — sizing (B-08 input)

Status: **pre-hardware, pre-data.** Everything below is measured on the PC. On-board latency will be measured
when the ESP32 arrives (B-06/B-08). Reproduce with the commands under each table.

## 1. Do the objects survive the downscale?

Source: A's per-box statistics (`reports/dataset_analysis/bbox_statistics.csv`, 15,286 boxes, all frames 1920×1080).
Metric: the box's **short side in pixels** at the network input size S. Under ~8 px, a detector at stride 8 has
almost nothing to work with.

`python ai/pico/box_size_analysis.py`

| S (px) | squash: short side median | squash: < 8 px | letterbox: short side median | letterbox: < 8 px |
|---|---|---|---|---|
| 640 | 37.0 | 1.9 % | 29.7 | 3.2 % |
| 320 | 18.5 | ~10 % | 14.8 | 19.5 % |
| 160 | 9.3 | 44.1 % | 7.4 | 53.3 % |
| 128 | 7.4 | 52.9 % | 5.9 | 61.4 % |
| 96 | 5.6 | 62.1 % | 4.4 | 69.6 % |

Per class (squash), share of boxes under 8 px:

| class | S=128 | S=160 | S=320 |
|---|---|---|---|
| net_plastic | 2 % | 1 % | 0 % |
| tire_rubber | 3 % | 2 % | 2 % |
| rope_fiber | 10 % | 6 % | 1 % |
| animal_sponge | 20 % | 14 % | 2 % |
| animal_etc | 39 % | 24 % | 1 % |
| bottle_glass | 40 % | 28 % | 9 % |
| bottle_plastic | 60 % | 52 % | 12 % |
| animal_shells | 64 % | 47 % | 5 % |
| can_metal | 71 % | 63 % | 27 % |
| bag_plastic | 78 % | 54 % | 2 % |
| animal_urchin | 95 % | 87 % | 24 % |
| animal_fish | 99 % | 98 % | 73 % |

**Findings**
1. **128 px (the plan's default) is too small**: more than half of all boxes fall under 8 px. **160 px is the minimum.**
2. **Squash beats letterbox**: the frames are 16:9, so letterboxing to a square wastes 44 % of the pixels on padding.
   → request to A (C1): build the 640×640 images by **resizing without keeping the aspect ratio** (and keep the same for
   the Pro model and the bench JPEGs, so every model sees the same images).
3. Big litter (nets, tires, ropes) is fine even at 128. Bottles, cans and bags need 160, or **2×2 tiling**
   (4 tiles of 320×320 decoded at 1/2 → 160 each ≈ an effective 320 px input, at ~4× the latency).

## 2. Model candidates (YOLO26 scaled down)

`python ai/pico/model_stats.py` — nc = 12, untrained (params/MACs don't depend on training).

| variant | width | params | MMACs @96 | MMACs @128 | MMACs @160 |
|---|---|---|---|---|---|
| pico-w0625 | 0.0625 | 60,936 | 4.7 | 8.3 | 13.0 |
| pico-w125 | 0.125 | 159,880 | 10.7 | 19.1 | 29.9 |
| pico-w0625-noattn | 0.0625 | 59,728 | 4.6 | 8.3 | 12.9 |
| pico-w125-noattn | 0.125 | 155,544 | 10.7 | 19.0 | 29.7 |

- Output at 160: `(1, 16, 525)` = 4 box values + 12 class scores for 20²+10²+5² = 525 candidates. With YOLO26's
  one-to-one head, the board only thresholds these 525 rows: no NMS.
- Dropping the C2PSA attention block saves only ~1.2 k params / 0.1 MMACs → keep it unless TFLM rejects its ops.
- AquaGain adds a few hundred params and ~0.15 MMACs at 160 (verified: it is layer 0 of variant E only).

## 3. Recommendation (to confirm on the board)

| option | effective resolution | cost | expected P5 level |
|---|---|---|---|
| **pico-w0625 @160, single pass, ReLU** (default) | 160 | ~13 MMACs | to measure; the person_detection yardstick (B-01) gives the board's MAC/s |
| pico-w125 @160 | 160 | ~30 MMACs | more accurate, ~2.3× slower |
| pico-w0625 @160, 2×2 tiles | ≈320 | ~52 MMACs | much better on bottles/cans/bags, ~4× slower |

Pick on the board: first p95 < 300 ms (latency 4/4 pts), then the best mAP.

## 4. Export to TFLite Micro (B-05 de-risking, untrained/1–3-epoch models, coco8 calibration)

`python ai/pico/export_pico.py --weights <pt|yaml> --imgsz 160 --name <name>` → `inspect_ops.py` runs automatically.
`python ai/pico/verify_export.py --weights <pt> --tflite <tflite>` → int8 .tflite + board decode vs PyTorch.
Arena = lower bound from tensor lifetimes (skip connections included); TFLM adds alignment + a few KB.

| model (nc = 12 unless noted) | stem | ops | .tflite | arena lower bound | TFLM ops |
|---|---|---|---|---|---|
| Ultralytics `export int8` (SiLU) | — | 425 | 293 KB | **375 KB** (float32 NCHW input) | ✅ but one-to-many head (NMS) |
| ours, SiLU | PAD | 403 | 166 KB | 152 KB | ✅ |
| ours, ReLU | PAD | 229 | 139 KB | 152 KB (input PAD) | ✅ |
| **ours, ReLU, pre-padded stem — w 0.0625 (default)** | none | 228 | **139 KB** | **126 KB** | ✅ |
| ours, SiLU, pre-padded stem | none | 390 | 161 KB | 150 KB (SiLU at 80×80) | ✅ |
| ours, ReLU, pre-padded — w 0.125 | none | 216 | 236 KB | 126 KB | ✅ |
| ours, ReLU, **variant E (AquaGain first)** | PAD | 227 | 208 KB (nc 80) | **225 KB ❌** | ✅ |

Accuracy of the export (`verify_export.py`, 8 images, PA ReLU checkpoint): max score error 0.0002 (< 1 int8 step),
max box error **0.50 px** on the 640 canvas → PASS. Variant E: 0.44 px → PASS.

**What changed vs the plan, and why (all measured):**
1. **Not the Ultralytics INT8 exporter.** It switches YOLO26's NMS-free one-to-one head off for INT8 (warning in
   `exporter.py`) and keeps float32 NCHW input/output (input alone = 300 KB). Ours: ONNX → onnx2tf, full integer,
   int8 NHWC input (`pixel − 128`, scale 1/255).
2. **Two raw outputs, box decode on the board.** `dist (1,4,525)` in grid cells + `scores (1,12,525)`. Keeping the
   decode in the graph gave every box ≈ 0 (pixel boxes saturated an int8 concat shared with 0..1 scores), then 67 px
   error (anchor coordinates and offsets in one int8 scale). The decode is ~2k float ops in C; its reference is
   `ai/pico/pico_decode.py`, tested against Ultralytics' decode (`tests/pico`).
3. **ReLU instead of SiLU.** TFLite fuses ReLU into the conv; SiLU becomes LOGISTIC + MUL (88 pairs) and keeps
   three 80×80×8 tensors alive at the stem. 403 → 228 ops, −27 KB flash. Should also be much faster on the board
   (to measure). SiLU stays available: `train_pico.py --act "nn.SiLU()"` (arena 150 KB = the ceiling).
   ⚠️ Is "YOLO26 with ReLU" still "YOLO26 reduced size" for the jury? → ask with B-02.
4. **Pre-padded stem: input 161×161.** The 3×3/stride-2/padding-1 stem only reads the top/left padding on an even input,
   so it is exported with padding 0 on a 161×161 input whose row 0 and column 0 are the zero point (−128), written by
   the firmware. Bit-exact (`tests/pico`), and removes a full-resolution PAD: 152 → 126 KB.
5. **Variant E does not fit yet: 225 KB.** AquaGain runs at 160×160×3 and keeps 3 full-resolution tensors alive.
   Options (AquaGain is A's, contract C2 → §8): (a) gain/bias in C on the board, in place in the input buffer (it is a
   global pool + a 3→12→6 MLP + per-channel affine), network starts at the local-contrast conv; (b) fold
   `x + 0.1·dwconv(x)` into one depthwise conv (exact) and/or into the stem conv; (c) AquaGain on a 1/2-resolution
   input. Each needs a measurement before the ablation (B-13).

Remaining for the real B-05 tick: 200 calibration images through `pico_preprocess` (needs A's data), nc = 12 model.
