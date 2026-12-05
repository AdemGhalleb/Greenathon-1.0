"""Reference decode of the AquaLens-Pico outputs — the exact algorithm the ESP32 firmware implements in C.

The .tflite has two int8 outputs (export_pico.py):
  dist   (1, 4, N)  left, top, right, bottom distances from the anchor, in grid cells of that anchor's level
  scores (1, nc, N) class probabilities (sigmoid already applied), 0..1
with N = sum over levels of (S/stride)², levels stride 8, 16, 32 (P3, P4, P5), anchors level by level, row by row
(y outer, x inner) — the order of Ultralytics' make_anchors. The anchor of cell (x, y) is its centre (x+0.5, y+0.5).

Decode (YOLO26 one-to-one head: no NMS, no DFL):
  keep candidate n if max_c scores[c, n] >= conf
  x1 = (ax - l) * stride,  y1 = (ay - t) * stride,  x2 = (ax + r) * stride,  y2 = (ay + b) * stride   (input pixels)
Boxes are in input pixels (S×S); multiply by 640 / S for the 640×640 canvas of the challenge.

Why not decode inside the network: in int8, the anchor coordinates (0..S/8) and the small offsets share one scale,
which costs about a grid cell of precision (~32 px at 640); in C, float decode is exact and costs ~2k operations.
"""
from __future__ import annotations

import numpy as np

STRIDES = (8, 16, 32)


def anchors(imgsz: int, strides=STRIDES) -> tuple[np.ndarray, np.ndarray]:
    """(N, 2) anchor centres in grid cells and (N,) stride of each anchor."""
    pts, st = [], []
    for s in strides:
        n = imgsz // s
        ys, xs = np.meshgrid(np.arange(n, dtype=np.float32) + 0.5, np.arange(n, dtype=np.float32) + 0.5, indexing="ij")
        pts.append(np.stack([xs.ravel(), ys.ravel()], 1))
        st.append(np.full(n * n, s, np.float32))
    return np.concatenate(pts), np.concatenate(st)


def decode_boxes(dist: np.ndarray, imgsz: int) -> np.ndarray:
    """dist (4, N) l,t,r,b in grid cells → (N, 4) x1,y1,x2,y2 in input pixels."""
    a, s = anchors(imgsz)
    if dist.shape[1] != len(a):
        raise ValueError(f"{dist.shape[1]} candidates but {len(a)} anchors for imgsz={imgsz}")
    l, t, r, b = dist
    return np.stack([(a[:, 0] - l) * s, (a[:, 1] - t) * s, (a[:, 0] + r) * s, (a[:, 1] + b) * s], 1)


def detections(dist: np.ndarray, scores: np.ndarray, imgsz: int, conf: float, canvas: int = 640) -> list[dict]:
    """Full board-side post-processing → C3 RESULT `dets` (boxes on the 640 canvas)."""
    best, cls = scores.max(0), scores.argmax(0)
    keep = np.flatnonzero(best >= conf)
    boxes = decode_boxes(dist, imgsz)[keep]
    boxes = np.clip(boxes * (canvas / imgsz), 0, canvas)
    return [{"box": [round(float(v), 1) for v in bx], "score": round(float(best[k]), 4), "cls": int(cls[k])}
            for bx, k in zip(boxes, keep)]
