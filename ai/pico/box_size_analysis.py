#!/usr/bin/env python3
"""How many boxes survive at the Pico's internal resolution? (input for B-08)

Reads A's per-box statistics (normalized w/h on the original 1920x1080 frames) and
reports the short side of each box, in pixels, at a candidate input size S, for two
ways of producing the square 640x640 image:
  - squash:    1920x1080 resized to SxS (aspect not kept, no padding)
  - letterbox: aspect kept, 44% of the square is padding

Usage: python ai/pico/box_size_analysis.py [--csv reports/dataset_analysis/bbox_statistics.csv] [--md out.md]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

SIZES = (640, 320, 160, 128, 96)
SRC_ASPECT = 1080 / 1920  # A's audit: all images are 1920x1080


def load(path: Path):
    rows = list(csv.DictReader(open(path)))
    w = np.array([float(r["bbox_width"]) for r in rows])
    h = np.array([float(r["bbox_height"]) for r in rows])
    cls = np.array([r["class_name"] for r in rows])
    return w, h, cls


def short_side(w, h, s, mode):
    hs = 1.0 if mode == "squash" else SRC_ASPECT
    return np.minimum(w * s, h * s * hs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="reports/dataset_analysis/bbox_statistics.csv")
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    w, h, cls = load(Path(a.csv))
    out = [f"Boxes analysed: {len(w)} (source: `{a.csv}`)\n"]
    for mode in ("squash", "letterbox"):
        out += [f"\n### {mode}\n", "| S (px) | short side median | p10 | < 8 px | < 4 px |", "|---|---|---|---|---|"]
        for s in SIZES:
            m = short_side(w, h, s, mode)
            out.append(f"| {s} | {np.median(m):.1f} | {np.percentile(m, 10):.1f} | {100 * (m < 8).mean():.1f} % | {100 * (m < 4).mean():.1f} % |")
    out += ["\n### Per class, squash — share of boxes under 8 px", "| class | n | S=128 | S=160 | S=320 |", "|---|---|---|---|---|"]
    for c in sorted(set(cls)):
        k = cls == c
        cells = [f"{100 * (short_side(w[k], h[k], s, 'squash') < 8).mean():.0f} %" for s in (128, 160, 320)]
        out.append(f"| {c} | {k.sum()} | " + " | ".join(cells) + " |")
    text = "\n".join(out)
    print(text)
    if a.md:
        Path(a.md).write_text(text + "\n")


if __name__ == "__main__":
    main()
