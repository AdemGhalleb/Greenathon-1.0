#!/usr/bin/env python3
"""Check an exported Pico .tflite against its PyTorch source, on the same images (B-05 "Done when").

  python ai/pico/verify_export.py --weights runs/PE-s1/weights/best.pt --tflite artifacts/pico/PE-s1.tflite

Reference = the original PyTorch model as Ultralytics runs it (stem padding 1, S×S input, one-to-one head, float,
            Ultralytics' own box decode → x1,y1,x2,y2 pixels + scores).
Tested    = the .tflite run like the board does it: uint8 pixels → int8 (scale/zero point), pre-padded row/column if the
            input is (S+1)×(S+1), two int8 outputs dequantised, boxes decoded with pico_decode.py (= the C code).
            So this checks the export AND the board-side decode.
Reports the error on scores and boxes (in pixels of the 640 canvas) and whether both keep the same candidates above
the threshold. Exit 1 if the error exceeds --max-score-err / --max-box-err.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ai" / "pico"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tflite", required=True)
    ap.add_argument("--imgsz", type=int, default=160)
    ap.add_argument("--images", default=None, help="dir of images (default: coco8)")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--max-score-err", type=float, default=0.05)
    ap.add_argument("--max-box-err", type=float, default=16.0, help="640-canvas pixels")
    a = ap.parse_args(argv)

    import torch

    from export_pico import calib_images, load_model
    from inspect_ops import load_interpreter
    from pico_decode import decode_boxes

    ref = load_model(a.weights)
    head = ref.model[-1]
    head.export = True
    head.postprocess = lambda y: y.permute(0, 2, 1)  # all N candidates, (B, 4+nc, N), boxes xyxy pixels
    imgs = calib_images(a.images, a.imgsz, a.n, prepad=False)  # N,H,W,C float 0..1 (= uint8/255 exactly)

    it = load_interpreter(a.tflite)
    inp = it.get_input_details()[0]
    outs = {("dist" if d["shape"][1] == 4 else "scores"): d for d in it.get_output_details()}
    side = int(inp["shape"][1])
    prepad = side == a.imgsz + 1
    s_in, zp_in = inp["quantization"]

    def deq(name):
        d = outs[name]
        s, z = d["quantization"]
        return (it.get_tensor(d["index"])[0].astype(np.float32) - z) * s

    score_err, box_err, agree, n_ref, n_q = [], [], 0, 0, 0
    for x in imgs:
        with torch.no_grad():
            y_ref = ref(torch.from_numpy(x).permute(2, 0, 1)[None].float())[0].numpy()  # (4+nc, N)
        q = np.clip(np.round(x / s_in + zp_in), -128, 127).astype(np.int8)
        if prepad:
            q = np.pad(q, ((1, 0), (1, 0), (0, 0)), constant_values=zp_in)
        it.set_tensor(inp["index"], q[None])
        it.invoke()
        sc_q, box_q = deq("scores"), decode_boxes(deq("dist"), a.imgsz).T  # (nc,N), (4,N) pixels
        y_q = np.concatenate([box_q, sc_q])
        score_err.append(np.abs(y_q[4:] - y_ref[4:]).max())
        box_err.append(np.abs(y_q[:4] - y_ref[:4]).max() * 640 / a.imgsz)
        keep_r, keep_q = y_ref[4:].max(0) >= a.conf, y_q[4:].max(0) >= a.conf
        n_ref, n_q, agree = n_ref + keep_r.sum(), n_q + keep_q.sum(), agree + (keep_r & keep_q).sum()

    se, be = float(np.max(score_err)), float(np.max(box_err))
    s_sc, s_d = outs["scores"]["quantization"][0], outs["dist"]["quantization"][0]
    print(f"{len(imgs)} images, input {side}x{side} int8 (prepad={prepad}); output scales: scores {s_sc:.5g}, "
          f"dist {s_d:.5g} grid cells")
    print(f"max |score error| {se:.4f}   (one int8 step = {s_sc:.4f})")
    print(f"max |box error|   {be:.2f} px on the 640 canvas")
    print(f"candidates >= {a.conf}: reference {n_ref}, tflite {n_q}, both {agree}")
    ok = se <= a.max_score_err and be <= a.max_box_err
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
