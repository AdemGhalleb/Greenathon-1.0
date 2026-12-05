#!/usr/bin/env python3
"""Export AquaLens-Pico to a *fully integer* INT8 TFLite model for TensorFlow Lite Micro (B-05).

  python ai/pico/export_pico.py --weights runs/PE-s1/weights/best.pt --imgsz 160 \
      --calib-dir artifacts/pico/calib160 --name PE-s1

Why not `yolo export format=tflite int8=True`? (checked with ultralytics 8.4.227)
  * it disables YOLO26's one-to-one (NMS-free) head for INT8 and exports the one-to-many head → NMS on the board;
  * it keeps float32 input/output in NCHW: a 160×160×3 float input alone is 300 KB of arena.

This script instead:
  0. removes the stem's full-resolution PAD (see load_pico_export: input becomes (S+1)×(S+1), --no-prepad to keep it);
  1. keeps the one-to-one head and exports two raw outputs, without TopK or box decode: dist (1,4,N) in grid cells
     and scores (1,nc,N) after sigmoid. The board thresholds the N candidates and decodes the kept ones
     (pico_decode.py = the reference of the C code): no NMS, no sort;
  2. PyTorch → ONNX (opset 17) → onnx2tf → full-integer TFLite, int8 input in NHWC (pixel - 128) and int8 outputs;
  3. runs inspect_ops.py (TFLM op gate + arena/flash budget) and writes artifacts/pico/<name>.{tflite,ops.json,resolver.inc}.

Calibration (plan ★): ~200 images that went through the *same* pico_preprocess() as the board, including very
turbid ones → --calib-dir with .jpg/.png files. Without one, the images of Ultralytics' coco8 are used (de-risking
only: graph, ops and sizes are right, accuracy is meaningless).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ai" / "pico"))


def load_model(weights: str):
    """Ultralytics model with the one-to-one head selected and BN fused (the one-to-many branch is dropped)."""
    from train_pico import register_aquagain

    register_aquagain()
    from ultralytics import YOLO

    model = YOLO(weights).model.float().eval()
    head = model.model[-1]
    if getattr(head, "one2one_cv2", None) is None:
        raise SystemExit("model has no one-to-one head: not a YOLO26 end2end model")
    head.end2end = True
    model.fuse(verbose=False)
    return model


def load_pico_export(weights: str, imgsz: int, prepad: bool = True):
    """eval nn.Module: (1,3,S',S') float 0..1 → (dist (1,4,N), scores (1,nc,N)) — see pico_decode.py.

    Two separate outputs, box decode left to the board: an int8 tensor has one scale, so mixing anchor coordinates,
    pixel boxes and 0..1 scores in one tensor destroys the boxes (verify_export.py measured every box ≈ 0 with the
    Ultralytics decode + concat, then ~67 px error with the decode kept in the graph).

    prepad: the stem conv (3×3, stride 2, padding 1) on an even input only ever reads the top/left padding. Exported
    with padding 0 on a (S+1)×(S+1) input whose row 0 and column 0 are zero, it computes exactly the same thing, but
    without the explicit full-resolution PAD that onnx2tf otherwise inserts (TF 'SAME' pads bottom/right instead):
    that PAD is the arena peak (~152 KB at 160). The board writes the zero row/column (int8 zero point) itself."""
    model = load_model(weights)
    head = model.model[-1]
    if prepad:
        conv = model.model[0].conv if hasattr(model.model[0], "conv") else None
        if conv is None or conv.kernel_size != (3, 3) or conv.stride != (2, 2) or conv.padding != (1, 1) or imgsz % 2:
            raise SystemExit("--prepad needs a 3x3/s2/p1 Conv stem and an even imgsz (AquaGain first? use --no-prepad)")
        conv.padding = (0, 0)

    def head_forward(x):
        p = head.forward_head(x, **head.one2one)
        return p["boxes"], p["scores"].sigmoid()

    head.forward = head_forward
    return model.eval(), model.names


def calib_images(calib_dir: str | None, imgsz: int, n: int, prepad: bool) -> np.ndarray:
    from PIL import Image

    if calib_dir:
        files = sorted(p for p in Path(calib_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    else:
        from ultralytics.data.utils import check_det_dataset

        d = check_det_dataset("coco8.yaml")
        files = sorted(Path(d["train"]).glob("*.jpg")) + sorted(Path(d["val"]).glob("*.jpg"))
    if not files:
        raise SystemExit(f"no calibration images found in {calib_dir}")
    files = files[:n]
    # squash resize (no letterbox), same as experiments/pico_sizing.md recommends; calib-dir images should
    # already be pico_preprocess() output at the right size, in which case this is a no-op
    arr = [np.asarray(Image.open(f).convert("RGB").resize((imgsz, imgsz), Image.BILINEAR), np.float32) / 255.0
           for f in files]
    x = np.stack(arr)  # N,H,W,C in 0..1
    return np.pad(x, ((0, 0), (1, 0), (1, 0), (0, 0))) if prepad else x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help=".pt checkpoint, or a model yaml (untrained, for de-risking)")
    ap.add_argument("--imgsz", type=int, default=160)
    ap.add_argument("--calib-dir", default=None)
    ap.add_argument("--n-calib", type=int, default=200)
    ap.add_argument("--name", required=True, help="artifact name, e.g. PE-s1")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "pico"))
    ap.add_argument("--no-prepad", dest="prepad", action="store_false", help="keep the stem padding in the graph")
    ap.add_argument("--work", default=None, help="scratch dir for onnx/onnx2tf files (default <out>/<name>_work)")
    a = ap.parse_args(argv)

    import torch

    out = Path(a.out)
    work = Path(a.work) if a.work else out / f"{a.name}_work"
    work.mkdir(parents=True, exist_ok=True)

    net, names = load_pico_export(a.weights, a.imgsz, a.prepad)
    side = a.imgsz + 1 if a.prepad else a.imgsz
    x = torch.zeros(1, 3, side, side)
    with torch.no_grad():
        dist, scores = net(x)
    print(f"input {side}x{side}{' (row/col 0 = zero padding, written by the board)' if a.prepad else ''}; "
          f"outputs dist {tuple(dist.shape)}, scores {tuple(scores.shape)} ({scores.shape[2]} candidates)")

    onnx_path = work / f"{a.name}.onnx"
    torch.onnx.export(net, x, str(onnx_path), opset_version=17, input_names=["images"], output_names=["dist", "scores"],
                      dynamo=False)
    try:
        import onnxslim

        onnxslim.slim(str(onnx_path), str(onnx_path))
    except Exception as e:  # noqa: BLE001
        print(f"onnxslim skipped: {e}")

    calib = calib_images(a.calib_dir, a.imgsz, a.n_calib, a.prepad)
    calib_npy = work / "calib.npy"
    np.save(calib_npy, calib)
    print(f"calibration: {len(calib)} images {calib.shape[1:]}" + ("" if a.calib_dir else "  (coco8: de-risking only)"))
    # onnx2tf downloads a 20-image sample file from GitHub for its own output check (it fails offline or behind
    # a bad proxy). Providing a local file with that name, made from our images, avoids the download.
    np.save(work / "calibration_image_sample_data_20x128x128x3_float32.npy",
            np.resize(calib, (20, *calib.shape[1:])).astype(np.float32))

    tf_dir = work / "tf"
    cmd = ["onnx2tf", "-i", str(onnx_path), "-o", str(tf_dir), "-oiqt", "-qt", "per-channel",
           "-cind", "images", str(calib_npy), "[[[[0.0,0.0,0.0]]]]", "[[[[1.0,1.0,1.0]]]]",
           "-iqd", "int8", "-oqd", "int8", "-n"]
    print("$", " ".join(cmd))
    rc = subprocess.call(cmd, cwd=work, env={**__import__("os").environ, "TF_CPP_MIN_LOG_LEVEL": "2"})
    if rc != 0:
        print(f"onnx2tf failed (exit {rc})")
        return 2
    cands = sorted(tf_dir.glob("*_full_integer_quant.tflite"))
    if not cands:
        print(f"no *_full_integer_quant.tflite in {tf_dir}: {[p.name for p in tf_dir.iterdir()]}")
        return 2

    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"{a.name}.tflite"
    shutil.copy2(cands[0], dst)
    rc = subprocess.call([sys.executable, str(ROOT / "ai" / "pico" / "inspect_ops.py"), str(dst),
                          "--json", str(out / f"{a.name}.ops.json"),
                          "--resolver", str(out / f"{a.name}.resolver.inc")])
    print(f"\nartifact: {dst}  (inspect_ops exit code {rc})")
    return rc


if __name__ == "__main__":
    sys.exit(main())
