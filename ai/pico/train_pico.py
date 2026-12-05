#!/usr/bin/env python3
"""Train AquaLens-Pico (YOLO26 scaled down for the ESP32) — honours contract C4.

  python ai/pico/train_pico.py --variant E --seed 1 --epochs 80 --imgsz 160 --width 0.0625 \
      --data artifacts/pico/datasets/pico160/data.yaml --out runs/PE-s1

Variants (plan ★):  A = nothing · C = ScatterAug · D = AquaGain · E = ScatterAug + AquaGain
  - AquaGain (D, E) is inserted as layer 0 of the network, so it is trained end-to-end and exported in the .tflite.
  - ScatterAug (C, E) is applied when the Pico dataset is built (it must act on the 640 image *before*
    pico_preprocess, like real turbidity) → pass a dataset built with ScatterAug via --data for C/E.
    This script only checks the dataset's `scatteraug:` flag matches the variant.

Writes <out>/results.json with exactly the C4 keys and logs via common.results if available.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- AquaGain (contract C2)
def get_aquagain_cls():
    try:
        from ai.aqualens.aquagain import AquaGain  # A's implementation (C2) once delivered

        return AquaGain
    except ImportError:
        from ai.pico.aquagain_mock import AquaGain  # C2 mock (module-level, picklable)

        return AquaGain


def register_aquagain():
    """Make `AquaGain` resolvable by Ultralytics' yaml parser (parse_model looks names up in tasks' globals)."""
    import ultralytics.nn.tasks as tasks

    tasks.AquaGain = get_aquagain_cls()


def build_cfg(width: float, aquagain: bool, attention: bool = True, act: str | None = None) -> dict:
    sys.path.insert(0, str(HERE))
    from model_stats import variant_cfg

    cfg = variant_cfg(width, attention, act)
    if not aquagain:
        return cfg
    cfg = copy.deepcopy(cfg)

    def shift(f):
        return f if f < 0 else f + 1  # absolute layer indices move by one after inserting layer 0

    cfg["backbone"] = [[-1, 1, "AquaGain", []]] + cfg["backbone"]
    cfg["head"] = [[[shift(x) for x in l[0]] if isinstance(l[0], list) else shift(l[0])] + l[1:] for l in cfg["head"]]
    return cfg


# --------------------------------------------------------------------------- helpers
def seed_everything(seed: int):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check_dataset_variant(data: str, variant: str):
    p = Path(data)
    if not p.exists():
        return  # Ultralytics built-in names like coco8.yaml (smoke tests)
    meta = yaml.safe_load(p.read_text()) or {}
    has_sa = bool(meta.get("scatteraug", False))
    want = variant in ("C", "E")
    if "scatteraug" in meta and has_sa != want:
        sys.exit(f"variant {variant} needs a dataset with scatteraug={want}, but {data} has scatteraug={has_sa}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=list("ACDE"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=160)
    ap.add_argument("--width", type=float, default=0.0625)
    ap.add_argument("--no-attn", action="store_true", help="drop C2PSA (only if TFLM rejects its ops)")
    ap.add_argument("--act", default="nn.ReLU()", help='activation for every Conv; "nn.SiLU()" = upstream YOLO26')
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)

    check_dataset_variant(a.data, a.variant)
    seed_everything(a.seed)
    register_aquagain()
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    out = Path(a.out).resolve()
    run_id = f"P{a.variant}-s{a.seed}"
    t0 = time.time()
    if a.resume:
        model = YOLO(str(out / "weights" / "last.pt"))
        model.train(resume=True)
    else:
        cfg = build_cfg(a.width, aquagain=a.variant in ("D", "E"), attention=not a.no_attn, act=a.act)
        out.mkdir(parents=True, exist_ok=True)
        cfg_path = out / "model.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        model = YOLO(str(cfg_path))
        model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, seed=a.seed, deterministic=True,
                    project=str(out.parent), name=out.name, exist_ok=True, save_period=10, device=a.device,
                    workers=a.workers, pretrained=False, plots=False, verbose=False)
    train_min = (time.time() - t0) / 60

    best = out / "weights" / "best.pt"
    model = YOLO(str(best if best.exists() else out / "weights" / "last.pt"))
    m = model.val(data=a.data, imgsz=a.imgsz, batch=a.batch, device=a.device, plots=False, verbose=False)
    net = model.model
    result = {
        "run_id": run_id, "model": "pico", "variant": a.variant, "seed": a.seed, "imgsz": a.imgsz, "width": a.width, "act": a.act,
        "mAP50": round(float(m.box.map50), 5), "mAP50_95": round(float(m.box.map), 5),
        "recall": round(float(m.box.mr), 5), "precision": round(float(m.box.mp), 5), "mAP50_95_int8": None,
        "params": int(sum(p.numel() for p in net.parameters())),
        "macs": int(get_flops(net, imgsz=a.imgsz) / 2 * 1e9),
        "train_time_min": round(train_min, 2), "weights": str(best),
    }
    (out / "results.json").write_text(json.dumps(result, indent=2))
    try:
        from common.results import log_run  # C4 helper from C, once delivered

        log_run(result)
    except ImportError:
        pass  # contract C4 mock: results.json only, imported later with `python -m common.results import`
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
