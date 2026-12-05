---
name: train-experiment
description: Run a reproducible AquaLens training run or ablation (YOLO11 baseline, YOLO26n AquaLens-Pro, YOLO26-pico, D-FINE) with fixed seeds, resumable checkpoints and contract-C4 logging. Use when writing or running train.py / train_pico.py, launching ablation variants A–E × seeds, resuming a crashed Colab/Kaggle run, or building the mean ± std ablation table.
---

# Reproducible training runs (members A and B)

## Non-negotiables (they score P3 "rigueur" 4 pts and P7 reproducibility 4 pts)
- **Seeds:** set `random`, `numpy`, `torch` (+ `torch.cuda.manual_seed_all`), the DataLoader generator and worker seeds, and the rng passed to `scatter_aug`. With Ultralytics, also pass `seed=N, deterministic=True`.
- **Same split for every run:** `data/balanced/data.yaml`. Never train or validate on `test/`.
- **Variants:** A = nothing, B = CLAHE (`ai/preprocessing/clahe.py`), C = ScatterAug, D = AquaGain, E = ScatterAug + AquaGain. Everything else is identical (epochs, imgsz, batch, lr, pretrained weights).
- **Output:** every run writes `<out>/results.json` with **exactly** the contract C4 keys, then calls `common.results.log_run()`. If `common/` isn't there yet, just write the JSON; it gets imported later.
- Append new tool versions to `versions.txt` (`A ultralytics 8.x.y`) and each run to `seeds.txt` (`A E-s1 seed=1 epochs=60`).

## CLI shape (C4)
```bash
python ai/training/train.py --model pro --variant E --seed 1 --epochs 60 --imgsz 640 --out runs/E-s1
python ai/pico/train_pico.py --variant E --seed 1 --epochs 80 --imgsz 128 --width 0.0625 --out runs/PE-s1
```
`run_id` convention: `<variant>-s<seed>` for Pro (`E-s1`), `P<variant>-s<seed>` for Pico (`PE-s1`), `B0-s<seed>` for the P2 baseline, `DF-s<seed>` for D-FINE.

## Long or fragile runs (Colab/Kaggle)
- Save checkpoints to Drive every ~10 epochs (`save_period=10` in Ultralytics). Support `--resume` (Ultralytics: `YOLO('last.pt').train(resume=True)`).
- Short on time: **cut epochs, never seeds**. 3 seeds × 60 epochs is better than 1 × 200.
- Launch runs in the background and log to a file. Check them during the human stand-ups rather than babysitting them.

## Inserting AquaGain into YOLO26n
- Simplest robust route: a wrapper `nn.Module` that holds `AquaGain` and the YOLO model, with `forward(x) = yolo(aquagain(x))`. Alternatively, register `AquaGain` as a custom module in the model yaml as layer 0.
- Right after implementing it, **check that ONNX export works** and that onnxruntime matches torch (atol 1e-3). Use only standard ops: AdaptiveAvgPool, Conv, ReLU, Sigmoid, Mul, Add.

## Ablation table
- Build it **from `experiments/runs.csv` / `results.db`**, never by hand: group by (model, variant), then mean ± std of mAP50, mAP50-95 and recall over seeds.
- Add a per-class check: no class may lose more than 1 pt vs variant A ("mAP global non dégradé", 4 pts).
- Save `experiments/ablation_<model>.md` + a bar chart with error bars in `experiments/figures/`.

## Don't
- Don't tune hyperparameters on the test split. Don't compare runs with different epochs or imgsz in the same table. Don't mix 1-seed and 3-seed results in the same conclusion without a label.
