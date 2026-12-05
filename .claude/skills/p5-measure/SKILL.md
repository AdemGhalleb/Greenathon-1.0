---
name: p5-measure
description: Run and report the official P5 embedded measurement on the ESP32 (FPS, latency p50/p95, RAM, model size, power, J/image, FPS/W, temperature/throttling, INT8 accuracy loss, MACs/params) following the jury protocol, including the dry run and the 15-minute official slot checklist. Use when building bench/ scripts, rehearsing the jury slot, or filling the P5 tables of the report.
---

# P5 measurement protocol (member B; 30 pts, measured live by the jury)

Category: **Microcontrôleur**. FPS levels ≥5 · 2–5 · 0.5–2 · <0.5. Latency p95 < 300 · 300–1000 · > 1000 ms. Input is always 640×640 (state the jury's written answer on internal resolution).

## What to measure and how
| Metric (pts) | How | Source of truth |
|---|---|---|
| Latency p50/p95 (4) | BENCH mode, 60 JPEGs × 5 passes = 300 inferences, end-to-end (decode + preprocess + Invoke + postprocess). `invoke_ms` reported too | `BENCH` serial lines → `bench/bench_serial.py` |
| FPS (6) | 1000 / mean end-to-end latency | same |
| RAM + model size (3) | `arena_used_bytes()`, `heap_caps_get_minimum_free_size()`, `.tflite` size in KB, `idf.py size` | serial + build output |
| Energy (5) | USB power meter inline (official); INA219 cross-check; idle power measured separately | power meter log + `bench/power_log.py` |
| Temperature / throttling (2) | DS18B20 on the module can, 1 Hz; 15-min continuous run; plot FPS(t) and T(t) | `experiments/figures/thermal.png` |
| INT8 loss (2) | mAP50-95 FP32 (PyTorch) vs INT8 (TFLite interpreter) on the full test split | `results.json` `mAP50_95` vs `mAP50_95_int8` |
| Complexity (2) | MACs + params counted on the exported graph | `inspect_ops.py` / profiler |

## Formulas (use exactly these in the report)
- `P_avg` (W) = mean power over the bench window. Also report `P_net = P_avg − P_idle`.
- `J/image = P_avg × total_inference_time_s / n_images`
- `FPS/W = FPS / P_avg`
- p50/p95 come from the sorted per-image end-to-end latencies (`numpy.percentile`). Never average the per-pass p95s.

## Before the slot (J2 08:30 dry run, rule: never discover the procedure in front of the jury)
- [ ] Flash `fw-final` on board #2. LittleFS image with the 60 bench JPEGs flashed. Wi-Fi off in BENCH.
- [ ] Power meter between the PC and the board, logging on. INA219 and DS18B20 logging, all clocks synced (PC time).
- [ ] Board warmed up (5 min continuous run) so the jury sees steady-state numbers.
- [ ] `bench/bench_serial.py --port /dev/ttyUSB0 --out experiments/p5_official/` tested end to end: it prints the summary table.
- [ ] Printed or on-screen sheet ready: board model, memory, model format (TFLite INT8, TFLM), input 640×640 → internal size, and the jury's written answer.
- [ ] Spare board flashed identically. Spare data cable.

## During the 15 minutes
1. Show the board, cable and power meter. State the config (CPU 240 MHz fixed, Wi-Fi off).
2. Run BENCH (≈ 300 inferences) live → p50, p95, FPS, RAM, model size.
3. Read power from the meter during the run → W, J/image, FPS/W. Mention the INA219 agreement.
4. Show the 15-min thermal curve recorded during the dry run and the current temperature.
5. Show the INT8 loss table and the MACs/params.
6. Keep all raw logs in `experiments/p5_official/` and photograph the power meter display.

## Report table (copy into `report/sections/B_embedded.md`)
| Carte | Format | Entrée | FPS | p50 (ms) | p95 (ms) | RAM arena (Ko) | Modèle (Ko) | P (W) | J/image | FPS/W | T max (°C) | ΔmAP INT8 | MACs | Params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

Honesty rules: GPU latencies never go in this table. If the tiling fallback was used, report it explicitly.
