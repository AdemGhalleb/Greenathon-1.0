# Progress — member B (ESP32: AquaLens-Pico, firmware, measurements)

## 2026-12-05 20:27 B/claude — B-00, B-04, B-05, B-12 (pre-hardware, pre-data)

**Context:** no ESP32 yet, no dataset on this machine. Only PC-side work; all models are untrained or trained 1–3
epochs on Ultralytics' coco8 (accuracy meaningless, graph/sizes/ops real). Env: `~/.venvs/aqualens-b` (Python 3.11,
`requirements/B.txt`, torch 2.14.1+cu130, ultralytics 8.4.227, tensorflow 2.20.0, onnx2tf 1.28.8, ai-edge-litert 2.3.0).

**Done**
- B-00: `requirements/B.txt`, `tests/contracts/test_c3_protocol.py` (6 tests, mock in-process or `ESP32_HOST`/`ESP32_PORT`).
- B-12 (protocol part): `tools/mock_esp32_server.py` (C3 server: `--dummy` fake detections, or `--model NAME=x.tflite`
  running the Pico export exactly like the board: 161×161 pre-padded int8 input, two outputs, `pico_decode`),
  `bench/c3_client.py` (reference client for C).
- B-04: `ai/pico/yolo26-pico.yaml` (+ 4 generated variants), `model_stats.py`, `train_pico.py` (C4, variants A/C/D/E,
  `--act`, AquaGain inserted as layer 0 for D/E), `aquagain_mock.py` (C2 mock, picklable).
- B-05: `export_pico.py` (one-to-one head, two raw outputs, ONNX → onnx2tf full int8, pre-padded stem),
  `inspect_ops.py` (TFLM op gate, lifetime-based arena bound, resolver lines), `verify_export.py`
  (int8 .tflite + board decode vs PyTorch), `pico_decode.py` (reference of the C post-processing).
- Sizing inputs: `box_size_analysis.py` on A's bbox CSV; everything written up in `experiments/pico_sizing.md`.
- `firmware/esp32/README.md`: pinned toolchain + the exact model interface for the firmware.

**Evidence**
- `pytest tests/contracts tests/pico -q` → 10 passed; `ESP32_HOST=127.0.0.1 ESP32_PORT=9 pytest tests/contracts` → 6 skipped.
- `export_pico.py` (ReLU, w 0.0625, 160) → 139 KB, 228 ops, arena lower bound 126 KB, `PASS all ops supported by TFLM`.
- `verify_export.py` (PA ReLU checkpoint) → max score error 0.0002, max box error 0.50 px @640 → PASS.
- Mock + exported .tflite over C3 (in-process): set_conf 0 → 525 dets, all boxes inside 640, corner boxes match hand calc.
- `train_pico.py --variant A|E --epochs 1..3 --data coco8.yaml` → `results.json` with C4 keys.

**Next**
- With A's data: Pico dataset at 160 through `pico_preprocess`, 5-epoch run on `data/raw` (B-04 tick), 200-image
  calibration (B-05 tick), sizing grid training.
- With the board: B-01 (IDF v5.5.6 + person_detection yardstick), B-06 (minimal Invoke with the generated resolver).
- Decide with A how AquaGain fits the arena (variant E = 225 KB) — §8.

**Gotchas**
- Don't use `yolo export format=tflite int8=True` for the Pico: it silently drops the NMS-free head and keeps float I/O.
- Never put boxes and scores (or anchors and offsets) in one int8 tensor: one scale per tensor.
- A model built from a `.yaml` has new random weights at every load: compare exports against a saved `.pt`.
- onnx2tf downloads a sample .npy from GitHub at start-up (broken download → pickle error); `export_pico.py` writes it
  locally from the calibration images.
- Ultralytics downloads coco8 into `./datasets/` inside the repo: not ignored by `.gitignore` yet, never commit it.
- `pkill -f <pattern>` kills the calling shell when the pattern is in its own command line: use exact PIDs.
