# AquaLens-Pico firmware (ESP32-WROOM-32S) — member B

**Status: not started.** It waits for the board. Nothing in this folder has been built yet.

## Pinned toolchain
| Item | Version | Why |
|---|---|---|
| ESP-IDF | **v5.5.6** (latest v5.5.x when chosen) | mature line supported by esp-tflite-micro; v6.x avoided for the hackathon |
| Python for ESP-IDF | 3.11 (`/usr/bin/python3.11`) | system default 3.14 is too new for some IDF Python deps |
| Components | `espressif/esp-tflite-micro`, `espressif/esp_jpeg`, `joltwallet/littlefs` | TFLM + ESP-NN, scaled JPEG decode, bench images in flash |

Install when the board is here:
```bash
mkdir -p ~/esp && cd ~/esp
git clone -b v5.5.6 --depth 1 --recursive --shallow-submodules https://github.com/espressif/esp-idf.git esp-idf-v5.5.6
cd esp-idf-v5.5.6 && PATH=<dir with python3 -> python3.11>:$PATH ./install.sh esp32
. ./export.sh
```

## Model interface (fixed by ai/pico/export_pico.py, measured in experiments/pico_sizing.md §4)
| | |
|---|---|
| input | `int8 [1, 161, 161, 3]` NHWC, scale 1/255, zero point −128 → `q = pixel − 128`. **Row 0 and column 0 = −128** (pre-padded stem, written by the firmware); the image goes in rows/cols 1..160 |
| output `dist` | `int8 [1, 4, 525]`: left, top, right, bottom distances in grid cells (read scale/zero point from the tensor) |
| output `scores` | `int8 [1, 12, 525]`: class probabilities after sigmoid |
| candidates | 525 = 20² (stride 8) + 10² (stride 16) + 5² (stride 32), level by level, row by row |
| post-processing | for each candidate: best class ≥ conf → `x1 = (ax − l)·s`, `y1 = (ay − t)·s`, `x2 = (ax + r)·s`, `y2 = (ay + b)·s`, anchor `(x+0.5, y+0.5)`, then ×4 for the 640 canvas. **No NMS** (YOLO26 one-to-one head). Reference: `ai/pico/pico_decode.py` |
| ops | from `<name>.resolver.inc` written by `inspect_ops.py` (≈ 15 ops: Conv2D, DepthwiseConv2D, Add, Concatenation, StridedSlice, Transpose, Reshape, Pad, MaxPool2D, Mul, BatchMatMul, Softmax, Quantize, ResizeNearestNeighbor, Logistic) |
| arena | lower bound 126 KB (w 0.0625 and 0.125, ReLU) → start with a 140 KB static arena, then print `arena_used_bytes()` |
| flash | 139 KB (w 0.0625) / 236 KB (w 0.125) per model |

## Decisions already made (PC-side, see experiments/pico_sizing.md)
- Model: YOLO26-pico, width 0.0625, ReLU, input **160** (128 loses > 50 % of the boxes). ~61 k params, ~13 MMACs.
- Input pipeline: 640×640 JPEG → `esp_jpeg` decode at 1/4 → 160×160 → `pixel − 128` straight into the input tensor
  at offset (1, 1).
- Two models in flash: `pico_A` and `pico_E` (variant E does not fit the arena yet: see pico_sizing.md §4.5).
- Modes: **BENCH** (official P5, images from LittleFS, Wi-Fi off) and **HARNESS** (sim/demo only, protocol C3,
  identical to `tools/mock_esp32_server.py`).

## Next steps on the board (TEAM_TASKS.md §5)
B-01 toolchain + person_detection yardstick → B-06 minimal Invoke → B-07 JPEG pipeline → B-09 BENCH → B-11 HARNESS.
