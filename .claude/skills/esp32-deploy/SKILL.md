---
name: esp32-deploy
description: Deploy AquaLens-Pico to the ESP32-WROOM-32S with TensorFlow Lite Micro - INT8 TFLite export from Ultralytics, op inspection against TFLM, embedding the model in flash, ESP-IDF project setup, tensor arena sizing, JPEG-640 input pipeline, BENCH/HARNESS firmware modes and on-board debugging (crashes, arena too small, brownouts, unsupported ops). Use for any work in ai/pico/export*, firmware/esp32 or tools/mock_esp32_server.py.
---

# ESP32 deployment (member B)

**Board facts (decisive):** classic ESP32 (Xtensa LX6, 2 cores @ 240 MHz), **520 KB SRAM, no PSRAM**, 4 MB flash. Check PSRAM in the boot log once. A 640×640×3 image (1.2 MB) can never be in RAM. Weights live in flash and the tensor arena must fit in DRAM (target ≤ 100 KB, practical ceiling ~150 KB).

## 1. Export (PC)
```bash
yolo export model=runs/PE-s1/weights/best.pt format=tflite int8=True imgsz=128 data=<calib data.yaml>
# → best_saved_model/best_full_integer_quant.tflite  (full int8: input/output int8)
```
- Calibration: ~200 training images that went through `pico_preprocess()`, mixing **very turbid and clear** images (AquaGain's `x*gain` is the most quantization-sensitive layer).
- If the export contains top-k / NMS-like post-processing (TOPK_V2, GATHER_ND…), export the raw head instead and do the thresholding in C (about 336 candidates at 128 px, no NMS needed for YOLO26's one-to-one head).

## 2. Inspect ops (must pass before any firmware work)
`ai/pico/inspect_ops.py <model.tflite>`:
- list the ops with `tf.lite.Interpreter(...)._get_ops_details()` (or the `tflite` flatbuffer package)
- compare them with the list registered in the firmware's `MicroMutableOpResolver`
- print input/output dtype, shape, scale and zero_point
- exit non-zero on any op TFLM doesn't support

If C2PSA (attention) brings unsupported ops, drop it from `yolo26-pico.yaml`, retrain, and declare it in the report.

## 3. ESP-IDF project (firmware/esp32)
```bash
idf.py set-target esp32
idf.py add-dependency "espressif/esp-tflite-micro"   # brings esp-nn
idf.py add-dependency "espressif/esp_jpeg"           # TJpgDec wrapper, scaled decode
idf.py add-dependency "joltwallet/littlefs"
```
- **Model in flash:** `xxd -i model.tflite > main/model_data.cc`, then make the array `alignas(16) const unsigned char ...[]`. Both `pico_A` and `pico_E` go in (2 × ~300 KB).
- **Custom `partitions.csv`:** factory app large enough (≥ 1.5–2 MB) plus a `littlefs` partition (~2 MB) for the 60 bench JPEGs. Set `CONFIG_PARTITION_TABLE_CUSTOM` and the flash size to 4 MB.
- **sdkconfig:** CPU 240 MHz (`CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ_240`), `CONFIG_PM_ENABLE` off (no frequency scaling during measurement), compiler optimized for performance, main task stack ≥ 16 KB.
- **Arena:** `alignas(16) static uint8_t tensor_arena[kArena];` (static, in .bss). Start large, call `AllocateTensors()`, read `interpreter.arena_used_bytes()`, then set `kArena = used + ~4 KB`. Check `idf.py size` and `heap_caps_get_largest_free_block(MALLOC_CAP_8BIT)` **with Wi-Fi on** (HARNESS mode costs ~50–80 KB).

## 4. Input pipeline (must equal `pico_preprocess`)
JPEG 640 → `esp_jpeg` decode with scale 1/4 (→ 160×160), with an output callback per block → nearest/area resize to the model size → int8 using the input `scale`/`zero_point` → written straight into the input tensor. **Never allocate a full-resolution buffer.**

Post-processing: dequantize the outputs, apply a confidence threshold, convert to boxes, rescale to 640×640 pixels. Output per contract C3.

## 5. Modes
- **BENCH:** Wi-Fi off. Read `/littlefs/*.jpg`, do 5 passes, time with `esp_timer_get_time()` around the whole pipeline (`lat_ms`) and around `Invoke()` (`invoke_ms`). Print `BENCH,...` lines and `BENCH_SUMMARY` exactly as in C3.
- **HARNESS** (sim + pitch demo only; Wi-Fi stands in for the camera cable, never used for the P5 measurement): Wi-Fi STA on SSID `AQUALENS`, TCP server on port 3333 using the C3 framing. `set_model` switches the interpreter between the two flash models (re-create the interpreter on the same arena). LED GPIO2/GPIO26 and buzzer GPIO25 fire on detection.

## 6. Verify
- **Board vs PC:** 20 images through the PC TFLite interpreter (`pico_preprocess` input) and through the board. Expect int8 output differences ≤ 1–2 LSB (ESP-NN rounding).
- `tools/mock_esp32_server.py` must pass `tests/contracts/test_c3_*` exactly like the board.

## Debugging
| Symptom | Likely cause / fix |
|---|---|
| `Didn't find op for builtin opcode` | op missing in the resolver → add it, or re-export without it |
| `Arena size is too small` / AllocateTensors fails | raise `kArena`, or reduce width/imgsz; turn Wi-Fi off in BENCH |
| `Guru Meditation` / stack overflow at Invoke | raise the main task stack, or run inference in its own task with a big stack |
| Random resets during Wi-Fi | brownout: better USB cable or port, 470 µF capacitor on 5 V |
| `DRAM segment data does not fit` at link time | static arena too big for DRAM → shrink it, or move big buffers to the heap |
| Board not seen on `/dev/ttyUSB*` | charge-only cable, missing CP210x/CH340 driver, or user not in the `uucp`/`dialout` group |
| Boxes shifted or scaled | resize/rescale mismatch with `pico_preprocess` → run the board vs PC check |

Flash and monitor: `idf.py -p /dev/ttyUSB0 -b 921600 flash monitor` (exit the monitor with `Ctrl+]`).
