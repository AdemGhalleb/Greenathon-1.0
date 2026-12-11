# AquaLens

**AquaLens investigates underwater litter detection from image capture to edge inference, combining domain-aware training with a detector designed for constrained hardware.**

## Project overview

Underwater litter detection brings together two hard problems: objects are often small and visually degraded, while the detector may need to run on a low-power embedded board. AquaLens studies how underwater-specific data preparation, image correction, physically motivated augmentation, and compact object detection can work together without assuming that any one enhancement improves detection by itself.

The system is organized around two related model paths:

- **AquaLens-Pro** is the research path for high-resolution training and controlled component ablations. The design uses YOLO26n at 640-pixel input with AquaGain and ScatterAug, compared with an unmodified baseline and preprocessing variants.
- **AquaLens-Pico** is the compact path for an ESP32-WROOM-32S. It scales a YOLO26 detector, uses decoder-assisted JPEG downsampling and full-integer INT8 export, and targets TensorFlow Lite Micro inference.

Both paths share a dataset, class map, and evaluation principles. Pro tests whether the AquaLens ideas improve detection; Pico explores the accuracy, memory, latency, and energy trade-offs that determine whether a model is practical at the edge.

## The underwater detection challenge

Water changes how light reaches the camera. Wavelength-dependent absorption shifts color, suspended particles scatter light and create veiling haze, and turbidity reduces visibility and contrast. Artificial lighting and uneven illumination can add strong local variation. Objects may be distant, partly occluded, or only a few pixels wide after resizing. The dataset also has a long-tailed class distribution, so a detector can perform well on common categories while missing rare ones.

These effects interact. A color correction that looks pleasing can erase useful class cues; stronger contrast can amplify noise; aggressive downsampling can remove a small object before the detector sees it. AquaLens treats these as measurable detection questions: evaluate on the task labels, inspect per-class and object-scale behavior, and compare models under the same data and inference conditions.

## AquaLens approach

| Component | Role in the system | Design rationale |
|---|---|---|
| Dataset validation and preparation | Check image/label integrity, convert source polygons to detection boxes, preserve source split membership, and prepare training-only balancing/augmentation. | Reliable comparisons depend on valid annotations and controlled data changes. |
| **AquaGain** | A trainable, lightweight image-correction layer placed before the detector. Global pooling predicts channel-wise gain and bias; a depthwise local residual adds spatial correction. | Learn correction from detection loss so the model can retain features useful for localization and classification. |
| **ScatterAug** | Training-time haze and scattering augmentation with channel-dependent attenuation, a spatial depth field, and veiling light. | Expose the detector to plausible appearance variation without adding an enhancement network at inference. |
| **CLAHE preprocessing** | Gray-world color balancing followed by CLAHE on Lab lightness; used as a conventional preprocessing comparison. | Test whether a fixed correction is useful and how it compares with a learned layer. |
| Detector | YOLO11s baseline for reference; YOLO26n for AquaLens-Pro; scaled YOLO26 for Pico. | Compare a conventional baseline, the main research model, and an edge-oriented model family. |
| Evaluation | Validation and held-out test metrics, component ablations, video analysis, and edge measurements. | Measure accuracy, robustness, and operational cost rather than relying on visual quality or FPS alone. |

ScatterAug is inspired by underwater image-formation models, including Jaffe–McGlamery. Its implementation is a stochastic training augmentation, not a calibrated water simulator. AquaGain and CLAHE are alternative correction approaches: their value must be established through detection metrics and ablations, not assumed from enhanced appearance.

## System architecture

The diagram shows the complete intended workflow. Solid paths have reference components or data artifacts in the repository; dashed paths require additional integration.

```mermaid
flowchart LR
    RAW[Raw underwater images<br/>Roboflow polygons] --> VALID[Annotation and image validation]
    VALID --> SPLIT[Preserved train / validation / test splits]
    SPLIT --> PREP[Detection boxes and train-only balancing]
    PREP -.-> AUG[Training input pipeline<br/>ScatterAug / CLAHE variants]
    AUG -.-> PRO[AquaLens-Pro<br/>YOLO26n + AquaGain, 640 px]
    AUG -.-> PICO[AquaLens-Pico<br/>scaled YOLO26, internal 160 px]
    BASE[YOLO11s baseline] -.-> EXP[Controlled training and ablation]
    PRO -.-> EXP
    PICO --> EXP
    EXP --> EVAL[Validation and held-out evaluation<br/>mAP, precision, recall, per-class]
    EXP --> EXPORT[INT8 TFLite export<br/>operator and arena analysis]
    EXPORT -. designed target .-> EDGE[ESP32-WROOM-32S<br/>TensorFlow Lite Micro]
    EVAL --> VIDEO[ROV video evaluation<br/>temporal behavior and detections]
    EDGE -. planned BENCH / HARNESS .-> HW[Latency, throughput, memory,<br/>power, energy, temperature]
    VIDEO -. planned system integration .-> SYS[Simulation, service,<br/>and monitoring interfaces]
```

### Inference paths

The GPU path evaluates 640×640 images with the selected detector and preprocessing variant. The Pico path is designed to accept a 640×640 JPEG, decode it at reduced resolution, resize to the model input, quantize to INT8, run YOLO26's one-to-one head, and decode the raw box-distance and class-score outputs. Box decoding and thresholding are kept outside the exported graph; YOLO26's one-to-one head avoids NMS in this path.

On PC, `ai/preprocessing/pico.py` provides the reference JPEG transform using Pillow's reduced-resolution `draft` decode followed by resize. This requests the JPEG decoder's reduced-resolution IDCT path when supported, rather than decoding all full-resolution pixels first. On the board, the design uses `esp_jpeg` reduced-scale decode. Call the reference with the selected model size explicitly; its shared-interface default is 128 pixels while the current Pico sizing recommendation is 160. Decoder and resize parity are important to check between PC and board.

## Dataset and data preparation

The project uses the SmallTrash-Net “detect underwater” Roboflow export, version 1, with YOLO segmentation annotations. The audit recorded **5,323 readable 1920×1080 images**, **15,286 polygons**, and **12 classes** in the supplied splits: 3,726 train, 1,065 validation, and 532 test. The source split membership is preserved in the derived detection data. Each polygon is converted to its axis-aligned enclosing rectangle in normalized YOLO format (`class cx cy w h`); empty annotation files are retained.

| ID | Class | ID | Class |
|---:|---|---:|---|
| 0 | `animal_etc` | 6 | `bottle_glass` |
| 1 | `animal_fish` | 7 | `bottle_plastic` |
| 2 | `animal_shells` | 8 | `can_metal` |
| 3 | `animal_sponge` | 9 | `net_plastic` |
| 4 | `animal_urchin` | 10 | `rope_fiber` |
| 5 | `bag_plastic` | 11 | `tire_rubber` |

The canonical class map is [data/classes.yaml](data/classes.yaml). Dataset scripts support audit, distribution and box-size analysis, image-quality screening, annotation visualization, and exact/perceptual duplicate review. Measurements such as low contrast, blur, and perceptual similarity are triage heuristics, not definitive image labels.

### Annotated dataset samples

| `animal_fish` | `bag_plastic` |
|---|---|
| [![Fish annotation](reports/dataset_analysis/annotated_samples/class_01_03.jpg)](reports/dataset_analysis/annotated_samples/class_01_03.jpg) | [![Plastic bag annotation](reports/dataset_analysis/annotated_samples/class_05_02.jpg)](reports/dataset_analysis/annotated_samples/class_05_02.jpg) |

| `bottle_plastic` | `tire_rubber` |
|---|---|
| [![Plastic bottle annotation](reports/dataset_analysis/annotated_samples/class_07_01.jpg)](reports/dataset_analysis/annotated_samples/class_07_01.jpg) | [![Rubber tire annotation](reports/dataset_analysis/annotated_samples/class_11_02.jpg)](reports/dataset_analysis/annotated_samples/class_11_02.jpg) |

Training-only balancing adds 894 samples in the prepared local dataset through at most one horizontal flip per selected source image plus mild brightness jitter. Validation and test data are not augmented. The procedure reduces some class gaps but does not eliminate imbalance; for example, `animal_fish` remains represented by 46 training images after augmentation.

Split independence also deserves care. The audit found zero byte-identical cross-split groups but 10,417 perceptual candidate pairs. Five representatives were manually reviewed; four appeared likely to be near-identical or adjacent frames. The supplied test membership is retained, but possible video-frame overlap means test results should be interpreted with provenance and split limitations in mind. See the [similarity review](reports/dataset_analysis/split_leakage/cross_split_similarity_summary.md) and [group-aware evaluation proposal](reports/dataset_analysis/split_leakage/leakage_safe_evaluation_proposal.md).

The local [dataset notes](data/README.md) record workspace `adem-ghalleb`, project `detect-underwater`, and CC BY 4.0. The [challenge brief's Roboflow link](https://universe.roboflow.com/fatmas-workspace-kgmv/detect-underwater-lfukb) identifies a different project. Confirm the canonical source URL and license before redistribution.

Additional dataset documentation: [analysis summary](reports/dataset_analysis/dataset_analysis_summary.md), [data report](report/sections/A_data.md), [analysis notebook](notebooks/01_dataset_analysis.ipynb), and [data handling notes](data/README.md).

## Model strategy and experimental variants

| Model path | Configuration | Purpose |
|---|---|---|
| Baseline | YOLO11s, unmodified, 640-pixel input | Establish a common detector reference. |
| AquaLens-Pro | YOLO26n, 640-pixel input | Test underwater correction and augmentation at high resolution. |
| AquaLens-Pico | Scaled YOLO26, 160-pixel internal input, full-integer INT8 target | Explore detection under MCU compute and memory limits. |
| Alternative family | D-FINE-S with DEIM recipe | Optional GPU-side architecture comparison. |

The intended AquaLens ablation uses A–E: **A**, reference detector; **B**, CLAHE; **C**, ScatterAug; **D**, AquaGain; **E**, ScatterAug + AquaGain. These controlled variants help identify whether any benefit comes from preprocessing, augmentation, the learned correction layer, or their combination. The Pico training script currently exposes A/C/D/E; the CLAHE B path is not wired into Pico training. D-FINE-S/DEIM remains an alternative described in project planning.

Pico sizing notes recommend 160 pixels because many annotated objects become very small at 96 or 128 pixels. The selected width and input size trade MACs and model size against object detail. At 160 pixels, the current width-0.0625 configuration is estimated at about 61 thousand parameters and 13 MMACs from its graph; these are model-structure estimates, not measured board speed or detector accuracy. The AquaGain Pico E graph currently exceeds the documented tensor-arena target, making memory optimization part of the research problem.

## Research and evaluation methodology

The planned comparison is designed to isolate model and preprocessing effects:

1. Train the unmodified baseline and each AquaLens variant on the same training split and input policy.
2. Fix random seeds and record model configuration, preprocessing, data version, and training parameters for each run.
3. Use validation data for model selection and report the held-out test set separately. Keep test labels out of training and tuning; qualify results where source-scene overlap is suspected.
4. Compare mAP at IoU thresholds, precision, recall, and per-class performance. Report seed-level results and mean with standard deviation rather than relying on a single run.
5. Inspect object-size and class-specific behavior, since aggregate metrics can hide failures on small objects or rare categories.
6. Evaluate representative ROV video frames for detection counts, confidence behavior, temporal stability, and agreement between model variants. Video consistency is complementary evidence, not a substitute for labeled test metrics.

For the embedded path, report accuracy alongside model size, operator coverage, tensor-arena use, latency percentiles (p50 and p95), FPS, power, energy per image, and temperature over sustained runs. FPS alone misses cold-start latency, tail behavior, memory feasibility, energy cost, and thermal throttling. Full-integer quantization should be evaluated against the corresponding floating-point model to expose accuracy loss as well as resource savings.

Recording seed-level results and reporting variation across runs make the comparison reproducible and show whether an apparent gain is consistent.

## Edge deployment and optimization

The target is an **ESP32-WROOM-32S** (240 MHz dual-core Xtensa LX6, 520 KB SRAM, 4 MB flash, no PSRAM). These limits shape Pico's model width, input resolution, activations, exported operators, and post-processing. A 640-pixel JPEG is the pipeline input, while the detector operates on a reduced internal image.

The designed deployment flow is JPEG reduced-scale decode → resize → `pixel − 128` INT8 input → TensorFlow Lite Micro inference → threshold and box decode on the MCU. The export produces separate distance and score tensors so box coordinates do not share a quantization scale with probabilities. A pre-padded 161×161 input layout is used by the reference export to reduce an explicit high-resolution padding tensor. The firmware design uses ESP-IDF, `esp-tflite-micro`, `esp_jpeg`, and LittleFS for benchmark images.

Two operating modes serve different evaluation needs:

- **BENCH:** run a fixed set of 60 test JPEGs from flash with Wi-Fi off, for repeatable device measurements.
- **HARNESS:** receive frames and commands over TCP/Wi-Fi for PC integration and demonstrations. Wi-Fi is a test harness; the ESP32 has no camera in the proposed setup.

The two modes keep benchmark conditions separate from communication overhead. The design also calls for fixed CPU settings, serial timing summaries, and external power and temperature logging so model cost can be compared in sustained operation. See [Pico sizing and export notes](experiments/pico_sizing.md) and [the ESP32 interface design](firmware/esp32/README.md).

## Getting started and reproducibility

### Dataset analysis

Install the analysis dependencies and point the scripts to a Roboflow export directory containing `data.yaml`:

```powershell
python -m pip install -r requirements-analysis.txt
$env:SMALLTRASH_DATASET = "<path-to-Roboflow-export>"
python scripts\audit_dataset.py --dataset $env:SMALLTRASH_DATASET
python scripts\analyze_distribution.py --dataset $env:SMALLTRASH_DATASET
python scripts\analyze_bboxes.py --dataset $env:SMALLTRASH_DATASET
python scripts\analyze_image_quality.py --dataset $env:SMALLTRASH_DATASET
python scripts\check_duplicates.py --dataset $env:SMALLTRASH_DATASET --perceptual
```

Create a separate detection-format copy from the polygon export with:

```powershell
python scripts\convert_segmentation_to_detection.py --dataset $env:SMALLTRASH_DATASET --output-dir data\processed\detection-copy --report reports\dataset_analysis\detection_conversion_copy.json --sample-dir reports\dataset_analysis\detection_conversion_samples_copy
```

The converter validates source annotations, class IDs, image-label pairs, and converted boxes. It refuses to overwrite a non-empty output directory. Dataset payloads are local and git-ignored; the repository does not include the Roboflow images or the prepared balanced dataset. The complete balanced-data build is not yet exposed as one clean-checkout command.

### Pico training and export

Install [requirements/B.txt](requirements/B.txt) in a compatible Python environment with `python -m pip install -r requirements/B.txt`. Pico training requires a prepared detection dataset YAML at the chosen input scale; export also requires the TensorFlow/onnx2tf stack noted in that requirements file.

```bash
python ai/pico/train_pico.py \
  --variant A \
  --seed 1 \
  --epochs 80 \
  --imgsz 160 \
  --width 0.0625 \
  --data /path/to/pico160/data.yaml \
  --out runs/pico-A-seed-1

python ai/pico/export_pico.py \
  --weights runs/pico-A-seed-1/weights/best.pt \
  --imgsz 160 \
  --calib-dir /path/to/pico160/calibration-images \
  --name pico-A-seed-1
```

The training command writes `results.json` with validation metrics. Variants C and E require a dataset prepared with ScatterAug; the script checks the `scatteraug` metadata when present. The export script inspects supported operators and writes the TFLite model and metadata under `artifacts/pico/`. These commands document the PC-side interfaces; a full-data SmallTrash-Net training run and ESP32 execution are not reported here. The PC protocol mock can be started with `python tools/mock_esp32_server.py --dummy`; in dummy mode it returns synthetic detections.

## Repository structure

```text
ai/
  aqualens/       AquaGain and ScatterAug components
  evaluation/     dataset EDA
  pico/           scaled YOLO26 configs, training, INT8 export and decoding
  preprocessing/  CLAHE and Pico JPEG preprocessing reference
  training/       train-only balancing utility
bench/            PC client for the ESP32 test-harness protocol
data/             class map, manifests and dataset handling notes
experiments/      dataset statistics, augmentation provenance and Pico sizing
firmware/esp32/   target hardware interface and toolchain design notes
notebooks/        dataset analysis workflow
report/sections/  dataset report material
reports/          dataset audit, conversion and split-similarity evidence
scripts/          audit, analysis, visualization and conversion tools
tests/            dataset, AquaLens, protocol and Pico graph checks
tools/            PC-side ESP32 protocol mock
```

## References and acknowledgments

- McGlamery, B. L. [“A Computer Model for Underwater Camera Systems.”](https://doi.org/10.1117/12.958279) *Proceedings of SPIE*, 1980.
- Jaffe, J. S. [“Computer Modeling and the Design of Optimal Underwater Imaging Systems.”](https://doi.org/10.1109/48.50695) *IEEE Journal of Oceanic Engineering*, 1990.
- [SmallTrash-Net challenge brief](Challenge_2_SmallTrash-Net_GREENATHON_1.0.pdf) and [AquaLens project plan, revision 3](AquaLens_Plan_GREENATHON_SmallTrash-Net.pdf).
- [Roboflow dataset page referenced by the challenge brief](https://universe.roboflow.com/fatmas-workspace-kgmv/detect-underwater-lfukb); see the dataset-source note above before redistribution.

## Implementation note

The repository includes dataset audit and conversion tools, AquaGain/ScatterAug/CLAHE/Pico preprocessing components, PC-side Pico configuration, training and INT8 export code, and a protocol mock. AquaLens-Pro training, multi-seed model results, the ROV video pipeline, ESP-IDF firmware, and target-board measurements remain planned integration work; the repository does not yet demonstrate the complete system end to end.
