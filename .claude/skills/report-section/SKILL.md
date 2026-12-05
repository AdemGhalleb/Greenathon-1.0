---
name: report-section
description: Write or update a section of the AquaLens 10-page report (French) or the pitch material from logged results - page budgets, required figures and tables, rubric wording, honesty rules about GPU vs ESP32 numbers, and reproducibility. Use when writing report/sections/*.md, assembling the PDF, or preparing pitch slides and the demo script.
---

# Report and pitch (everyone writes their sections; C assembles)

**Language:** French. **Length:** 10 pages max in total. Write continuously as results land, not at the end.

## Page budget (from the plan, P7)
| Page | Section file | Owner |
|---|---|---|
| 1 | `C_summary.md`: résumé, objectif, chiffres-clés (gain mAP Pro et Pico, FPS/W ESP32) | C (numbers from A, B) |
| 2 | `A_data.md`: stats avant/après équilibrage, split, prétraitement, `pico_preprocess` | A |
| 3 | `A_baseline.md`: famille, taille, hyperparamètres justifiés ; architecture Pro/Pico | A |
| 4–6 | `A_aqualens.md`: ScatterAug + AquaGain, état de l'art, ablation Pro + Pico, moyenne ± écart-type | A (+B for Pico) |
| 7 | `A_results.md`: test (mAP50-95, rappel), BePLi, vidéos réelles, multi-familles | A |
| 8 | `B_embedded.md`: carte exacte, format, réponse du jury 640, tableau P5, perte INT8 | B |
| 9 | `C_platform.md` + `C_agent.md` + `C_simulation.md` (condensed) | C |
| 10 | `C_limits.md`: limites, pistes, reproductibilité (versions, seeds, code) | C |

## Rules
- **Every number comes from a file:** `experiments/*.csv`, `results.db`, or the raw logs. Cite the run ids. Never type a metric from memory.
- **Statistics:** mean ± std over n seeds, with n stated. Mark 1-seed results as such.
- **Backends:** GPU latencies are labeled "GPU (PC)". Only ESP32 numbers are called "embarqué".
- **Declare external data:** BePLi v2 (CC BY-NC-SA 4.0, domain gap) and the real ROV videos (source + license).
- **Simulation:** relative results only, and say so.
- **Figures:** PNG in `experiments/figures/`, referenced by relative path, each with a one-line caption saying what to see.
- **Use the rubric's vocabulary** so the jury finds each item:
  - « baseline sans modification »
  - « tableau d'ablation »
  - « gain en mAP50-95 »
  - « mAP global non dégradé »
  - « rigueur statistique »
  - « précision conservée après quantification »
  - « FPS/W »
  - « J/image »
  - « throttling »
- **Originality paragraph:** AquaLens optimizes the detection loss directly, without paired reference images. It is MCU-sized, while enhancement networks have 1.9–7 M parameters. Cite USLN, PIC-UIE, FUnIE-GAN, Ucolor, PHISWID/π-SUB, Sea-thru, TFLM, MCUNet.

## Assembly (C)
`report/build.sh`: concatenate the sections in page order → PDF (pandoc if installed; otherwise HTML + headless Chrome `--print-to-pdf`, the same way the plan PDF is built). Check the page count is ≤ 10 before delivery.

## Pitch (5 min, 3 pts)
Follow the plan's ★★ demo table (7 steps with timings). Slides support the live demo, not the reverse. Keep a backup video of the tank demo and the sim mission. Rehearse 3 times, once with the real tank.
