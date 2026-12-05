# AquaLens — Team Task Board (GREENATHON 1.0 · SmallTrash-Net)

> Source of truth for **who does what**. The plan itself is `AquaLens_Plan_GREENATHON_SmallTrash-Net.pdf` (rev. 3).
>
> **What we are building:** an ML competition entry. We **benchmark** underwater litter detectors under identical conditions (P1–P4), add our contribution **AquaLens** with a full ablation (P3), and measure the best compact model **on our chosen board, the ESP32** (P5). An n8n agent automates the experiments (P6). The **Gazebo/PX4 BlueROV2 simulation** is the bonus that makes us stand out (+10).
> The ESP32 is the **benchmark target board** required by P5. It is not a product. Wi-Fi appears only as a **test harness** (see C3).
> Each member works with their own AI coding agent. The parts are split so that **nobody waits on anybody**:
> each part codes against the **frozen contracts** (§3) and uses **mocks** until the real thing arrives.

---

## 0. Coordination protocol (humans AND agents — read first)

Built from the coordination practices that recur across multi-agent coding guides. Sources are at the end of this file (§11).
Our setup: **3 humans, each on their own machine, each driving 1–2 coding agents**. There's no shared live agent runtime between machines, so **git + this file are the coordination bus**.

### 0.1 Ownership (avoid file conflicts entirely)
1. **Find your section.** Member A → §4, Member B → §5, Member C → §6. Work only on tasks with your prefix (`A-`, `B-`, `C-`).
2. **Ownership = folders (§2).** Only create or modify files inside your member's folders. Need something from another folder? Use the contract (§3) or its mock. Never "quickly fix" someone else's code. Open a request in §8 instead and keep going with the current version.
3. **Shared hotspots** are the only files touched by everyone. They follow special rules:

| File | Rule |
|---|---|
| `TEAM_TASKS.md` | Edit only **your own task lines**, plus append-only entries in §8 and §9. Never reword a task or its "Done when". Only the checkbox and the trailing status note change. |
| `progress/A.md` · `B.md` · `C.md` | One file per member. Nobody writes in someone else's file. |
| `versions.txt`, `seeds.txt` | **Append-only**, one line per entry, prefixed with your member letter: `B esp-idf v5.3.1`. |
| `requirements/A.txt` · `B.txt` · `C.txt` | One per member. **No shared requirements file.** |
| `.gitignore` | Owned by C. Others request additions in §8. |
| `.claude/skills/*` | Shared playbooks (see §2). Each skill has an owner. Others propose changes in §8. |
| `experiments/results.db` | Written only via `common/results.py` (it handles locking). It's git-ignored; the CSV mirror is append-only. |

### 0.2 Task states and claiming (avoid duplicated work)
4. **States:** `- [ ]` pending → `- [ ] … — 🔄 claimed <member>/<agent> <HH:MM>` in progress → `- [x] … — ✅ …` done. Two side states: `🟡 <what's missing>` partial, and `⛔ see §8` blocked.
5. **Claim before you code.** Mark the task 🔄, commit (`A-07: claim`) and **push immediately**. The push acts as the lock: if your rebase conflicts on that line, someone else claimed it first. Drop it and pick another. One agent holds **at most one** 🔄 task at a time.
6. **Eligible task** = the first unticked task in your section whose dependencies are ✅, **or** have a mock listed in §3. Never self-claim a task whose dependency is neither done nor mocked.
7. **Stale claims:** a 🔄 older than 2× its estimate, with no commit, may be reclaimed **by the same member** (another agent of theirs), with a note.

### 0.3 Definition of done (no "done" without evidence)
8. Tick `[x]` **only after you ran the "Done when" check yourself** and it passed. The note must contain **evidence**: the command you ran and the key output, a figure path or a metric, plus the commit hash. Example: ` — ✅ smoke: results.json written, mAP50-95=0.312 (a1b2c3d)`.
9. **Never make a check pass by weakening it.** Don't skip tests, don't hard-code outputs, don't edit the "Done when" text, don't mock something the check is supposed to exercise for real. If the check is impossible, mark 🟡/⛔ and explain.
10. **Contract tests:** each contract in §3 has a small test in `tests/contracts/`, owned by the **producer**. Producer code **and** its mock must pass it. Consumers run it before integrating (`pytest tests/contracts -k c3`).

### 0.4 Session routine for every agent (survive context loss and new sessions)
11. **Start of session:** `git pull --rebase` → read `CLAUDE.md`, this file's §0–§3 and your section → read your `progress/<member>.md` (last entries) → `git log --oneline -15` → run your **own smoke check** (listed at the top of your section) so you never build on broken ground → then claim (rule 5).
12. **End of task or session:** append to `progress/<member>.md` (format below), tick or update your task, commit, push. Before stopping, **always** leave the repo in a state where your smoke check passes.
```
## <YYYY-MM-DD HH:MM> <member>/<agent> — <task id>
Done: <what changed, files>
Evidence: <command → result>
Next: <the next concrete step>
Gotchas: <anything the next session/agent must know>
```

### 0.5 Handoffs (a handoff is a spec, not a "it's done")
13. When you deliver something another member consumes (all rows of §7), append an entry in **§9 Handoff log**. It must contain: **what** (artifact and path or commit/tag), **contract** it satisfies (C1–C6), **how to verify** (one command), **known limitations**, and **who** must act next. Then tell that human directly (chat or voice). An entry nobody reads is not a handoff.

### 0.6 Git
14. **Commit loop:** `git pull --rebase` → small commit whose message starts with the task id (`B-07: tensor arena sizing`) → `git push`. Commit at least every ~45 min of work. Never force-push. Never rewrite pushed history.
15. Members commit directly to `main`. This is safe **only because folders are disjoint**: rebases then never conflict on code. If **one member runs 2+ agents in parallel**, give each agent its own **git worktree and branch** (`git worktree add ../aq-B2 -b b/agent2`, or `claude --worktree`). That member merges their own branches into `main` once the smoke check passes.
16. Never commit datasets, weights larger than 50 MB, `.env*`, or tokens. Big files go in `artifacts/` (git-ignored) and the team Drive.
17. **`main` must always run.** Pushing something that breaks another member's smoke check → fix or revert within 15 min.

### 0.7 Integration (parts passing alone ≠ the system working)
18. C owns `tools/integration_smoke.py`: dataset → `Detector` (gpu, tflite, esp32-mock) → simulation replay → results DB → API. It runs at **J1 20:00, J2 02:00, J2 07:30** (C-20). A red result is announced in §8, and the owning member fixes it first, before any other task.
19. **Ports on the demo PC** (avoid clashes): FastAPI `8000`, n8n `5678`, ESP32 mock `3333` (localhost) and real boards `3333` (their own IPs), PX4 MAVLink UDP `14540`/`14550`, Gazebo default. Machine-specific settings go in a git-ignored `.env.local`.

### 0.8 Humans steer, agents execute
20. **Check-ins:** a 5-minute stand-up of the 3 humans at **J1 15:00, 17:00, 20:00, 23:00, J2 07:00, 09:00, 11:00**: what's ✅, what's ⛔, cut decisions (§7). Don't let an agent run unattended across several tasks. Review each task's diff before starting the next.
21. **An agent must stop and ask its human before:** changing a contract (§3), touching files outside its folders, deleting or overwriting artifacts or data, editing the frozen test split, tagging a freeze (`fw-final`, `final`), uploading a P4 submission (5 max!), or anything involving credentials.
22. **Time budget:** if a task exceeds its estimate by more than 50 %, stop, mark 🟡, write the gotcha in your progress file, and tell your human. They decide whether to continue or cut (§7).
23. **Task size:** a task should be self-contained with one clear deliverable (a script, a figure, an artifact). If you discover it's really 3 tasks, split it **below** the original line as `A-07a`, `A-07b`, inside your own section only.

---

## 1. Team

| Member | Name | Track | Main points carried |
|---|---|---|---|
| **A** | _fill in_ | Data + GPU models (AquaLens-Pro), real-video benchmark | P1, P2, P3, P4, +5 multi-architecture bonus |
| **B** | _fill in_ | ESP32: AquaLens-Pico, firmware, embedded benchmark | P5 (30 pts), tank demo for the pitch |
| **C** | _fill in_ | Platform: Detector interface, Gazebo/PX4 sim, n8n agent, dashboard, report/pitch | +10 simulation bonus, P6, P7 |

---

## 2. Folder ownership

| Path | Owner | Content |
|---|---|---|
| `data/` (git-ignored except `classes.yaml`, `manifest.sha256`, `README.md`) | A | Raw + balanced dataset, split |
| `ai/preprocessing/` | A | `pico_preprocess()`, CLAHE |
| `ai/aqualens/` | A | `aquagain.py`, `scatteraug.py` |
| `ai/training/`, `ai/evaluation/` | A | GPU training (baseline, Pro, ablation, D-FINE), COCO eval, P4 submissions |
| `real_world/` | A | Real-video frame extraction + benchmark |
| `ai/pico/` | B | Pico yaml, Pico training, INT8 export, `inspect_ops.py` |
| `firmware/esp32/` | B | ESP-IDF project: BENCH mode (official P5 measurement) + HARNESS mode (sim/demo test harness) |
| `bench/` | B | Serial bench, INA219/DS18B20 logging, P5 protocol |
| `tools/mock_esp32_server.py` | B | PC mock that speaks the ESP32 protocol (C3) |
| `common/` | C | Contract code: `Det`, `Detector`, results DB helper |
| `ai/detectors/` | C | `UltralyticsDetector`, `DFineDetector`, `TFLiteDetector`, `ESP32Detector` |
| `simulation/` | C | Gazebo worlds/models/scenarios, camera bridge, mission, MAVLink |
| `platform/` | C | FastAPI inference service + dashboard |
| `agent/` | C | n8n workflows (exported JSON) + canvas screenshot |
| `report/sections/A_*.md` · `B_*.md` · `C_*.md` | each member | Report sections, written as results come in |
| `report/` (assembly), `pitch/` | C | Final PDF, slides |
| `artifacts/` (git-ignored) | everyone, in their own subfolder: `artifacts/{pro,pico,sim,videos}` | Weights, .onnx, .tflite |
| `experiments/results.db` (git-ignored), `experiments/*.csv`, `experiments/figures/` | written by everyone via `common/results.py` | Shared results |
| `progress/A.md` · `progress/B.md` · `progress/C.md` | each member, own file only | Session logs (rule 12) |
| `.claude/skills/task-board`, `report-section` | C | Shared skills for everyone: board protocol, report writing |
| `.claude/skills/train-experiment`, `coco-submission` | A | Training/ablation and P4 submission playbooks (B also uses train-experiment) |
| `.claude/skills/esp32-deploy`, `p5-measure` | B | ESP32/TFLM deployment and P5 measurement playbooks |
| `.claude/skills/gazebo-sim`, `n8n-agent` | C | Simulation and P6 agent playbooks |
| `requirements/A.txt` · `B.txt` · `C.txt` | each member, own file only | Python dependencies per track |
| `tests/contracts/test_c1_*.py`, `test_c2_*.py` | A | Contract tests C1, C2 |
| `tests/contracts/test_c3_*.py` | B | Contract test C3 (runs against the mock **and** a real board) |
| `tests/contracts/test_c4_*.py`, `test_c5_*.py`, `test_c6_*.py`, `tools/integration_smoke.py` | C | Contract tests C4–C6, end-to-end integration check |

---

## 3. Frozen contracts (code against these, not against each other)

### C1 — Dataset & classes (A produces, B and C consume)
```
data/balanced/images/{train,val,test}/*.jpg     # 640x640, test = never seen, locked
data/balanced/labels/{train,val,test}/*.txt     # YOLO format: cls cx cy w h (normalized)
data/balanced/data.yaml                         # Ultralytics data file (paths + names)
data/balanced/test_coco.json                    # COCO ground truth for the test split
data/classes.yaml                               # {0: name0, 1: name1, ...} — single source of class ids
data/manifest.sha256                            # sha256 of every file in the split
data/bench_jpeg/*.jpg                           # 60 test JPEGs, 640x640, quality 85 → for the ESP32 bench (LittleFS)
```
**Mock until delivered:** the raw Roboflow export in YOLO format (`data/raw/`). The class ids must be identical.

### C2 — AquaLens building blocks (A produces, B consumes)
```python
# ai/aqualens/aquagain.py
class AquaGain(nn.Module):              # exactly the code in the plan, section ★ (c=3, r=4)
    def forward(self, x: Tensor) -> Tensor: ...   # (N,3,H,W) float in [0,1] → same shape

# ai/aqualens/scatteraug.py
def scatter_aug(img: np.ndarray, rng: np.random.Generator, p: float = 0.5) -> np.ndarray:
    """img: HxWx3 uint8 RGB → same shape/dtype. Jaffe–McGlamery haze; identity with prob 1-p."""

# ai/preprocessing/pico.py
def pico_preprocess(jpeg_bytes: bytes, size: int = 128) -> np.ndarray:
    """640x640 JPEG → DCT-domain 1/4 decode (PIL draft) → resize to size → HxWx3 uint8 RGB.
    MUST match the ESP32 firmware pipeline (B checks this in B-14)."""
```
**Mock until delivered:** `AquaGain` = copy the class from the plan PDF; `scatter_aug` = identity; `pico_preprocess` = `PIL.open → draft('RGB',(160,160)) → resize(size)`.

### C3 — ESP32 test-harness protocol (B produces, C consumes)
> **Why this exists:** the ESP32 has no camera. To evaluate the *real board* inside the simulation (hardware-in-the-loop) and in the pitch tank demo, the PC feeds it frames over TCP. **Wi-Fi stands in for the camera cable.** It is a test harness, not a deployment architecture. **The official P5 measurement does not use it:** BENCH mode reads images from the board's own flash with Wi-Fi off.

- TCP server on the ESP32, **port 3333**. The board joins the Wi-Fi network `AQUALENS` (the demo PC's hotspot) and prints its IP on the serial console.
- Every message: `1 byte type | 4 bytes payload length (big-endian uint32) | payload`.

| Type | Direction | Payload |
|---|---|---|
| `0x01` FRAME | PC → ESP32 | 640×640 JPEG bytes |
| `0x02` CMD | PC → ESP32 | JSON, e.g. `{"cmd":"set_model","model":"pico_A"}` · `{"cmd":"ping"}` · `{"cmd":"set_conf","value":0.25}` |
| `0x81` RESULT | ESP32 → PC | JSON `{"model":"pico_E","dets":[{"box":[x1,y1,x2,y2],"score":0.81,"cls":2}],"lat_ms":143.2,"invoke_ms":121.7,"heap_free":61234}` — boxes in **640×640 pixel coordinates** |
| `0x82` ACK | ESP32 → PC | JSON `{"ok":true,"model":"pico_A"}` or `{"ok":false,"err":"..."}` |

- One request in flight at a time: the PC waits for RESULT before sending the next FRAME.
- `tools/mock_esp32_server.py --model artifacts/pico/FINAL_pico_E.tflite --port 3333` implements the same protocol on the PC (TFLite interpreter + `pico_preprocess`).

**Serial BENCH output** (one line per image, then a summary):
```
BENCH,<img_name>,<lat_ms>,<invoke_ms>,<n_dets>,<heap_free>,<arena_used>
BENCH_SUMMARY,<n>,<p50_ms>,<p95_ms>,<fps>,<arena_used>,<model_bytes>
```

### C4 — Training CLI & results (everyone)
- Every training script accepts `--variant {A,B,C,D,E} --seed N --epochs E --out <dir>` and writes `<dir>/results.json`:
```json
{"run_id":"PE-s1","model":"pico","variant":"E","seed":1,"imgsz":128,"width":0.0625,
 "mAP50":0.0,"mAP50_95":0.0,"recall":0.0,"precision":0.0,"mAP50_95_int8":null,
 "params":0,"macs":0,"train_time_min":0,"weights":"artifacts/pico/PE-s1.pt"}
```
`model` ∈ `baseline | pro | pico | dfine | <other family>`. Fields that don't apply are `null`.
- Anyone can log a run: `from common.results import log_run; log_run(results_dict)` → appends to `experiments/results.db` (SQLite) **and** `experiments/runs.csv`.
- Hardware measurements (B) use `common.results.log_hw(run_id, lat_p50_ms, lat_p95_ms, fps, arena_kb, flash_kb, power_w, mj_per_img, temp_max_c)`.
- **Mock until C-01 is done:** write `results.json` only; it gets imported later with `python -m common.results import <dir>`.

### C5 — Detector interface (C produces, everyone may use)
```python
# common/detector.py
@dataclass
class Det:
    box: tuple[float, float, float, float]   # x1,y1,x2,y2 in 640x640 pixels
    score: float
    cls: int

class Detector(Protocol):
    name: str          # e.g. "yolo26n_aqualens_E_s1", "pico_E_esp32"
    backend: str       # "gpu" | "pc_tflite" | "esp32"
    params: int | None
    macs: int | None
    def predict(self, jpeg_640: bytes) -> tuple[list[Det], float]: ...   # (detections, latency_ms)

def get_detector(spec: str) -> Detector:
    """spec examples: 'ultralytics:artifacts/pro/E-s1.pt' · 'tflite:artifacts/pico/FINAL_pico_E.tflite'
    · 'esp32:192.168.137.50:3333' · 'dfine:artifacts/dfine/best.pth'"""
```

### C6 — Frozen artifact names (handoff points)
| Artifact | Producer | Consumers | Deadline |
|---|---|---|---|
| `artifacts/pico/FINAL_pico_A.tflite`, `FINAL_pico_E.tflite` + `firmware/esp32` tag `fw-final` | B | C (sim, dashboard) | **J2 07:00** |
| `artifacts/pro/FINAL_pro_E_s{1..3}.pt` + `.onnx` | A | C (dashboard), deliverables | J2 01:00 |
| `artifacts/dfine/FINAL_dfine_s1.pth` + `.onnx` | A | C (comparison tab) | J2 07:00 |
| `submissions/<Team>_predictions.json` | A | jury | J1 17:00, final J2 12:00 |

---

## 4. Member A — Data + GPU models + real videos

Owns: `data/`, `ai/preprocessing/`, `ai/aqualens/`, `ai/training/`, `ai/evaluation/`, `real_world/`, `report/sections/A_*.md`, `progress/A.md`, `requirements/A.txt`, `tests/contracts/test_c1_*`, `test_c2_*`

**Skills to use:** `task-board` (always), `train-experiment`, `coco-submission`, `report-section`.

**A smoke check** (run at every session start, rule 11): `pytest tests/contracts -k "c1 or c2" -q` passes, and `python ai/training/train.py --model baseline --variant A --seed 0 --epochs 1 --out runs/smoke` writes `runs/smoke/results.json` (from A-07 on).

- [ ] **A-00** Setup: `requirements/A.txt`, GPU environment (local/Colab/Kaggle with checkpoints on Drive), `progress/A.md` with a first entry, contract test stubs `tests/contracts/test_c1_dataset.py` (layout, class ids, sha256) and `test_c2_aqualens.py` (shapes/dtypes of `AquaGain`, `scatter_aug`, `pico_preprocess`). — *Done when:* tests run (they may skip until the data exists). *(20 min)*

### Phase 1 — Data (J1 13:00 → 14:30)
- [ ] **A-01** Download the Roboflow "detect underwater" export (YOLO format) into `data/raw/`, write `data/classes.yaml`. — *Done when:* `classes.yaml` committed and matches the Roboflow class list. *(15 min)*
- [ ] **A-02** EDA script `ai/evaluation/eda.py`: image count, per-class counts, box-size histogram **at 640, 160, 128 and 96 px**, a few sample images. Save figures to `experiments/figures/eda_*.png`. — *Done when:* figures exist and the median box size at 128 px is written in `report/sections/A_data.md` (B needs it for B-08). *(30 min)* — ✅ python ai/evaluation/eda.py → 5,323 images, 15,286 boxes; independent polygon check 0 discrepancies (1ee9f8d)
- [ ] **A-03** Stratified split (per class): train/val/test ≈ 75/12.5/12.5; test locked in `data/balanced/images/test`; `manifest.sha256`. — *Done when:* contract C1 layout exists and `sha256sum -c data/manifest.sha256` passes. *(20 min)* — ✅ C1 layout/manifest verified; 3,726/1,065/532 split counts, 15,286 labels valid (A-03)
- [ ] **A-04** Balancing: oversample rare classes + targeted augmentation (class-aware mosaic / copy-paste) on **train only**; before/after per-class table and bar chart. — *Done when:* `data/balanced/data.yaml` trains in Ultralytics and the before/after figure is in `experiments/figures/`. *(30 min)* — 🟡 balancing/provenance verified; Ultralytics unavailable, training load check unverified
- [ ] **A-05** `data/balanced/test_coco.json` + `data/bench_jpeg/` (60 test images, 640×640, JPEG quality 85). — *Done when:* pycocotools loads the json; 60 files exist. *(10 min)* — 🟡 60 JPEGs and stdlib COCO checks pass; pycocotools unavailable
- [ ] **A-06** `ai/preprocessing/pico.py::pico_preprocess` per C2 + `ai/preprocessing/clahe.py` (Gray-World + CLAHE on the L channel, variant B). — *Done when:* a unit test shows `pico_preprocess` returns (128,128,3) uint8. **Notify B.** *(20 min)*

### Phase 2 — Baseline + first submission (J1 14:30 → 17:00)
- [ ] **A-07** `ai/training/train.py` (Ultralytics) honoring C4: `--model {baseline,pro} --variant --seed --epochs --imgsz 640`. Fixed seeds (torch, numpy, random, dataloader shuffle), checkpoint every 10 epochs, `--resume`. — *Done when:* a 1-epoch smoke run writes a valid `results.json`. *(30 min)*
- [ ] **A-08** **P2 baseline:** YOLO11s, no modification, 640, COCO-pretrained. Log hyperparameters + justification in `report/sections/A_baseline.md`. — *Done when:* val mAP50-95 logged via C4. *(train in background)*
- [ ] **A-09** `ai/evaluation/predict_coco.py` → `submissions/<Team>_predictions.json` on the test split + local mAP50-95/recall check against `test_coco.json`. **Submission #1 (J1 17:00).** — *Done when:* file is uploaded to the team Drive (submission count 1/5 noted here). *(30 min)*

### Phase 3 — AquaLens-Pro (J1 17:00 → J2 01:00)
- [ ] **A-10** `ai/aqualens/scatteraug.py` per C2 (β_R > β_G > β_B ranges, veiling light B_c, Perlin/gradient depth map, p=0.5, seeded rng) + visual grid of 16 augmented samples in `experiments/figures/scatteraug.png`. **Notify B.** — *Done when:* the grid looks plausible and the function is deterministic for a fixed rng. *(1–1.5 h)*
- [ ] **A-11** `ai/aqualens/aquagain.py` per C2 + insert it before the YOLO26n stem (custom yaml or a wrapper) + check that **ONNX export works with standard ops only**. **Notify B.** — *Done when:* `yolo export format=onnx` succeeds and onnxruntime gives the same output as torch (atol 1e-3). *(1.5–2 h)*
- [ ] **A-12** Ablation, YOLO26n 640, variants **A, B (CLAHE), C (ScatterAug), D (AquaGain), E (both)** × seeds 1–3 (E: up to 5 if GPU allows). If time is short, reduce epochs, not seeds. — *Done when:* 15+ runs logged via C4. *(background, overnight)*
- [ ] **A-13** `ai/evaluation/ablation_table.py`: mean ± std of mAP50, mAP50-95, recall per variant + per-class check that no class drops by more than 1 pt vs A → `experiments/ablation_pro.md` + figure. — *Done when:* table generated from `results.db`/CSV, not by hand. *(45 min)*
- [ ] **A-14** Freeze `FINAL_pro_E_s{1..3}.pt` + `.onnx` (C6) and make **submission #2** with the best E. — *Done when:* artifacts in the Drive, submission count updated. *(20 min)*

### Phase 4 — Bonus, generalization, real videos (J1 23:00 → J2 11:00)
- [ ] **A-15** D-FINE-S + DEIM recipe (official repo), same split, 640, 1 seed minimum, in the background → `FINAL_dfine_s1.pth` + `.onnx`, logged via C4 with `model:"dfine"`. — *Done when:* val/test mAP logged. *(background)*
- [ ] **A-16** Multi-architecture table: YOLO11s vs YOLO26n(+E) vs D-FINE-S+DEIM (+ tier-3 families only if a GPU is idle, labeled "1 seed") → `experiments/multiarch.md`. — *Done when:* generated from results, same split and same eval script. *(30 min)*
- [ ] **A-17** BePLi v2 cross-domain test on a subset (class mapping documented, license declared) → recall/mAP in `report/sections/A_generalization.md`. — *Done when:* number + caveats written. *(1 h, cut if late)*
- [ ] **A-18** `real_world/`: 3–5 public ROV videos (URL + license in `real_world/SOURCES.md`), `extract_frames.py` (1 fps, 640×640, JPEG q85) → `real_world/frames/<video>/`. — *Done when:* frames extracted. *(45 min)*
- [ ] **A-19** `real_world/benchmark.py`: run every detector spec given on the CLI (uses C5 `get_detector`; until C-03 is done, use Ultralytics directly) over the frames → per-video detection count, mean confidence, temporal stability, agreement between models → `experiments/real_video.md` + logged frame results. — *Done when:* table for Pro A vs Pro E vs Pico A vs Pico E (Pico through `tflite:` spec). *(1 h)*
- [ ] **A-20** *(optional)* Annotate ~100 real-video frames in Roboflow → real-video mAP. *(45 min, cut first)*
- [ ] **A-21** **Final submission (J2 12:00):** WBF fusion of the E seeds (`ensemble_boxes`) → `submissions/<Team>_predictions.json`. — *Done when:* uploaded, count ≤ 5. *(30 min)*
- [ ] **A-22** Report sections `A_data.md`, `A_baseline.md`, `A_aqualens.md` (method + ablation + statistics + state of the art), `A_results.md` (test, BePLi, real videos, multi-arch). — *Done when:* each section is ≤ its page budget (plan P7 table). *(write continuously)*

---

## 5. Member B — ESP32 (AquaLens-Pico, firmware, measurements)

Owns: `ai/pico/`, `firmware/esp32/`, `bench/`, `tools/mock_esp32_server.py`, `report/sections/B_*.md`, `progress/B.md`, `requirements/B.txt`, `tests/contracts/test_c3_*`

**Skills to use:** `task-board` (always), `esp32-deploy`, `p5-measure`, `train-experiment` (Pico training), `report-section`.

**B smoke check** (run at every session start, rule 11): `idf.py build` succeeds in `firmware/esp32`; `pytest tests/contracts -k c3 -q` passes against the mock (from B-12 on) and, with a board plugged in, `ESP32_HOST=<ip> pytest tests/contracts -k c3` passes (from B-11 on).

- [x] **B-00** Setup: `requirements/B.txt`, `progress/B.md` with a first entry, contract test `tests/contracts/test_c3_protocol.py` (FRAME → RESULT with valid JSON and boxes inside 640×640; CMD set_model → ACK; ping), parameterized by `ESP32_HOST` (default = mock on localhost). — *Done when:* the test exists and skips cleanly when no server is reachable. *(20 min)* — ✅ `pytest tests/contracts -q` → 6 passed (mock); `ESP32_HOST=127.0.0.1 ESP32_PORT=9 pytest tests/contracts` → 6 skipped (1a099be)

### Phase 1 — Toolchain & hardware de-risking (J1 13:00 → 14:30)
- [ ] **B-01** Install ESP-IDF v5.x; build + flash the `esp-tflite-micro` **person_detection** example; record its latency (our MAC/s yardstick). Confirm **no PSRAM** in the boot log; note the CPU frequency. Append versions to `versions.txt`. — *Done when:* example runs on the board; numbers written in `report/sections/B_embedded.md`. *(1 h)*
- [ ] **B-02** **Ask the jury** the 640×640 question (plan section "!!"). Record the written answer (screenshot/photo) in `report/sections/B_embedded.md`. — *Done when:* answer recorded. *(10 min)*
- [ ] **B-03** Check all 3 boards + USB data cables + CP210x/CH340 driver; label boards #1 (base), #2 (AquaLens), #3 (sim/spare). — *Done when:* all 3 flash and print over serial. *(15 min)*

### Phase 2 — First Pico on the board (J1 14:30 → 17:00) — **critical milestone**
- [ ] **B-04** `ai/pico/yolo26-pico.yaml` (YOLO26 scaled: width 0.0625, depth 0.33) + `ai/pico/train_pico.py` honoring C4 (`--variant A|E --seed --imgsz 128 --width`). Training images go through `pico_preprocess` (C2 mock until A-06). — *Done when:* a 5-epoch run on `data/raw` (mock) writes `results.json`. *(45 min)* — 🟡 script done, 1–3-epoch runs on coco8 write `results.json` (variants A, E); waits for `data/raw` on this machine (bb04ec4)
- [ ] **B-05** `ai/pico/export_pico.py`: Ultralytics → full-integer INT8 TFLite (200 calibration images via `pico_preprocess`, including very turbid ones) + `inspect_ops.py` (lists ops, fails if an op is not in the TFLM resolver list). Cut the graph before any TOPK/NMS-like post-processing; drop C2PSA from the yaml if it brings unsupported ops. — *Done when:* `inspect_ops.py` passes on the exported model. *(45 min)* — 🟡 pipeline done: untrained model → `PASS all ops supported by TFLM`, 139 KB, arena ≥ 126 KB, `verify_export.py` 0.5 px; waits for the 200 `pico_preprocess` calibration images (data). Interface changes: see `experiments/pico_sizing.md` §4 (154f403)
- [ ] **B-06** `firmware/esp32` minimal: model as a C array in flash (`xxd -i`, `alignas(16)`), static tensor arena, `MicroMutableOpResolver` with exactly the ops from `inspect_ops.py`, one Invoke on a constant input, print `invoke_ms` and `arena_used_bytes()`. CPU fixed at 240 MHz, dynamic power management off. — *Done when:* **Pico runs on the board (J1 17:00)**, numbers written down. *(1 h)*

### Phase 3 — Full pipeline + sizing (J1 17:00 → J2 01:00)
- [ ] **B-07** Firmware input pipeline: JPEG 640 → `esp_jpeg`/TJpgDec decode at 1/4 scale → on-the-fly resize to model size + int8 quantization (input scale/zero-point) → Invoke → threshold over the raw head outputs → boxes rescaled to 640×640. — *Done when:* boxes for one test image look right. *(1.5 h)*
- [ ] **B-08** Choose the internal resolution from A-02 (median box size) and run the **sizing grid** {96,128,160} × width {0.0625, 0.125}: train briefly, export, flash, measure p95 → `experiments/pico_sizing.md`. Pick the point: first p95 < 300 ms, then max mAP. — *Done when:* choice recorded with numbers. *(1.5 h; C-08 can automate it later)*
- [ ] **B-09** **BENCH mode:** 60 JPEGs from `data/bench_jpeg/` in a LittleFS partition, Wi-Fi off, 5 passes, serial output per C3. Partition table: both models + LittleFS fit in 4 MB. — *Done when:* `BENCH_SUMMARY` printed. *(1 h)*
- [ ] **B-10** `bench/bench_serial.py`: reads the serial port, computes p50/p95/FPS, stores the CSV, calls `log_hw` (C4; mock = write CSV). — *Done when:* one command gives the full timing summary. *(30 min)*
- [ ] **B-11** **HARNESS mode** (sim + pitch demo only, not used for P5): Wi-Fi STA on `AQUALENS`, TCP server per C3 (FRAME, CMD set_model/ping/set_conf, RESULT, ACK), **pico_A and pico_E both in flash** with model switch via CMD; LED GPIO2/GPIO26 + buzzer GPIO25 when a detection is above the threshold. Check memory with Wi-Fi on (arena + Wi-Fi must fit). — *Done when:* a Python client sends frames and gets RESULT JSON; switching models works without reflashing. *(2 h)*
- [ ] **B-12** `tools/mock_esp32_server.py`: same protocol C3 on the PC with the TFLite interpreter + `pico_preprocess`. **Deliver early (before B-11 if possible)** so that C can integrate without hardware. — *Done when:* C's `ESP32Detector` works against the mock. *(45 min)* — 🟡 mock delivered (`--dummy` or `--model NAME=x.tflite`), C3 tests pass against it; waits for C's `ESP32Detector` (1a099be)

### Phase 4 — Pico ablation, quantization, measurement protocol (J1 23:00 → J2 09:00)
- [ ] **B-13** Pico ablation with the real AquaLens blocks (A-10, A-11): **Pico-A and Pico-E × seeds 1–3** (+ Pico-C/D if time) at the chosen size; log FP32 and INT8 mAP (TFLite interpreter on the test split) via C4. QAT (5–10 epochs) if Pico-E loses more than ~1 pt more than Pico-A in INT8. — *Done when:* table `experiments/ablation_pico.md` with mean ± std. *(background)*
- [ ] **B-14** **Board vs PC agreement:** 20 images, compare int8 outputs from the board and from the PC interpreter (≤ 1–2 LSB) + compare the board's decoded/resized input with `pico_preprocess` (mean abs diff). — *Done when:* numbers in `B_embedded.md`. *(45 min)*
- [ ] **B-15** Power + temperature rig: USB power meter (UM25C/FNB58) inline as the official source; INA219 cross-check (read by board #3 or another MCU) logged to CSV; DS18B20 on GPIO4 + 4.7 kΩ glued to the module can; measure idle power too. `bench/power_log.py` merges everything by timestamp. — *Done when:* one run gives W, J/image, FPS/W, net inference power, temp curve. *(1.5 h)*
- [ ] **B-16** 15-minute continuous run: FPS(t) + temperature(t) figure (shows no throttling). — *Done when:* `experiments/figures/thermal.png`. *(20 min + 15 min run)*
- [ ] **B-17** Complexity: MACs + params of the exported Pico graph; model size (KB), arena size, `idf.py size` summary. — *Done when:* in `B_embedded.md`. *(20 min)*
- [ ] **B-18** **FREEZE (J2 07:00):** `FINAL_pico_A.tflite`, `FINAL_pico_E.tflite`, firmware tag `fw-final`; flash board #1 = base, #2 = AquaLens, #3 = AquaLens (sim). **Notify C.** — *Done when:* tag pushed, artifacts on the Drive. *(20 min)*
- [ ] **B-19** **Dry run of the official 15-min slot (J2 08:30)** with the full rig and a written checklist `bench/JURY_CHECKLIST.md`. — *Done when:* full sequence ran within 15 min. *(30 min)*
- [ ] **B-20** **Official measurement slot (J2 09:00–12:00)** with the jury; store raw logs in `experiments/p5_official/`. — *Done when:* all P5 numbers recorded. 
- [ ] **B-21** Report section `B_embedded.md`: board (exact model, memory, format), pipeline, the jury's 640 answer, FPS/latency/RAM/energy/temperature/INT8 loss/complexity tables, tiling fallback if used. *(write continuously)*
- [ ] **B-22** Tank demo for the pitch (frames fed by the harness): tank, litter replicas, milk/clay/dye, webcam, boards #1/#2 with LEDs/buzzers; rehearse once with C's dashboard. *(45 min)*

---

## 6. Member C — Platform, simulation, agent, dashboard, report

Owns: `common/`, `ai/detectors/`, `simulation/`, `platform/`, `agent/`, `report/` (assembly), `pitch/`, `report/sections/C_*.md`, `progress/C.md`, `requirements/C.txt`, `.gitignore`, `tests/contracts/test_c4_*`, `test_c5_*`, `test_c6_*`, `tools/integration_smoke.py`

**Skills to use:** `task-board` (always), `gazebo-sim`, `n8n-agent`, `report-section`.

**C smoke check** (run at every session start, rule 11): `pytest tests/contracts -k "c4 or c5 or c6" -q` passes; `python -m ai.detectors.selftest ultralytics:yolo26n.pt data/bench_jpeg/<any>.jpg` prints detections (from C-03 on); the simulation launches with the README command (from C-04 on).

- [ ] **C-00** Setup **(do it first, 13:00)**: repo skeleton with every folder from §2 (plus a `.gitkeep`), `.gitignore` (`data/*` except the listed files, `artifacts/`, `runs/`, `*.db`, `.env*`, `__pycache__`), `progress/{A,B,C}.md` with headers, `tests/contracts/` with `conftest.py`, `versions.txt` and `seeds.txt` headers. Push, then tell A and B to pull. — *Done when:* A and B have pulled the skeleton. *(20 min)*

### Phase 1 — Contracts first (J1 13:00 → 14:00) — unblocks everyone
- [ ] **C-01** `common/results.py` (C4): `log_run`, `log_hw`, `import <dir>`; SQLite tables `runs`, `hw`, `frames` + CSV mirror; `.gitignore` for `data/`, `artifacts/`, `*.db`, `runs/`. — *Done when:* `python -m common.results import` works on a sample results.json. **Notify A and B.** *(30 min)*
- [ ] **C-02** `common/detector.py` (C5): `Det`, `Detector`, `get_detector()`. — *Done when:* importable, with type hints. *(15 min)*
- [ ] **C-03** `ai/detectors/`: `UltralyticsDetector` (works with any COCO-pretrained YOLO right away), `TFLiteDetector` (uses `pico_preprocess`, C2 mock until A-06), `ESP32Detector` (C3 client, tested against B's mock, B-12), `DFineDetector` (stub until A-15). Every detector reports latency and backend. — *Done when:* `python -m ai.detectors.selftest <spec> <jpeg>` prints detections for ultralytics + tflite + esp32 (mock). *(1.5 h)*

### Phase 2 — Simulation (J1 14:00 → J2 07:00)
- [ ] **C-04** Bring up the existing PX4 SITL + Gazebo Harmonic + BlueROV2 Heavy environment from a clean checkout; document the launch in `simulation/README.md` (one command). — *Done when:* a teammate can launch it from the README. *(45 min)*
- [ ] **C-05** Forward RGB camera on the BlueROV2 (640×640, ~10 Hz) + `boundingbox_camera` aligned with it (fallback: project known 3D debris poses) + `simulation/bridge/camera_tap.py` that grabs frames via Gazebo Transport Python bindings. — *Done when:* frames are saved to disk with matching GT boxes. *(1.5 h)*
- [ ] **C-06** Debris: 4–6 simple meshes (bottle, bag, net, can…) textured from dataset crops, placed on the Portuguese Ledge seabed; `simulation/scenarios/*.yaml` (fog density, light, debris count/seed, ROV speed). — *Done when:* 3 scenarios load reproducibly. *(1.5 h)*
- [ ] **C-07** **Palier 1 (guaranteed +10):** `simulation/replay_mission.py`: test images or a video replayed as a lawnmower survey with a simple kinematic model; uses any `Detector` spec → mission CSV + annotated video + 2D coverage/detection map. — *Done when:* outputs exist using `tflite:` (and later `esp32:`). *(2 h, do it before C-09)*
- [ ] **C-08** `simulation/bridge/mission.py` **Palier 2:** camera_tap → latest frame only → JPEG 640 → `Detector` (spec `esp32:<ip>:3333`, mock until B-11) → state machine SEARCH→DETECT→MARK → MAVLink to PX4 (MAVSDK-Python or pymavlink, offboard): lawnmower setpoints, slow/hover on DETECT, log NED position on MARK. ROV speed ≈ 0.2–0.3 m/s. — *Done when:* a full mission runs end-to-end with the mock, then with board #3. *(3 h)*
- [ ] **C-09** **Turbidity sweep:** 6 fog levels × same route × {pico_A, pico_E} via `set_model` → recall per level using the GT boxes → `experiments/figures/recall_vs_turbidity.png`. — *Done when:* curve generated from logged results. *(1 h + run time)*

### Phase 3 — Agent P6 (J1 17:00 → J2 03:00)
- [ ] **C-10** `agent/runner.py` (N-LOOP, the degraded version that already scores): loop over a JSON grid → call A's/B's training CLIs (C4) → export → (Pico) flash + `bench/bench_serial.py` → `log_run`/`log_hw`. — *Done when:* runs a 2-point grid unattended. *(1.5 h)*
- [ ] **C-11** n8n workflow (plan P6 nodes 1–10): Webhook/Manual trigger → Set grid → Split in Batches → Execute Command (train / export / flash+bench, serialized for the board) → append → Code node for the Pareto front → `agent/plot_pareto.py` → notification. Export the JSON to `agent/workflows/` + canvas screenshot `agent/workflow.png`. — *Done when:* one campaign runs from n8n and produces `experiments/figures/pareto.png`. *(2 h)*
- [ ] **C-12** Second workflow "robustness" that launches C-09. *(30 min, optional)*

### Phase 4 — Inference service + dashboard (J2 07:00 → 11:00) — build only after C-07 + C-10 are ticked
- [ ] **C-13** `platform/api/`: FastAPI service: `POST /select_model {spec}`, `POST /infer` (jpeg → dets), `GET /runs`, `POST /campaign` (→ n8n webhook), WebSocket `/ws` pushing `{frame_jpeg_b64, dets, lat_ms, backend, model, telemetry, mission_state, power_w}`. MAVLink telemetry via pymavlink. — *Done when:* the WebSocket streams the sim camera with detections. *(1.5 h)*
- [ ] **C-14** `platform/dashboard/index.html` (single page + Chart.js). Build order: **tab 2 Detection** → tab 1 Live ROV → tab 3 Comparison (runs, ablations, Pareto, robustness curve) → tab 4 Experiments. Every latency shows its backend label. Whatever is not ready at 11:00 is removed. — *Done when:* tab 2 works with board #2 + webcam. *(2 h)*
- [ ] **C-15** Pico A ↔ E toggle button (CMD `set_model`) + live tank view: two streams side by side (boards #1 and #2). — *Done when:* rehearsed with B (B-22). *(45 min)*

### Phase 5 — Report & pitch (continuous, final J2 11:00 → 16:00)
- [ ] **C-16** `report/` skeleton (10 pages, plan P7 table) + `report/build.sh` that assembles `report/sections/*.md` → PDF. — *Done when:* builds with placeholder sections. *(30 min, J1)*
- [ ] **C-17** Sections `C_platform.md` (interface, architecture), `C_agent.md` (workflow + Pareto), `C_simulation.md` (Gazebo/PX4, HIL, turbidity curve, sim-to-real caveats). *(write continuously)*
- [ ] **C-18** **Deliverables archive (J2 12:00):** models .pt/.onnx/.tflite, code, `versions.txt`, `seeds.txt`, 10-page report PDF, workflow diagram, seed results on the test set, Pareto curve → one zip on the Drive. — *Done when:* checklist below fully ticked.
- [ ] **C-20** `tools/integration_smoke.py` (rule 18): loads 3 test images (C1) → runs `ultralytics:` and `tflite:` detectors plus `esp32:` against the mock (C5, C3) → 20-frame `replay_mission` (C-07) → `log_run` into a temporary DB (C4) → `GET /runs` on the API if it's up (C-13). Prints one PASS/FAIL line per stage. Run it at **J1 20:00, J2 02:00, J2 07:30** and record the results in §9. — *Done when:* it runs end-to-end with mocks and every stage passes or is reported as skipped. *(1 h, first version by J1 20:00)*
- [ ] **C-19** Pitch: slides + 5-minute demo script (plan ★★ table), 3 timed rehearsals incl. 1 with the live tank; backup video recorded the night before. *(J2 12:00 → 13:00 + rehearsals)*

---

## 7. Sync points & cut order

| When | Handoff | From → To |
|---|---|---|
| J1 13:20 | Repo skeleton, `.gitignore`, progress files (C-00) | C → A, B |
| J1 14:00 | `common/` contracts (C-01, C-02) | C → A, B |
| J1 14:30 | Split + `pico_preprocess` + box sizes (A-03…A-06) | A → B |
| J1 17:00 | **Pico runs on the ESP32** (B-06) · submission #1 (A-09) | B, A |
| J1 ~18:00 | ESP32 mock server (B-12) | B → C |
| J1 ~20:00 | `scatter_aug` + `AquaGain` (A-10, A-11) | A → B |
| J2 01:00 | Frozen Pro models (A-14) | A → C |
| J1 20:00 · J2 02:00 · J2 07:30 | Integration smoke runs (C-20), results logged in §9 | C → all |
| J2 07:00 | **Frozen Pico + firmware `fw-final`** (B-18) | B → C |
| J2 08:30 | Dry run of the measurement slot | B (+A, C support) |
| J2 12:00 | Final submission (A-21) + deliverables (C-18) | A, C |

**Cut order if time runs out (cut from the bottom first):**
protect P1·P2·P4·P5·P7 → P3 Pro ablation → Pico A vs E → sim palier 1 → n8n agent → sim palier 2 → multi-arch bonus → full dashboard → annotated real videos → tier-3 families.

---

## 8. Blockers / contract change requests

> Format: `- [ ] <date time> <member> → <member>: <problem> — proposed fix` → tick when resolved.

- [ ] 2026-12-05 20:30 B → A (C1): frames are 16:9; letterboxing to 640×640 wastes 44 % of the pixels. At 160 px, 53 % of boxes are < 8 px with letterbox vs 44 % with a plain resize (`experiments/pico_sizing.md` §1) — proposed fix: build the 640×640 images with a **plain resize (no aspect ratio)** for every model and the bench JPEGs.
- [ ] 2026-12-05 20:30 B → A (C2): Pico variant E does not fit: AquaGain at 160×160×3 needs an arena ≥ 225 KB (variant A: 126 KB, ceiling 150 KB) — proposed fix to decide together: gain/bias computed in C on the board in place in the input buffer, and/or `x + 0.1·dwconv(x)` folded into one conv (exact), or AquaGain on a half-resolution input (`pico_sizing.md` §4.5).
- [ ] 2026-12-05 20:30 B → all: the Pico deviates from stock YOLO26 for the board: **ReLU instead of SiLU** (−175 ops, arena 150 → 126 KB), raw two-tensor output, 161×161 pre-padded input. Pico default input = **160** (not 128: > 50 % of boxes under 8 px) — C2 mock `pico_preprocess` default size should be 160. Ask the jury with B-02 whether "YOLO26 with ReLU" still counts as a listed network; fallback `--act "nn.SiLU()"` (arena 150 KB).

---

## 9. Handoff log (append-only, rule 13) + integration runs

> Format:
> `- <HH:MM> <FROM> → <TO> · <what> (path / tag / commit) · contract <C?> · verify: <command> · limits: <known issues> · next: <who does what>`
> Integration runs: `- <HH:MM> integration_smoke: <PASS/FAIL per stage> · owner of each FAIL notified`

- _(empty)_

---

## 10. Final deliverables checklist (C ticks; owners provide)

- [ ] `submissions/<Team>_predictions.json` (final, ≤ 5 submissions used) — A
- [ ] Models: Pro `.pt` + `.onnx`, Pico `.pt` + `.onnx` + `.tflite`, D-FINE `.pth` + `.onnx` — A, B
- [ ] Code (this repo, tagged `final`) + firmware tag `fw-final` — all
- [ ] `versions.txt` + `seeds.txt` — all
- [ ] Results of the 3–5 seeds on the test set (`experiments/runs.csv`) — A, B
- [ ] Precision–latency–energy curve (`experiments/figures/pareto.png`) — C
- [ ] AI agent workflow diagram (`agent/workflow.png`) — C
- [ ] Report PDF, 10 pages max — C (sections from all)
- [ ] Everything zipped and uploaded to the team Drive — C

---

## 11. Where these rules come from

The protocol in §0 adapts practices that come up again and again for parallel AI coding agents:
- **One owner per file set, no shared edits:** the *Avoid file conflicts* and *Size tasks appropriately* guidance in the Claude Code agent-teams docs (code.claude.com/docs/en/agent-teams).
- **Explicit task claiming, task states, dependencies that block, and a team of 3–5 with ~5–6 tasks each:** same docs.
- **Hooks that refuse "completed" without a check:** same docs; our version is rule 8, evidence in the tick note.
- **A feature list where the agent only flips a pass/fail status, a progress file, and a session start routine that reads the git log, the progress file and the next task, then verifies before building:** Anthropic Engineering, *Effective harnesses for long-running agents*.
- **Delegated work needs an objective, an output format and clear boundaries; vague handoffs cause duplicated work:** Anthropic Engineering, *How we built our multi-agent research system*.
- **Worktree and branch per parallel agent; scoped prompts that list paths not to touch; lead-reviewed merges:** practitioner guides on running parallel coding agents.
- **Assigning specific tasks rather than "work the backlog"; watching shared hotspots (configs, registries); checking the integrated result; separating credentials:** C# Corner and DZone articles on multiple coding agents in one repo.
