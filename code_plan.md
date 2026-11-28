# Code Plan: step-by-step build

This file lists **exactly** what gets coded, in what order, and how each step is checked.
`plan.md` explains the **why**; this file is the **to-do list**.

## How we work together

```
   ┌──────────────┐     ┌─────────────────────┐     ┌──────────────────┐     ┌──────────────────┐
   │ 1. Claude    │ ──► │ 2. YOU run the      │ ──► │ 3. YOU paste the │ ──► │ 4. Claude checks │
   │ writes code  │     │ command (PowerShell)│     │ output in chat   │     │ against "Pass if"│
   └──────────────┘     └─────────────────────┘     └──────────────────┘     └────────┬─────────┘
          ▲                                                                           │
          └──────────────────────── ❌ fail: Claude fixes code ◄─────────────────────┘
                                    ✅ pass: next step
```

- **Claude never runs the project.** You run every command, and Claude only writes code and checks results.
- Every step below has: **Claude writes → You run → You paste → Pass if**.
- If something fails, paste the **full error**. Claude fixes it and you run it again.
- After each phase, Claude writes `reports/phaseN/report.md` in simple language, with diagrams.

## Rules

| Rule | How |
|---|---|
| **Nothing on C:** | Before running anything, run `. .\env.ps1` once per PowerShell window. It points `TMP`, `TEMP`, `PIP_CACHE_DIR` and `TORCH_HOME` to `D:\tmp` and activates the venv. |
| **Same architecture** | Code follows [docs/architecture.svg](docs/architecture.svg) box by box (table below). Any change gets asked first. |
| **Baseline** | No Pix2Pix training. We compare against the paper's numbers (Pix2Pix: FID 4.091, L1 0.05273; CollaGAN-3: FID 1.508, L1 0.04078). |
| **Reproducible** | Fixed random seed (42). Every run saves its settings to `outputs/<run>/config.json`. |

## Architecture → code map

| Box in the diagram | Code | Phase |
|---|---|---|
| Input: 4 views, missing view = zeros | `src/data.py` → `SpriteDataset` | 0 |
| Target label (one-hot, 4 planes) | `src/models.py` → `make_target_planes()` | 1 |
| 4 × Encoder (64→4 px, separate weights) | `src/models.py` → `Encoder` | 1 |
| Fusion (concatenate) | `src/models.py` → `Generator.fuse` | 1 |
| ★ Attention (between views, missing view masked) | `src/models.py` → `CrossViewAttention` | 2 |
| Decoder + skip connections (4→64 px, tanh) | `src/models.py` → `Decoder` | 1 |
| ★ Palette snap | `src/palette.py` → `palette_snap()` | 2 |
| Critic: real/fake + direction | `src/models.py` → `Discriminator` | 1 |
| ★ Critic: patch grid + spectral norm | `src/models.py` → `PatchDiscriminator` | 2 |
| Losses: L1, SSIM, cycle, LSGAN, direction | `src/losses.py` | 1 |
| Input dropout 60/30/10 + forward replacer | `src/train.py` | 1 |
| ★ Mirror trick | `src/data.py` → `mirror_sample()` | 2 |
| ★ Averaged generator (EMA) | `src/train.py` → `EMA` | 2 |
| L1 + FID evaluation | `src/metrics.py`, `src/evaluate.py` | 0 / 1 |

Each ★ part has an **on/off switch** (e.g. `--attention`, `--mirror`, `--ema`), so the same code runs both the plain replica and every upgrade.

## What gets saved (images + scores)

Every run saves its images **and** scores to disk automatically, in `outputs/<run>/`:

```
outputs\replica\
├─ config.json            all settings used for this run
├─ log.txt                everything printed during training
├─ scores.csv             every 1,000 steps: step, losses, test L1  (+ FID every 10,000 steps)
├─ best_scores.json       the best L1 / FID and the step it happened at
├─ checkpoints\
│  ├─ best.pt             model with the best test score (used for results)
│  └─ last.pt             latest model (to resume if training stops)
├─ previews\
│  ├─ step_001000.png     inputs | generated | real, for a few fixed test characters
│  ├─ step_002000.png     (the same characters every time, so you can watch them improve)
│  └─ ...
└─ eval\                  written by  python -m src.evaluate --run <run>
   ├─ results.md          table: L1 + FID per direction (back/left/front/right) and per 3/2/1 input views
   ├─ results.csv         the same numbers, for Excel or charts
   ├─ per_source.csv      scores per dataset source (tiny-hero, rpg-maker-xp, ...)
   ├─ grid_front.png      picture grids: inputs → generated → real, one per target direction
   ├─ grid_back.png  ...
   └─ generated\          EVERY generated test image as a PNG (2,128 characters × 4 directions)
      ├─ 3_inputs\front\0.png ...
      ├─ 2_inputs\ ...
      └─ 1_input\ ...
```

- **Scores:** L1 and FID are printed to the screen **and** saved in `scores.csv` and `eval/results.md`, so nothing is lost if you close the window.
- **Images:** previews during training, picture grids after evaluation, and every single generated sprite as a PNG.
- **Training curve:** `scores.csv` lets the reports draw a chart of L1/FID over time.
- With `--palette-snap`, both versions are saved (`generated/` and `generated_snapped/`), so they can be compared side by side.

## Final folder layout

```
D:\Character_Sprite_Generation
├─ env.ps1               sets D: temp/cache folders + activates the venv
├─ requirements.txt
├─ src\
│  ├─ data.py            dataset loading, augmentation, mirror trick
│  ├─ models.py          generator (encoders, fusion, attention, decoder), critics
│  ├─ losses.py          L1, SSIM, cycle, LSGAN, direction
│  ├─ metrics.py         L1, FID
│  ├─ palette.py         palette snap
│  ├─ train.py           training loop
│  ├─ evaluate.py        full test-set evaluation → results table
│  ├─ gallery.py         output picture grids
│  └─ checks\            small test scripts for Phase 0
├─ generate.py           demo: your sprites in → missing view out
├─ outputs\<run>\        checkpoints, previews, logs (git-ignored)
└─ reports\phaseN\       report.md + images
```

---

# Phase 0: Setup and checks

**Goal:** prove that the environment, GPU, data, metrics and model size all work **before** any long training.

### 0.1 Check which Python versions are installed
- **Claude writes:** nothing.
- **You run:**
  ```powershell
  py -0p
  ```
- **You paste:** the full output.
- **Pass if:** we know whether Python 3.11 or 3.12 exists. PyTorch for your driver needs **3.9–3.12**, and your current `.venv` is 3.14, which is too new.

### 0.2 Install Python 3.11 on D: (only if 0.1 shows none)
- **Claude writes:** the exact installer command.
- **You do:** download `python-3.11.x-amd64.exe` from python.org into `D:\tmp`, then run it with `TargetDir=D:\Python311` so it installs on D:, not C:.
- **You paste:** the output of `D:\Python311\python.exe --version`.
- **Pass if:** `Python 3.11.x`.

### 0.3 New venv + `env.ps1`
- **Claude writes:** `env.ps1` and `requirements.txt`.
- **You run:**
  ```powershell
  D:\Python311\python.exe -m venv .venv-torch
  ```
  ```powershell
  . .\env.ps1
  ```
- **You paste:** the output of `python --version; $env:TMP; $env:TORCH_HOME`.
- **Pass if:** Python 3.11, and both paths start with `D:\tmp`.

### 0.4 Install PyTorch (CUDA 11.8 build) + packages, about 3 GB, all on D:
- **You run:**
  ```powershell
  pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
  ```
  ```powershell
  pip install -r requirements.txt
  ```
- **You paste:** the last 5 lines of each command.
- **Pass if:** `Successfully installed ...` with no errors.

### 0.5 GPU test, the most important check
- **Claude writes:** `src/checks/check_gpu.py`. It prints the versions, whether CUDA is available, the GPU name and memory, and runs a small matrix-multiply speed test.
- **You run:**
  ```powershell
  python -m src.checks.check_gpu
  ```
- **You paste:** the full output.
- **Pass if:** `cuda available: True`, `GeForce GTX 1660 Ti`, and the GPU test is much faster than the CPU test.
- **If it fails:** we switch to the fallback, PyTorch 1.10.2 + CUDA 11.1 (needs Python 3.9). Claude gives the exact commands.

### 0.6 Data check
- **Claude writes:** `src/data.py` and `src/checks/check_data.py`.
- **You run:**
  ```powershell
  python -m src.checks.check_data
  ```
- **You paste:** the full output.
- **Pass if:**
  - train = **12,074** characters, test = **2,128** characters (counts per source are also printed);
  - one sample has shape **(4 views, 4 channels, 64, 64)** and values in **[-1, 1]**;
  - `outputs/checks/data_grid.png` is saved. Claude will open it to check that the 4 views line up as the same character.

### 0.7 Metric check (L1 + FID)
- **Claude writes:** `src/metrics.py` and `src/checks/check_metrics.py`.
- **You run:**
  ```powershell
  python -m src.checks.check_metrics
  ```
  The first run downloads the FID Inception weights (about 100 MB) into `D:\tmp\torch`.
- **You paste:** the full output.
- **Pass if:**
  - L1(test, test) = **0.0**;
  - FID(test, test) ≈ **0**;
  - FID(test fronts vs train fronts) is a small positive number. This is our "real vs real" floor, the lowest FID we could ever expect.
- **FID method (written in every report):** transparent pixels are composited onto white, the 64×64 images are resized to 299×299, and the standard FID Inception network is used. FID is computed per target direction, then averaged, as in the paper's tables.

### 0.8 Model size + memory check
- **Claude writes:** `src/models.py` (replica version) and `src/checks/check_model.py`.
- **You run:**
  ```powershell
  python -m src.checks.check_model
  ```
- **You paste:** the full output.
- **Pass if:**
  - generator parameters ≈ **104,887,616** and discriminator ≈ **44,726,272**, matching the paper. This proves the architecture is copied correctly;
  - one full training step (forward + cycle + critic, batch 4) has peak GPU memory **under about 5.5 GB**;
  - the speed per step is printed. Claude uses it to estimate the full training time.

### 📄 Phase 0 report
Claude writes `reports/phase0/report.md`: the setup, the GPU result, a dataset picture, the metric floor, the model size and the time estimate.

---

# Phase 1: CollaGAN replica (the paper's model in PyTorch)

**Goal:** copy the paper's model and **beat Pix2Pix** (paper numbers).

### 1.1 Write the training code
- **Claude writes:** `src/losses.py`, `src/train.py`, `src/evaluate.py`.
  - Losses: L1 ×100, cycle L1 ×10, SSIM ×10, LSGAN, direction ×10 (the paper's values).
  - Input dropout: 60% / 30% / 10% (3 / 2 / 1 views), plus the forward replacer.
  - Augmentation: hue rotation + small shift (as in the repo).
  - Adam (lr 0.0001, β1 0.5, β2 0.999), constant for the first half, then decaying linearly to 0.
  - Every 1,000 steps: test L1, save a preview image, keep the **best** checkpoint. FID every 10,000 steps, because it is slower.

### 1.2 Smoke test (about 2 minutes)
- **You run:**
  ```powershell
  python -m src.train --run smoke --steps 300 --eval-every 100
  ```
- **You paste:** the full output.
- **Pass if:** no errors, the losses are numbers (not `nan`) and go down, and previews are saved in `outputs/smoke/`.

### 1.3 Full replica training (several hours, can run overnight)
- **You run:**
  ```powershell
  python -m src.train --run replica --steps 240000
  ```
- **You paste:** the **last 30 lines** at the end, plus a few progress lines while it runs if you like.
- **Claude also checks:** the preview images in `outputs/replica/previews/`.
- **Pass if:** training finishes, and the test L1 keeps improving over most of the run.

### 1.4 Full evaluation
- **You run:**
  ```powershell
  python -m src.evaluate --run replica
  ```
- **You paste:** the results table (L1 + FID for back/left/front/right, with 3, 2 and 1 input views).
- **Pass if:** CollaGAN-3 L1 **< 0.05273** (beats Pix2Pix). FID is compared with 4.091 (Pix2Pix) and 1.508 (CollaGAN-3), keeping in mind the FID-method note from 0.7.

### 📄 Phase 1 report
Results table against the paper, sample outputs (inputs → replica → real), and what worked and what didn't.

---

# Phase 2: Our ★ upgrades, one at a time (ablation)

**Goal:** get closer to CollaGAN-3. Each upgrade is added **on top of the previous best** and kept **only if it helps**.

To save time, each ablation run uses **120,000 steps**, half the full run. Run A is the replica at 120k too, so all runs in the table are compared fairly.

| Run | What's added | Command (you run) |
|---|---|---|
| **A** | Replica (reference) | `python -m src.train --run abl_A --steps 120000` |
| **B** | + ★ mirror trick | `python -m src.train --run abl_B --steps 120000 --mirror` |
| **C** | + ★ EMA generator | `... --run abl_C ... --mirror --ema` |
| **D** | + ★ patch critic + spectral norm | `... --run abl_D ... --mirror --ema --patch-critic` |
| **E** | + ★ cross-view attention | `... --run abl_E ... --mirror --ema --patch-critic --attention` |
| **F** | + ★ palette snap (no training, applied at evaluation) | `python -m src.evaluate --run <best> --palette-snap` |

Flags for any upgrade that **didn't** help are dropped from the following runs. Claude says exactly which command to run next.

For each run:
- **Claude writes:** the upgrade code, before that run.
- **You run:** a 300-step smoke test with the new flag, then the full run, then `python -m src.evaluate --run abl_X`.
- **You paste:** the smoke output, the last 30 lines of training, and the evaluation table.
- **Pass if:** the upgrade makes average L1 or FID better than the previous best. If so, keep it; if not, drop it.

### 📄 Phase 2 report
An ablation table like the paper's Table 5, before/after pictures for each upgrade, and the final choice of upgrades.

---

# Phase 3: Final model, results and demo

### 3.1 Final training (the best combination, full length)
- **You run:**
  ```powershell
  python -m src.train --run final --steps 240000 <best flags>
  ```
  ```powershell
  python -m src.evaluate --run final <--palette-snap if it helped>
  ```
- **You paste:** the last 30 lines of training and the evaluation table.

### 3.2 Output gallery
- **Claude writes:** `src/gallery.py`.
- **You run:**
  ```powershell
  python -m src.gallery --run final
  ```
- **Result:** pictures like `docs/output_preview.png`, with the ? cells filled in by real outputs, for each target direction and for 3 / 2 / 1 input views.

### 3.3 Demo
- **Claude writes:** `generate.py`.
- **You run (example):**
  ```powershell
  python generate.py --back b.png --left l.png --right r.png --target front --out front.png
  ```
- **Pass if:** `front.png` is a sensible 64×64 sprite. It also works with only 1 or 2 input views.

### 📄 Final report
`reports/final/report.md`: the final table against Pix2Pix and CollaGAN-3, the gallery, what each upgrade did, honest limitations, and how to use the demo.

---

## Progress tracker

| Step | Status |
|---|---|
| 0.1 Python versions | ⬜ |
| 0.2 Python 3.11 on D: | ⬜ |
| 0.3 venv + env.ps1 | ⬜ |
| 0.4 PyTorch install | ⬜ |
| 0.5 GPU test | ⬜ |
| 0.6 Data check | ⬜ |
| 0.7 Metric check | ⬜ |
| 0.8 Model size check | ⬜ |
| Phase 0 report | ⬜ |
| 1.1–1.4 Replica | ⬜ |
| Phase 1 report | ⬜ |
| 2 Ablation A–F | ⬜ |
| Phase 2 report | ⬜ |
| 3.1–3.3 Final + demo | ⬜ |
| Final report | ⬜ |
