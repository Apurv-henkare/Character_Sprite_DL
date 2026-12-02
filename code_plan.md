# Code Plan: step-by-step build

This file lists **exactly** what gets coded, in what order, and how each step is checked.
`plan.md` explains the **why**; this file is the **to-do list**.

## How we work together

```
 ① Claude writes code      (laptop: D:\Character_Sprite_Generation, viewable in PyCharm)
 ② YOU push                (laptop:  git add → git commit → git push)
 ③ YOU pull                (HPC:     git pull)
 ④ YOU run                 (HPC:     quick checks directly / GPU work with srun or sbatch)
 ⑤ YOU paste the output    (in chat)
 ⑥ Claude verifies ──► ✅ pass: next step
                   └─► ❌ fail: Claude fixes the code → back to ②
```

- **Everything runs on the college HPC** (GPU: NVIDIA RTX PRO 6000 Blackwell, 48 GB MIG slice, partition `rtx`). The laptop is only for writing code, git and viewing results.
- **Claude never runs the project.** You run every command, and Claude only writes code and checks results.
- **Every new HPC terminal:** first run `source hpc_env.sh` (loads conda, activates `sprite`, goes to the project folder).
- **GPU commands** never run on the login node `master1`, which has no GPU:
  - short checks: `srun -p rtx --gres=gpu:2g.48gb:1 --time=00:15:00 python -m ...`
  - training: `sbatch ... jobs/gpu_job.sh src.train ...` (see Phase 1).
- Every step below has: **Claude writes → You run → You paste → Pass if**.
- If something fails, paste the **full error**. Claude fixes it and you run it again.
- After each phase, Claude writes `reports/phaseN/report.md` in simple language, with diagrams.

## Rules

| Rule | How |
|---|---|
| **Run on the HPC** | Code is synced with GitHub (`git push` on the laptop, `git pull` on the HPC). The dataset was copied once with `scp` and is never put on GitHub (`.gitignore`). On the laptop, nothing is installed and nothing goes on C:. |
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
Character_Sprite_Generation      (laptop: D:\..., HPC: ~/Character_Sprite_Generation)
├─ hpc_env.sh            HPC: source this in every new terminal
├─ requirements.txt      all Python libraries
├─ jobs\                 SLURM job scripts for training/evaluation (Phase 1)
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

### 0.1–0.4 HPC setup ✅ DONE
| Step | Result |
|---|---|
| Copy dataset to HPC (`tar` + `scp`) | ✅ 56,808 sprites in `~/Character_Sprite_Generation/dataset` |
| Check GPU (`srun ... nvidia-smi`) | ✅ RTX PRO 6000 Blackwell, 48 GB MIG slice, driver 610.43 / CUDA 13.3 |
| Python environment (`mamba create -n sprite python=3.12`) | ✅ Python 3.12.16 in `~/.conda/envs/sprite` |
| GitHub sync (`git init` + `git checkout -f -B main origin/main`) | ✅ `git pull` works |
| Libraries (`pip install -r requirements.txt`) | ✅ torch 2.15.0 (CUDA 13 build), torchvision 0.29.2, pytorch-fid 0.3.0, ... |

### 0.5 GPU test, the most important check
- **Claude writes:** `src/checks/check_gpu.py` and `hpc_env.sh`. The check prints the versions, the GPU name and memory, runs one conv-net training step on 64×64 sprites, and runs a speed test.
- **You run (HPC):**
  ```bash
  git pull
  ```
  ```bash
  srun -p rtx --gres=gpu:2g.48gb:1 --time=00:10:00 python -m src.checks.check_gpu
  ```
- **You paste:** the full output.
- **Pass if:** `cuda available: True`, `RTX PRO 6000 Blackwell`, about 47 GB of memory, the conv test prints `OK`, and the last line is `RESULT: PASS`.

### 0.6 Data check
- **Claude writes:** `src/data.py` and `src/checks/check_data.py`.
- **You run:**
  ```bash
  python -m src.checks.check_data
  ```
  (no GPU needed, so it runs directly on the login node)
- **You paste:** the full output.
- **Pass if:**
  - train = **12,074** characters, test = **2,128** characters (counts per source are also printed);
  - one sample has shape **(4 views, 4 channels, 64, 64)** and values in **[-1, 1]**;
  - `outputs/checks/data_grid.png` is saved. Claude will open it to check that the 4 views line up as the same character.

### 0.7 Metric check (L1 + FID)
- **Claude writes:** `src/metrics.py` and `src/checks/check_metrics.py`.
- **You run:** first download the FID network weights (about 100 MB) on the login node, which has internet; the GPU nodes may not:
  ```bash
  python -c "from pytorch_fid.inception import fid_inception_v3; fid_inception_v3()"
  ```
  then run the check on a GPU node:
  ```bash
  srun -p rtx --gres=gpu:2g.48gb:1 --time=00:20:00 python -m src.checks.check_metrics
  ```
- **You paste:** the full output.
- **Pass if:**
  - L1(test, test) = **0.0**;
  - FID(test, test) ≈ **0**;
  - FID(test fronts vs train fronts) is a small positive number. This is our "real vs real" floor, the lowest FID we could ever expect.
- **FID method (written in every report):** transparent pixels are composited onto white, the 64×64 images are resized to 299×299, and the standard FID Inception network is used. FID is computed per target direction, then averaged, as in the paper's tables.

### 0.7b Paper-style FID + calibration with the authors' model
**Why:** our standard FID is about 36 for real vs real, while the paper reports 1.5–8. The authors' code passes images in [-1, 1] to a preprocessing step that expects 0–255, so Inception sees nearly blank images, and that's why their numbers are tiny. To compare with the paper's table, we copy their exact FID code (`src/paper_fid.py`) and **calibrate** it: run the authors' published trained model on our test set and check that we get about FID 1.5 / L1 0.041 (their CollaGAN-3).
- **Claude writes:** `requirements-tf.txt`, `src/paper_fid.py`, `src/calibrate_paper.py`, `jobs/cpu_job.sh`, `jobs/get_author_model.sh`.
- **You run (HPC, login node):** create the separate TensorFlow environment `tfcalib`, download the authors' model (about 420 MB) and the Keras Inception weights.
- **You run (HPC, CPU job, no GPU wait):** `sbatch jobs/cpu_job.sh tfcalib src.calibrate_paper`
- **Pass if:** L1 average ≈ 0.041 and paper-style FID average ≈ 1.5. Then every later evaluation reports **both** FIDs: standard and paper-style.

### 0.8 Model size + memory check
- **Claude writes:** `src/models.py` (replica version) and `src/checks/check_model.py`.
- **You run:**
  ```bash
  sbatch --time=00:20:00 jobs/gpu_job.sh src.checks.check_model
  ```
  (`sbatch` so it waits in the queue even if you close the terminal; log in `outputs/logs/sprite-<jobid>.out`.)
- **You paste:** the full output.
- **Pass if:**
  - generator parameters ≈ **104,887,616** and discriminator ≈ **44,726,272**, matching the paper. This proves the architecture is copied correctly;
  - one full training step (forward + cycle + critic, batch 4) fits easily in the **48 GB** slice (peak memory is printed);
  - the speed per step is printed. Claude uses it to estimate the full training time.

### 📄 Phase 0 report
Claude writes `reports/phase0/report.md`: the setup, the GPU result, a dataset picture, the metric floor, the model size and the time estimate.

---

# Phase 1: CollaGAN replica (the paper's model in PyTorch)

**Goal:** copy the paper's model and **beat Pix2Pix** (paper numbers).

### 1.1 Write the training code ✅ written (copied from the authors' `mdigan-characters/model.py`)
- **Claude writes:** `src/losses.py`, `src/train.py`, `src/evaluate.py`, `src/paper_eval.py`, `src/checks/check_train.py`.
  - Losses: L1 ×100, cycle L1 ×10, cycle SSIM ×10, LSGAN, direction ×10 (README values of the published model).
  - Input dropout "conservative": 3 / 2 / 1 views given 60% / 30% / 10%, plus the forward replacer.
  - Augmentation: hue rotation + small shift, 80% of samples (as in the repo). Mirror is off (Phase 2).
  - Adam (lr 0.0001, β1 0.5, β2 0.999), batch 4, constant for the first half, then decaying linearly to 0.
  - bf16 + cudnn.benchmark + channels_last (fastest in check 0.8). Same maths, only faster.
  - Every 1,000 steps: test L1 + preview image. Every 10,000 steps: standard FID + `last.pt` (to resume) + `best.pt` (if test L1 improved).
  - **Main result = the model at the end of training (`last.pt`)**, like the paper. `best.pt` is chosen with the test set, so it is only shown as extra info.

### 1.1b Check the small pieces (seconds, login node, no GPU)
- **You run:**
  ```bash
  python -m src.checks.check_train
  ```
- **Pass if:** `ALL CHECKS PASSED` (input dropout 60/30/10, cycle inputs, SSIM, learning rate, losses).

### 1.2 Smoke test (about 5–10 minutes)
- **You run:**
  ```bash
  sbatch --time=00:30:00 --mem=16G --job-name=smoke jobs/gpu_job.sh src.train --run smoke --steps 300 --eval-every 100 --ckpt-every 300 --fid-every 300
  ```
  then, when it is finished, a quick evaluation of the smoke model (checks that `evaluate.py` works):
  ```bash
  sbatch --time=00:30:00 --mem=16G --job-name=smoke-eval jobs/gpu_job.sh src.evaluate --run smoke --no-png
  ```
- **You paste:** `tail -n 40 outputs/logs/smoke-<jobid>.out` and the same for the eval job.
- **Pass if:** no errors, losses are numbers (not `nan`), L1 goes down, `ms/step` is printed, previews are in `outputs/smoke/previews/`.

### 1.3 Full replica training (about 3.5 h on a 2g.48gb slice, longer on 1g.24gb)
- **You run:**
  ```bash
  sbatch --time=14:00:00 --mem=16G --job-name=replica jobs/gpu_job.sh src.train --run replica --steps 240000
  ```
  If the job is stopped early (time limit, node problem): run the same command + `--resume`. It continues from the last 10,000-step checkpoint.
- **You paste:** `tail -n 30 outputs/logs/replica-<jobid>.out` now and then, and at the end.
- **Claude also checks:** the preview images in `outputs/replica/previews/` (after scp).
- **Pass if:** training finishes, and the test L1 goes down over most of the run.

### 1.4 Full evaluation
- **You run (GPU, about 5 min):**
  ```bash
  sbatch --time=00:30:00 --mem=16G --job-name=eval jobs/gpu_job.sh src.evaluate --run replica
  ```
  **then (CPU, paper-style FID, about 15 min):**
  ```bash
  sbatch jobs/cpu_job.sh tfcalib src.paper_eval --run replica
  ```
- **You paste:** `outputs/replica/eval/paper_results.md` (and `results.md`).
- **Pass if:** L1 (3 inputs) **< 0.05273** (beats Pix2Pix). Goal: close to the paper's CollaGAN-3 (L1 0.04078, paper-style FID 1.508; the authors' own model measured 1.437 on our ruler).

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
  ```bash
  python -m src.train --run final --steps 240000 <best flags>
  ```
  ```bash
  python -m src.evaluate --run final <--palette-snap if it helped>
  ```
- **You paste:** the last 30 lines of training and the evaluation table.

### 3.2 Output gallery
- **Claude writes:** `src/gallery.py`.
- **You run:**
  ```bash
  python -m src.gallery --run final
  ```
- **Result:** pictures like `docs/output_preview.png`, with the ? cells filled in by real outputs, for each target direction and for 3 / 2 / 1 input views.

### 3.3 Demo
- **Claude writes:** `generate.py`.
- **You run (example):**
  ```bash
  python generate.py --back b.png --left l.png --right r.png --target front --out front.png
  ```
- **Pass if:** `front.png` is a sensible 64×64 sprite. It also works with only 1 or 2 input views.

### 3.4 Demo web page (upload 3 images, get the 4th)
- **Claude writes:** `demo/app.py` + `demo/index.html`: a simple page that runs on the laptop in the browser.
  Python's built-in web server only (no Flask/Gradio), so the only libraries needed are torch and Pillow.
- **On the page:** 4 boxes (back / left / front / right). Upload any 3 sprites (64×64 PNG), choose the missing
  direction, press **Generate**. The page shows the drawn sprite (large, pixel-sharp) and a **Download** button.
  Example characters from the test set can be loaded with one click, with the real answer shown next to the result.
- **Runs on:** the laptop (CPU is enough for one sprite at a time, under 1 second). Needs the trained model
  `outputs/final/checkpoints/best.pt` copied from the HPC, and PyTorch (CPU version) installed into the D: `.venv`.
  Claude will ask before anything is installed.
- **You run:**
  ```powershell
  .venv\Scripts\python.exe demo\app.py
  ```
  then open `http://localhost:8000` in the browser.
- **Used in:** the final presentation (live demo, or screenshots in the PPT).

### 📄 Final report
`reports/final/report.md`: the final table against Pix2Pix and CollaGAN-3, the gallery, what each upgrade did, honest limitations, and how to use the demo.

---

## Progress tracker

| Step | Status |
|---|---|
| 0.1–0.4 HPC setup (copy, GPU, env, git, libraries) | ✅ |
| 0.5 GPU test | ✅ RTX PRO 6000 Blackwell, 47.4 GB, 40.7 TFLOPS fp32 / 184.5 bf16 |
| 0.6 Data check | ✅ 12,074 / 2,128 characters, 56,808 images, all checks OK |
| 0.7 Metric check | ✅ L1 + FID correct; real-vs-real FID (different characters) ≈ 36 |
| 0.7b Paper-style FID calibration | ✅ job 18259 (13 min CPU): authors' model L1 0.04078 (= paper, exact), paper-style FID 1.437 (paper 1.508, -5%) -> MATCH |
| 0.8 Model size check | ✅ job 18261 (1g.24gb slice): params exact (104,887,616 / 44,726,272), branches separate, 3.6 GB peak; best so far TF32 165 ms/step (~11 h for 240k). Job 18262 (2g.48gb): bf16 + cudnn.benchmark + channels_last 48.5 ms/step (~3.2 h for 240k, 2.8x faster than fp32); torch.compile failed (channels_last stride bug in critic) -> fix ready, test at start of Phase 1 |
| Phase 0 report | ✅ `reports/phase0/report.md` |
| 1.1 Training code | ✅ written (`losses.py`, `train.py`, `evaluate.py`, `paper_eval.py`, `check_train.py`) |
| 1.1b–1.4 Replica | ⬜ |
| Phase 1 report | ⬜ |
| 2 Ablation A–F | ⬜ |
| Phase 2 report | ⬜ |
| 3.1–3.3 Final + demo | ⬜ |
| Final report | ⬜ |
