# Phase 0 report: setup and checks

**Date:** 29 November 2026
**Result:** all checks passed. We are ready to train the replica (Phase 1).

Phase 0 builds nothing new. It checks, before any long training run, that every piece we depend on works:
the GPU, the data, the scores, the scale of the paper's FID, and the model itself.

```
 0.1-0.4  HPC setup            -> can we run code on the college GPU?           PASS
 0.5      GPU check            -> how fast is it?                               PASS
 0.6      Data check           -> do we load the sprites correctly?             PASS
 0.7      Metric check         -> do L1 and FID measure what they should?       PASS
 0.7b     Paper FID scale      -> do our numbers mean the same as the paper's?  PASS
 0.8      Model check          -> is our model built exactly like the authors'? PASS
```

---

## 1. Where the code runs (HPC setup)

We write code on the laptop and run it on the college HPC, which has the GPU.

```
 LAPTOP (PyCharm, D:)              GITHUB                     HPC (college GPU)
 +------------------+   git push  +--------+   git pull   +----------------------+
 | write code       | ----------> |  repo  | -----------> | run code with sbatch |
 +------------------+             +--------+              +----------------------+
          ^                                                          |
          |                     scp (results, logs, images)          |
          +----------------------------------------------------------+
```

| Item | Value |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell, split into slices (MIG): `1g.24gb` (24 GB) and `2g.48gb` (48 GB) |
| Environment `sprite` (training) | Python 3.12, PyTorch 2.15 (CUDA 13), pytorch-fid, SciPy, Pillow |
| Environment `tfcalib` (paper FID only) | Python 3.11, TensorFlow 2.21 (CPU), scikit-image |
| Job scripts | `jobs/gpu_job.sh` (GPU), `jobs/cpu_job.sh` (CPU) |

Problems we hit and fixed:

| Problem | Cause | Fix |
|---|---|---|
| `No module named torch` inside a job | the job used the base Python, not our environment | job scripts call our environment's Python by its full path |
| `Errno 14 Bad address` on downloads | big file writes on the login node fail | download with `curl` / `pip download`, install on a compute node |
| compute nodes cannot reach the internet | HPC design | download on the login node first, then run |
| pytorch-fid crashes with SciPy 1.18 | SciPy removed an option pytorch-fid uses | our own, numerically stable Frechet distance in `src/metrics.py` |

---

## 2. GPU check (0.5)

A small training test plus a speed test on the GPU.

| | Speed |
|---|---|
| fp32 (normal precision) | 40.7 TFLOPS |
| bf16 (half precision) | 184.5 TFLOPS (4.5x faster) |

bf16 stores each number in 16 bits instead of 32. Section 6 shows that it gives the same pictures.

---

## 3. Data check (0.6)

**Dataset:** the paper's pixel-art character dataset. Each character is drawn from 4 directions, so one
"sample" is 4 images of 64 x 64 pixels with transparency (RGBA).

```
 one character = 4 views                      the model's job
 +------+------+------+------+               +------+------+      +------+      +------+
 | back | left |front |right |               | back | left |  ?   |right |  ->  |front |
 +------+------+------+------+               +------+------+------+------+      +------+
 seat 0  seat 1 seat 2 seat 3                 3 views given, 1 missing (zeros)   generated
```

| Source | Train | Test |
|---|---|---|
| miscellaneous | 10,517 | 1,855 |
| tiny-hero | 776 | 136 |
| rpg-maker-vxace | 347 | 61 |
| rpg-maker-xp | 250 | 44 |
| rpg-maker-2000 | 184 | 32 |
| **Total characters** | **12,074** | **2,128** |

14,202 characters x 4 views = **56,808 images**. The test set is never used for training.

What the check confirmed:
- every character has all 4 views, and each image is 64 x 64 RGBA;
- pixel values are scaled to [-1, 1]; fully transparent pixels are set to -1 in every channel, the same as the authors' code;
- augmentation works: the **hue shift** recolours the same pixels, and the **shift** moves all 4 views by the same amount without cutting the character off.

![data check grid](data_grid.png)

*Rows: real characters, then hue-shifted and moved versions. Columns: back, left, front, right.*

---

## 4. Metric check (0.7)

We judge a generated sprite with two scores. Lower is better for both.

- **L1:** the average pixel difference between the generated view and the real view, on the [-1, 1] scale.
  Example: if a generated front is off by 0.04 per pixel on average, L1 = 0.04.
- **FID:** compares the *overall look* of all generated fronts with all real fronts. A network (Inception)
  turns each image into 2,048 numbers, and FID measures how far apart the two groups of numbers are.

Sanity tests (front direction, 2,128 test images):

| Test | Result | Expected |
|---|---|---|
| L1 of an image with itself | 0.000 | 0 |
| L1 of fronts vs backs (wrong direction) | 0.061 | large |
| FID of a set with itself | 0.000 | 0 |
| FID with small noise added | 46.1 | medium |
| FID of fronts vs backs (wrong direction) | 56.7 | larger |

So both scores react correctly: identical images give 0, and worse images give bigger numbers.

**Standard FID, real vs real:** test sprites vs *different* real training sprites give **36.0** on average
(back 39.8, left 33.3, front 37.3, right 33.6). Different characters have different looks, so this number is
not zero. It is not a lower limit for our model either: our model draws the *same* character as the real
test image, which can look closer than a different character does.

---

## 5. The paper's FID scale (0.7b)

**The issue:** the paper reports FID values of 1 to 4 (Pix2Pix 4.091, CollaGAN-3 1.508), while standard
FID gives about 36 even for real images. The two scales are very different, so we could not compare our
model with the paper's table.

**The cause:** the authors' FID code passes images in [-1, 1] into Inception's preprocessing, which expects
0 to 255. So all images reach Inception almost as one flat colour, and every FID comes out small.

```
 standard FID:   pixels 0..255  -> preprocessing -> Inception sees the real sprite      -> FID ~ 36
 paper's FID:    pixels -1..1   -> preprocessing -> Inception sees an almost flat image -> FID ~ 1-4
```

**The fix:** we copied the authors' FID code exactly (`src/paper_fid.py`), ran **their own published, trained
model** on the 2,128 test characters, and scored it. If our copy is right, we must get the paper's numbers.

| Missing view | Our L1 | Paper L1 | Our paper-style FID | Paper FID |
|---|---|---|---|---|
| back | 0.04530 | 0.04530 | 2.115 | 2.054 |
| left | 0.03439 | 0.03439 | 0.930 | 1.037 |
| front | 0.04985 | 0.04985 | 1.841 | 1.955 |
| right | 0.03360 | 0.03360 | 0.862 | 0.987 |
| **average** | **0.04078** | **0.04078** | **1.437** | **1.508** |

```
 paper-style FID, authors' model     (each # = 0.1)
 back   ours  #####################  2.115
        paper #####################  2.054
 left   ours  #########              0.930
        paper ##########             1.037
 front  ours  ##################     1.841
        paper ####################   1.955
 right  ours  #########              0.862
        paper ##########             0.987
```

- **L1 matches exactly** in all 4 directions. That also proves we use exactly the same test set and the same pixel scaling.
- **Paper-style FID matches within 5% on average** (newer TensorFlow and scikit-image versions change the decimals slightly). The pattern is also the same: back and front are hard (about 2), left and right are easy (about 1), because left and right are almost mirror images.

**What we compare against from now on**, on this calibrated scale:

| Model | Paper-style FID | L1 | Role |
|---|---|---|---|
| Pix2Pix (paper) | 4.091 | 0.05273 | baseline: must beat |
| CollaGAN-3 (paper) | 1.508 | 0.04078 | try to get close |
| CollaGAN-3 measured by us | 1.437 | 0.04078 | the same model on our scale |

Because our FID reads about 5% lower than the paper's, we will also show the authors' model measured by us
(1.437) next to our results, so the comparison stays fair. We report standard FID as well.

---

## 6. Model check (0.8)

We rebuilt the authors' CollaGAN model in PyTorch (`src/models.py`), copying their published code and model
summary layer by layer.

```
 4 views + target label
   |      |      |      |
 [Enc]  [Enc]  [Enc]  [Enc]     4 encoders, separate weights: 64 px -> 4 px, 1024 channels each
   |      |      |      |
   +------+--+---+------+
             |  join (4 x 1024 = 4096 channels at 4 x 4 px)
         [Decoder] <---- skip connections from all 4 encoders at 64, 32, 16, 8 px
             |
     generated view (64 x 64 RGBA)

 Critic: 6 layers, 64 px -> 1 px  -> "real or fake?" + "which direction is this?"
```

| Check | Result |
|---|---|
| Generator weights | **104,887,616**, exactly the authors' number |
| Critic weights | **44,726,272**, exactly the authors' number |
| Output shape and range | 64 x 64 x 4, inside [-1, 1] |
| 4 encoders really separate | changing only the left view changed only the left branch (4.63), the others by 0.0000 |
| bf16 vs fp32 picture | average difference 0.005, less than one colour step (0.0078) |

**Speed:** one full training step like the paper's (batch 4: generate, cycle, critic, both updates).

| Setting (2g.48gb slice) | ms per step | Full training, 240k steps | Phase 2 run, 120k steps |
|---|---|---|---|
| fp32 strict | 133.6 | 8.9 h | 4.5 h |
| TF32 | 82.6 | 5.5 h | 2.8 h |
| bf16 + cudnn.benchmark | 52.0 | 3.5 h | 1.7 h |
| **bf16 + cudnn.benchmark + channels_last** | **48.5** | **3.2 h** | **1.6 h** |

```
 time for 240k steps (each # = 0.25 h)
 fp32 strict              ####################################  8.9 h
 TF32                     ######################                5.5 h
 bf16 + bench             ##############                        3.5 h
 bf16 + bench + ch_last   #############                         3.2 h   <- we use this
```

- On the smaller `1g.24gb` slice the best was about 11 h, so we ask for the `2g.48gb` slice for training.
- Peak GPU memory is only about 3.2 GB, so memory is not a problem.
- `torch.compile` failed because of a PyTorch bug with `channels_last` in one critic layer. A fix is ready and
  will be tested at the start of Phase 1. It may cut training to about 2.5 h.

---

## 7. Summary and next step

| Question | Answer |
|---|---|
| Can we run on the HPC GPU? | yes |
| Is the data loaded like the authors'? | yes (L1 matches the paper exactly) |
| Do our scores work? | yes (sanity tests pass) |
| Are our FID numbers on the paper's scale? | yes (authors' model: 1.437 vs paper 1.508) |
| Is our model the authors' model? | yes (exact weight counts, separate encoders) |
| How long does one full training take? | about 3.2 h on the `2g.48gb` slice |

**Next: Phase 1.** Write the training code (losses, input dropout, cycle, critic, saving scores and images),
train the replica for 240k steps, and check that it gets close to the authors' numbers
(about L1 0.041 and paper-style FID 1.4 to 1.5). That replica is the starting point for our upgrades in Phase 2.
