# Project Plan (version 2): Character Sprite Generation

> This is a clearer rewrite of `plan.md`. The plan is the same; the explanations are simpler, the
> pictures use **real sprites from our dataset**, and the facts are updated (we now train on the college
> HPC, and Phase 0 is done).
> Pictures are in `docs/plan2_images/`. To redraw them: `.venv\Scripts\python.exe docs\make_plan2_images.py`

---

## 1. The goal in one line

Give the model a game character seen from 3 directions (for example **back, left and right**), and it
draws the **missing 4th direction** (here the **front**). Any of the 4 directions can be the missing one.

![The problem](ppt/images/01_problem.png)

---

## 2. What we must achieve

These are the paper's numbers, measured on the same 2,128 test characters we use. Lower is better for both.

| Model (from the paper) | FID | L1 | Our target |
|---|---|---|---|
| **Pix2Pix** | 4.091 | 0.05273 | **must beat this** |
| StarGAN | 2.288 | 0.06577 | - |
| CollaGAN-1 / CollaGAN-2 | 8.393 / 4.277 | 0.06449 / 0.05035 | - |
| **CollaGAN-3** | **1.508** | **0.04078** | **get as close as possible** |

- **L1** = the average difference per pixel between the drawn view and the real view. 0 = a perfect copy.
- **FID** = how similar the drawn sprites look to real sprites, as a group (it uses an image network
  called Inception to describe each sprite with 2,048 numbers, then compares the two groups).
- **Baseline decision:** we do **not** retrain Pix2Pix. We use the paper's published numbers.
- **Checked in Phase 0:** we copied the paper's FID code and ran the authors' own trained model.
  We got L1 **0.04078** (exactly the paper's) and FID **1.437** (paper 1.508). So our numbers are on the
  same scale as the table above.

---

## 3. Dataset

The same dataset as the paper, already in `dataset/`, with the train/test split already done.

| Source | Style | Train characters | Test characters |
|---|---|---|---|
| `miscellaneous` | mixed web sprites + assembled characters | 10,517 | 1,855 |
| `tiny-hero` | Tiny Hero (LPC style) | 776 | 136 |
| `rpg-maker-vxace` | RPG Maker VX Ace | 347 | 61 |
| `rpg-maker-xp` | RPG Maker XP | 250 | 44 |
| `rpg-maker-2000` | RPG Maker 2000 | 184 | 32 |
| **Total** | | **12,074** | **2,128** |

- Each character has **4 images**, one per direction: `0-back`, `1-left`, `2-front`, `3-right`.
  The same file name in each folder is the same character.
- 14,202 characters x 4 = **56,808 images**, each **64 x 64 pixels, PNG with transparency (RGBA)**.
- **Train** = what the model learns from. **Test** = kept aside and only used to measure the final model.
- We report scores for all test characters together, and also per source (to see which art style is hardest).

![Dataset samples](ppt/images/02_dataset_samples.png)

---

## 4. How the model works, step by step

![Architecture](docs/architecture.svg)

**How to read this section.** Every step has:
- **Before:** how the original model (the paper + the authors' GitHub code) does it.
- **After:** what our model does, and what we changed.
- **Example:** what the step means for our example character.

`NEW (ours)` = we add or change this step. `KEPT` = we keep the original, and we say why.

**Our example character** is a real test sprite from RPG Maker XP, which we call **Green-Hat Guy**:
a green cap, a red bow tie, a green jacket and blue overalls. We follow him through every step.

### 4.0 The whole pipeline on one line

```
 Before (paper):  input views --> target label --> 4 encoders --> join --> decoder --> new view

 After (ours):    input views --> target label --> 4 encoders --> join --> [NEW] attention --> decoder --> [NEW] palette snap --> new view
                  (training only: [NEW] mirror trick, [NEW] patch critic, [NEW] EMA)
```

- **Encoder:** a network that studies one image and turns it into a compact description.
- **Decoder:** a network that turns a description back into an image.
- **Critic:** a second network, used only during training, that judges the drawings.

---

### 4.1 Step 1: The input (3 views + 1 empty seat) `NEW during training only: mirror trick`

**What an image is for the model:** 64 x 64 pixels, and each pixel has **4 numbers**: red, green, blue and
transparency (alpha). One image = 64 x 64 x 4 = **16,384 numbers**, scaled to the range -1 to 1.
Fully transparent pixels are set to -1.

**Before:** the model has **4 fixed seats**, one per direction (seat 0 = back, 1 = left, 2 = front,
3 = right). The known views go into their own seats. The missing view's seat gets an **empty image of
zeros**.

![Input seats](docs/plan2_images/01_input_seats.png)

During training, the original code also uses **augmentation** (random changes that give more variety),
on 80% of the training examples:
- **hue shift:** recolour the character (for example the green cap becomes blue);
- **translation:** move the character by a few pixels.

The same change is applied to all 4 views, so they still match each other. The test set is never changed.

**After (ours):** using the model stays exactly the same. During **training only**, we add the **mirror
trick**: flip all 4 images left-to-right, then **swap the LEFT and RIGHT seats**, because a flipped
left-facing sprite now faces right.

![Mirror trick](docs/plan2_images/02_mirror.png)

**Example:** Green-Hat Guy's left view, flipped, becomes a right-facing view, so it goes into the
RIGHT seat. The mirrored character is a valid character that looks a bit different (details swap sides).

**Why it should help:**
- In pixel art, left and right are often near mirror images, so this teaches the model that relationship.
- It doubles the variety of the training data without adding any new data.
- It removes one-sided habits (for example, always drawing the weapon in the right hand).
- It is tested on its own in Phase 2 and kept only if the scores improve.

---

### 4.2 Step 2: The target label ("which direction to draw") `KEPT`

**Before:** the direction to draw is given as 4 numbers with a single 1 (this is called **one-hot**):

| Target | back | left | front | right |
|---|---|---|---|---|
| draw the FRONT | 0 | 0 | **1** | 0 |
| draw the BACK | **1** | 0 | 0 | 0 |

Each of the 4 numbers is copied into a whole 64 x 64 **plane** (a layer of the image). These 4 planes are
attached to **every** input view, so each view goes into its encoder as 4 colour channels + 4 label
channels = **8 channels**.

![Target planes](docs/plan2_images/03_target_planes.png)

Two different pieces of information, two different mechanisms:
- **Which view is this image?** Answered by the **seat** (seat 1 always holds the LEFT view, and its
  encoder has its own weights).
- **Which view should be drawn?** Answered by the **label planes** (the same planes for all 4 seats).

Attaching the label to every view lets each encoder know the goal from its very first layer. For example,
when the target is FRONT, the LEFT encoder can focus on the face, because a front view shows the face.

**After:** no change.

**Example:** to draw Green-Hat Guy's front, the label is `[0, 0, 1, 0]`. To draw his back instead, only
the label changes to `[1, 0, 0, 0]`. The **same model** does both.

**Why we keep it:** it is simple and it works. Thanks to the label, **one model handles all 4 directions**,
while Pix2Pix needs a separate model for every (input, output) pair.

---

### 4.3 Step 3: Four encoders study the views `KEPT`

Each of the 4 seats has its **own encoder** (its own weights). An encoder makes the image **smaller step
by step** while making its description **richer**: fewer pixels, but more numbers (channels) per pixel.

**Before:** the history of this part:

| | CollaGAN paper (2019) | MDIGAN repo (2024) | Ours |
|---|---|---|---|
| Encoders | 8 small ones | 4 encoders, 4x wider | same as the repo |
| Model size | 6.5 million weights | 105 million weights | **104,887,616** (checked in Phase 0) |
| Images | 128 x 128 photos | 64 x 64 sprites | 64 x 64 sprites |

**After:** no change. One encoder goes through these levels:

![Encoder levels](docs/plan2_images/04_encoder_levels.png)

| Level | Size | Channels | What it can describe (LEFT view example) |
|---|---|---|---|
| 1 | 64 x 64 | 64 | single pixels, edges, outlines |
| 2 | 32 x 32 | 128 | small parts: an eye, a button, a shoe |
| 3 | 16 x 16 | 256 | bigger parts: cap, bow tie, overalls |
| 4 | 8 x 8 | 512 | layout: cap on top, legs at the bottom |
| 5 | 4 x 4 | 1024 | a summary of the whole character |

Each level = 2 x (3x3 convolution + InstanceNorm + ReLU), then a 2x2 convolution with stride 2 halves the size.

**Example, what each encoder gets from Green-Hat Guy:**
- BACK encoder: the cap from behind, the back of the jacket, no face.
- LEFT encoder: the face from the side, the bow tie, the overalls.
- RIGHT encoder: the same from the other side.
- FRONT encoder: an empty seat, so there is nothing to describe. That is expected.

**Why we keep it:** the encoders are already strong (and sized for sprites by the authors). The weak point
is how the 4 descriptions are **combined**, which is where our changes go.

---

### 4.4 Step 4: Join the 4 descriptions `KEPT (now followed by attention)`

**Before:** the 4 summaries (each 4 x 4 x 1024) are placed side by side (**concatenated**) into one
4 x 4 x 4096 block, processed by 2 convolution layers, and sent straight to the decoder.

```
 BACK summary  --+
 LEFT summary  --+--> join (4 x 4 x 4096) --> 2 conv layers ------------------> decoder
 FRONT summary --+
 RIGHT summary --+
```

**After:** the join is the same, but its output now passes through the new **attention** step first.

```
 ... --> join (4 x 4 x 4096) --> 2 conv layers --> [NEW] attention --> decoder
```

**Example:** the joined block holds everything about Green-Hat Guy: the cap (from all views), the bow tie
(from left and right), the back of the jacket (from the back).

**Why we keep it:** combining all views in one place is the core idea of CollaGAN ("collaborative").
What we improve is **how** the views are combined (next step).

---

### 4.5 Step 5: Cross-view attention `NEW (ours)`

#### What problem it solves

Each view shows some body parts and hides others:

![Visibility](docs/plan2_images/05_visibility.png)

| Body part | Back | Left | Right | Best source |
|---|---|---|---|---|
| Face, eyes | hidden | half | half | left + right |
| Bow tie | hidden | visible | visible | left + right |
| Back of the jacket | visible | hidden | hidden | back |
| Cap | visible | visible | visible | all views |

So, to draw a missing view, each part should come from the views that can **actually see it**.

#### Before: a fixed mix

In the original model, the views are combined by convolution layers. Their weights are learned during
training and are then **fixed**: the same mix is applied to **every character** and **every position**.
The model cannot decide, for one particular character, "for this spot, ignore the back view".

**The mistake this causes (reported in the paper):** generated **back** views sometimes show **faint face
details**. The left, front and right views all contain a face, and a fixed mix lets a little of it leak into
the back view, where no face should be visible.

The paper reports the mistake but does not explain its cause. **Our hypothesis** is that it comes from this
fixed mixing. Phase 2 tests whether attention reduces it.

#### After: attention decides the mix for each character and each position

**Attention** is a layer that, for every position of the image being built, computes **weights over the
views** from the actual content: how relevant is each view's information for this position, for this
character? The weights add up to 100% and are recomputed for every image.

Illustration (the percentages are made-up examples; the real ones are learned):

| Drawing | Position | Back | Left | Right | Result |
|---|---|---|---|---|---|
| the BACK | head | (missing view) | 5% | 5% | no face leaks in: the head is drawn from the back-of-head features |
| the FRONT | bow tie | 5% | 45% | 50% | red bow tie from the side views |
| the FRONT | cap | 34% | 33% | 33% | all views agree, so equal weights |

The missing view's seat is **masked** (given no weight), because it is empty.

#### Before vs after

| | Before (fixed mix) | After (attention) |
|---|---|---|
| How views are combined | the same learned mix for every image | weights computed per image and per position |
| Can it ignore a view for one part? | no | yes |
| Back view of a character | may show faint face details | face details should not leak |
| Cost | - | a small extra layer at 4 x 4, little extra memory and time |

**Example:** for Green-Hat Guy's front, the bow tie comes mostly from the left and right views, the cap from
all views, and nothing about the face is taken from the back view.

---

### 4.6 Step 6: The decoder draws the new view `KEPT`

**Before:** the decoder does the **opposite** of the encoders: it starts from the 4 x 4 summary and makes the
image **bigger step by step** (4 -> 8 -> 16 -> 32 -> 64 pixels). At every size, **skip connections** pass
the encoders' features of the same size directly to the decoder, so small details (eyes, buttons, outlines)
are not lost on the way down and up. The last layer outputs 4 channels (RGBA) through **tanh**, which keeps
the values between -1 and 1.

```
 ENCODERS (getting smaller)                        DECODER (getting bigger)
 64 x 64 features ------- skip connection -------> 64 x 64: finished sprite
 32 x 32 features ------- skip connection -------> 32 x 32: eyes, bow tie, buttons
 16 x 16 features ------- skip connection -------> 16 x 16: shapes and main colours
  8 x 8  features ------- skip connection ------->  8 x 8 : rough layout: head, body, legs
                 \                              /
                   4 x 4 joined summary (+ attention)
```

This shape (go down, come back up, with skip connections) is called a **U-Net**.

**After:** the decoder is unchanged. It now starts from the attention output, which should be a cleaner
summary.

**Example:** at 16 x 16 the decoder places a green area on top (cap) and a red area in the middle (bow tie).
At 32 x 32 the skip connections add the eyes and the buttons. At 64 x 64 the sprite is complete.

**Why we keep it:** U-Nets are the standard design for image-to-image tasks (Pix2Pix uses one too). Without
skip connections the sprites would come out blurry.

---

### 4.7 Step 7: Palette snap, exact colours `NEW (ours)`

**Before:** the decoder's output is the final answer. A neural network outputs smooth numbers, so it
produces **almost-right colours**: many slightly different greens instead of one exact green. Real pixel
art uses a small set of exact colours (a **palette**). The paper itself notes that its outputs use "many
variations of the same tones" instead of a small palette.

**After:** a simple step after the decoder, with no training:
1. Collect every colour used in the **given views**. This is the character's palette.
2. Replace every pixel of the output by the **nearest colour in that palette**.

![Palette snap](docs/plan2_images/06_palette_snap.png)

**Example (real numbers):** Green-Hat Guy's back, left and right views together use **50 colours**. In the
picture, the left image simulates a network output with small colour errors (798 different colours). After
the snap, every pixel is one of the 50 palette colours (49 are used), close to the real front (48 colours).

**Why it should help:** the output looks like real pixel art. It costs no training time. The paper
suggests the idea but does not test it, so we test it (Phase 2, run F).

---

### 4.8 The result

From the given views, the model outputs the missing view as a 64 x 64 RGBA sprite, with exact palette colours.

![Output preview](docs/output_preview.png)

*Planned output picture: given views | replica (Phase 1) | ours (Phase 2) | real. The empty cells are filled
with real results after training.*

---

## 5. How the model learns (training)

At the start the model's weights are random, so its drawings are noise. It learns by repeating one
**training step** about **240,000 times**. In each step it draws, gets a score from the **losses**
(numbers that are large when the drawing is wrong), and adjusts its weights to make the losses smaller.

### 5.1 One training step

1. Pick **4 training characters** (a **batch** of 4). *(NEW: sometimes mirror them, step 4.1.)*
2. For each, pick a random direction to hide (for example FRONT).
3. Sometimes hide **1 or 2 more** views too (60% of steps use 3 views, 30% use 2, 10% use 1), so the
   model also learns to work with less information.
4. The generator draws the hidden view.
5. The **losses** are computed (below).
6. The **generator** is updated to make its losses smaller.
7. The **critic** is updated to get better at telling real sprites from drawn ones.
8. *(NEW: the EMA copy of the generator is updated, section 5.4.)*

### 5.2 The losses (what the generator is scored on)

| Loss | What it compares | Weight | Status |
|---|---|---|---|
| **L1** | drawn view vs real view, pixel by pixel | x100 | KEPT |
| **Cycle L1** | views redrawn from the drawn view vs the real views | x10 | KEPT |
| **SSIM** | structure (edges, shapes) of the redrawn views vs the real ones | x10 | KEPT |
| **Adversarial** (LSGAN) | does the critic think the drawing is real? | x1 | KEPT (critic changed) |
| **Direction** | does the critic recognise the drawing's direction correctly? | x10 | KEPT |

#### L1 loss `KEPT`

The main loss: the average pixel difference between the drawn view and the real view. It has the largest
weight (x100), so it drives the drawing towards the correct answer.

**Example:** if the model draws Green-Hat Guy's bow tie orange instead of red, every orange pixel adds to the L1 loss.

#### The critic (discriminator) `CHANGED: patch critic + spectral norm`

The critic is a second network, trained together with the generator. It sees real sprites and drawn sprites
and answers two questions: **"real or drawn?"** and **"which direction is this?"** The generator is scored on
how well it fools the critic. As the critic gets better at spotting drawings, the generator has to draw more
realistic sprites. This generator-vs-critic setup is what **GAN** (Generative Adversarial Network) means,
and it is what keeps the results sharp instead of blurry.

**Before:** the critic reduces the whole 64 x 64 image to **one number** (1 x 1 output). A small error, for
example a wrong eye, can hide behind an otherwise good image.

**After:** the critic outputs a **grid of scores**, one per patch of about 16 x 16 pixels (a **patch critic**).
We also add **spectral normalisation**, which limits how fast the critic's weights can grow. That keeps the
critic from overpowering the generator and makes training more stable.

![Critic patches](docs/plan2_images/07_critic_patches.png)

**Example:** if Green-Hat Guy's eye is wrong, the old critic might still give 0.7 overall. The patch critic
gives that one patch 0.3, so the generator gets a signal at exactly that place.

**Why it should help:** sharper small details (important in pixel art, where single pixels matter) and
steadier training.

#### Cycle loss `KEPT`

If the drawn view is correct, the model should be able to **use it** to redraw the other views. So after
drawing the front, each known view is hidden in turn and redrawn from the other views, **including the drawn
front**. The redrawn views are compared with the real ones (L1 + SSIM).

![Cycle](docs/plan2_images/08_cycle.png)

**Example:** if the drawn front forgot the buttons on the overalls, the redrawn left view (which uses that
front) is worse too, and the cycle loss goes up.

**Why we keep it:** it forces the drawn view to contain **correct information**, not only something that
looks realistic.

### 5.3 Training details: before vs after

| Detail | Before (paper) | After (ours) | Why |
|---|---|---|---|
| Hide extra views | 3 / 2 / 1 views in 60% / 30% / 10% of steps | same | the model also works with fewer views |
| Forward replacer | in the cycle step, only the hidden view is replaced by the drawn one | same | the paper found this avoids characters with extra eyes |
| Hue shift + translation | 80% of examples | same | learn shapes and copy colours from the input |
| Mirror trick | not used | **NEW**: flip + swap left/right seats | more variety, left/right symmetry |
| EMA | not used: results come from the last trained weights | **NEW**: use a smoothed copy | steadier results (below) |
| Optimiser | Adam, learning rate 0.0001, constant, then linear decay to 0 | same | |
| Batch size, steps | 4, 240,000 | same | |

### 5.4 EMA (exponential moving average) `NEW (ours)`

**Before:** the weights change a little at every step. Some steps help and some hurt, so the quality
**wobbles** from step to step, and the final result depends on where training happens to stop.

**After:** we keep a **second copy** of the generator whose weights move only **0.1% of the way** towards the
trained weights at each step. This averages out the wobbles. The final results are produced with this copy.

![EMA](docs/plan2_images/10_ema.png)

**Example:** at one unlucky step, the trained generator may draw Green-Hat Guy's cap slightly purple. The EMA
copy changes so little per step that its cap stays green.

**Why it should help:** fewer random bad outputs, which usually improves FID. The cost is only some extra memory.

### 5.5 How we follow progress

Every 1,000 steps:
- **L1** on test characters (lower is better);
- **FID** every 10,000 steps (lower is better);
- a **preview image** of the same few test characters (given views | drawn | real), so improvement is visible;
- the weights with the **best score** are kept, not just the last ones.

---

## 6. Pix2Pix (the baseline) vs ours

![Pix2Pix vs ours](docs/plan2_images/09_pix2pix_vs_ours.png)

| | Pix2Pix | Ours (CollaGAN based) |
|---|---|---|
| Input | **1** view | **all** known views (3, 2 or 1) |
| Models needed | one per (input direction, output direction) pair | **one** model for all directions |
| Hidden parts | must guess what the single view does not show | can take each part from a view that shows it |

**More information leads to better drawings.** That is why CollaGAN beats Pix2Pix in the paper, and why our
upgrades aim to get closer to CollaGAN-3.

### Summary: kept vs new

| Part | Kept from the paper | New (ours) |
|---|---|---|
| 4 encoders + join + U-Net decoder with skip connections | yes | |
| Target label (one-hot planes) | yes | |
| Cross-view attention | | yes |
| Critic: real/drawn + direction | yes | |
| Critic: patch scores + spectral norm | | yes |
| L1, cycle, SSIM losses, hiding extra views, hue shift + translation | yes | |
| Mirror trick | | yes |
| EMA | | yes |
| Palette snap | | yes |
| Code | TensorFlow (authors) | PyTorch (written by us, same design) |

Every new part is tested **one at a time** in Phase 2 and kept only if the scores improve.

---

## 7. Phases

| Phase | Work | Done when | Report | Status |
|---|---|---|---|---|
| **0. Setup** | HPC + GPU, data loader, L1/FID code, match the paper's FID scale, model check | all checks pass | `reports/phase0/report.md` | **done** |
| **1. Replica** | train our PyTorch copy of the paper's model (240k steps) | close to the paper's CollaGAN-3, beats Pix2Pix | `reports/phase1/report.md` | next |
| **2. Upgrades** | add each new part one at a time (runs A-F, 120k steps each), keep what helps | best combination chosen | `reports/phase2/report.md` | to do |
| **3. Final** | train the best combination at full length, output gallery, demo (command line + web page), final report, PPT | all results and pictures in one place | `reports/final/report.md` | to do |

Phase 2 runs (each adds one part on top of the best so far):

| Run | Adds |
|---|---|
| A | nothing: replica at 120k steps (reference) |
| B | mirror trick |
| C | EMA |
| D | patch critic + spectral norm |
| E | cross-view attention |
| F | palette snap (applied after drawing, no training) |

---

## 8. What we will show

- **During training:** a preview image every 1,000 steps (given views | drawn | real).
- **After each phase:** picture grids for every direction, and every generated test sprite saved as a PNG.
- **At the end:**
  - a comparison picture: given views | replica | ours | real;
  - a **demo**: `generate.py` (command line), plus a simple **web page** where you upload 3 sprites,
    choose the missing direction and get the 4th;
  - a final report and a simple PPT (notes in `ppt.md`).

---

## 9. Hardware and time

| Item | Value |
|---|---|
| Training GPU | college HPC: NVIDIA RTX PRO 6000 Blackwell, `2g.48gb` slice (48 GB) |
| Speed (measured in Phase 0) | 48.5 ms per training step with bf16 + cuDNN benchmark + channels-last |
| One full training (240k steps) | about **3.2 hours** |
| One Phase 2 run (120k steps) | about **1.6 hours** |
| GPU memory used | about 3.2 GB |
| Laptop | writing code, reading results, the demo page; everything stored on D: |

Code goes laptop -> GitHub -> HPC (`git push`, `git pull`). Results come back with `scp`.

---

## 10. Folder layout

```
D:\Character_Sprite_Generation
|-- dataset\          14,202 characters x 4 directions (not in git)
|-- documents\        the papers (not in git)
|-- docs\             diagrams + plan2_images\
|-- src\              data.py, models.py, metrics.py, paper_fid.py, (losses.py, train.py, evaluate.py)
|-- jobs\             HPC job scripts (gpu_job.sh, cpu_job.sh)
|-- outputs\          results from the HPC (not in git)
|-- reports\phaseN\   one report per phase
|-- ppt\, ppt.md      presentation notes and images
|-- plan.md           original plan
|-- plan2.md          this file
`-- code_plan.md      step-by-step commands and progress tracker
```
