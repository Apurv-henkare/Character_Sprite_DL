# Presentation notes (for the final PPT)

> **What this file is:** the full story of our project, one section per slide, written so that
> **anyone** (a teacher, a classmate, or a new team member) can follow it without knowing deep learning.
>
> Each slide has three parts:
> - **On the slide:** the short points that go on the PowerPoint slide.
> - **Explained simply:** what is happening, in plain words, with examples from our project.
> - **Image:** the picture for the slide (all in `ppt/images/`).
>
> We add to this file after every phase. At the end of the project, it becomes the PowerPoint.
> To redraw the images after numbers change: `.venv\Scripts\python.exe ppt\make_images.py`
>
> **Last updated:** 2 December 2026, after Phase 0.

---

## Slide 1: Title

**On the slide**
- **Drawing the missing view of pixel-art game characters with deep learning**
- From 3 views of a character, the model draws the 4th
- Name, course, date

**Image:** `ppt/images/01_problem.png`

![problem](ppt/images/01_problem.png)

---

## Slide 2: Problem statement

**On the slide**
- In 2D games, every character is drawn from **4 directions**: back, left, front and right
- Game artists draw all 4 by hand
- **Problem:** given 3 views of a character, automatically draw the missing 4th view
- It must look like the **same character**: same colours, same clothes, same style, just facing another way

**Explained simply**

*What is a character sprite?*
In older-style 2D games (for example RPG Maker games), a character is a small picture made of pixels,
64 x 64 pixels in our data. When the player walks up, down, left or right, the game shows the character
from a different side. So for every character, an artist has to draw **4 pictures**:

```
  back      left      front     right
 (walking  (walking  (walking  (walking
   up)      left)     down)     right)
```

*What is the problem?*
Drawing all 4 views takes time, and all 4 must match exactly. If the hat is green in one view, it must be
green in all of them. Our project asks: **if an artist draws 3 of the views, can a computer draw the 4th one
for them?**

*Example from our data (the picture):*
We have a character with a green cap and blue overalls. We give the model his **back, left and right**
views. The **front** is missing. The model has to draw the front: the same green cap, the same face, the
same blue overalls, but now facing us. The green box shows the real front, which is the answer the model
should produce.

*Input and output, exactly:*
- **Input:** 3 known views (64 x 64 pixels each) + which direction is missing
- **Output:** 1 new picture, 64 x 64 pixels, of the missing direction
- Any direction can be the missing one: back, left, front or right.

*Why it matters:*
- It saves artists time: draw 3 views, get the 4th as a first draft.
- It is a real deep learning challenge: the model has to "imagine" parts it cannot see.

---

## Slide 3: Why this is hard

**On the slide**
- The missing view often shows **hidden parts** (from the back, the face is not visible)
- Pixel art is tiny (**64 x 64**), so one wrong pixel is easy to spot
- Colours and style must match the other 3 views exactly
- A blurry "average" picture looks bad

**Explained simply**
- **Hidden parts:** if the front is missing, the model never sees the face from the front. It must work it
  out from the side views (left and right show half of the face each).
- **Tiny pictures:** in a photo, a few wrong pixels do not matter. In pixel art, every pixel is placed by
  hand, so mistakes show.
- **Same character:** the model must copy the exact colours (for example the same red bow tie), not invent
  new ones.
- **Blur:** a simple model plays it safe and draws a blurry mix of possible answers. We need a sharp,
  clean result, which is why we use a GAN (explained on slide 8).

---

## Slide 4: The dataset

**On the slide**
- **14,202 characters**, each drawn from 4 directions = **56,808 images**
- Each image: 64 x 64 pixels, with transparent background
- 5 sources: RPG Maker 2000, RPG Maker XP, RPG Maker VX Ace, Tiny Hero, miscellaneous
- **Training set: 12,074 characters** (the model learns from these)
- **Test set: 2,128 characters** (never shown during training, used only to measure results)

**Explained simply**
- Each row in the picture is **one character** seen from 4 sides. The model sees thousands of such rows
  and learns how a character's back, sides and front relate to each other.
- The characters come from 5 different game styles, so the model learns many styles (small RPG Maker 2000
  characters, bigger detailed ones, and so on).
- **Train vs test:** we keep 2,128 characters aside. The model never sees them while learning. After
  training, we test it on these, like an exam with new questions. That shows whether it really learned,
  rather than memorising.
- We use exactly the same train/test split as the research paper, so our scores can be compared with theirs.

**Images:** `ppt/images/02_dataset_samples.png`, `ppt/images/03_dataset_sources.png`

![dataset samples](ppt/images/02_dataset_samples.png)
![dataset sources](ppt/images/03_dataset_sources.png)

---

## Slide 5: Data augmentation (making more variety)

**On the slide**
- **Hue shift:** the same character with new colours (a green cap becomes blue or purple)
- **Shift:** the character moved by a few pixels (all 4 views move together)
- Applied randomly during training, so the model rarely sees exactly the same picture twice

**Explained simply**
- If the model only ever saw a green cap, it might learn "caps are green". By recolouring characters, it
  learns to **copy whatever colour the input has**, which is the real skill we want.
- Moving the character a little teaches the model that the position in the frame can vary.
- These changes are applied to all 4 views of a character in the same way, so the views still match each other.

**Image:** `ppt/images/05_augmentation_grid.png` (top row: original characters; rows below: recoloured
and moved versions)

![augmentation](ppt/images/05_augmentation_grid.png)

---

## Slide 6: Our goal

**On the slide**
- We build on a research paper: *MDIGAN / CollaGAN for pixel-art characters* (arXiv 2409.10721)
- The paper compares models; two numbers matter for us:
  - **Pix2Pix** (simpler model, the baseline): FID 4.091, L1 0.05273 -> **we must beat this**
  - **CollaGAN-3** (the paper's best): FID 1.508, L1 0.04078 -> **we try to get close**
- For both scores, **lower is better**

**Explained simply**
- **Pix2Pix** is a well-known model that turns one picture into another. Here it only uses **one** input
  view, so it has less information. It is the "bar to beat".
- **CollaGAN** uses **all 3** known views together ("collaborative"), so it does better. It is the
  paper's best result.
- We don't retrain Pix2Pix ourselves. We use the numbers published in the paper.
- **Our plan:** first rebuild CollaGAN exactly (Phase 1), then add our own improvements (Phase 2), and show
  that the result beats Pix2Pix and comes close to, or even beats, CollaGAN-3.

**Image:** `ppt/images/04_targets.png` (the orange "?" is our model, still to come)

![targets](ppt/images/04_targets.png)

---

## Slide 7: How we measure "how good" a drawing is

**On the slide**
- **L1 (pixel difference):** how far each drawn pixel is from the real pixel, on average
- **FID (overall look):** how similar the drawn sprites look to real sprites, as a group
- Both are measured on the 2,128 test characters. **Lower = better**
- **Loss** = used during training (the model learns from it). **Metric** = used after training (we only read it)

**Explained simply**

*L1, pixel by pixel:*
Put the drawn front and the real front next to each other. For every pixel, measure the colour difference,
then take the average. Colours are stored as numbers from -1 to 1.
- L1 = 0 means a perfect copy.
- L1 = 0.04 means each pixel is off by 0.04 on average, i.e. very close.
- Example: the paper's best model has L1 = 0.04078.

*FID, the overall look:*
L1 can be fooled by a blurry picture that is "close on average". FID checks whether the drawings **look
like real sprites**. A trained image network (Inception) turns every sprite into 2,048 numbers that describe
its look (shapes, edges, colours). FID compares the drawn group with the real group. Small FID = they look
alike.

*Loss vs metric (two different jobs):*
```
 TRAINING: loss                            TESTING: metric
 on training characters, every step        on the 2,128 test characters, after training
 L1 + cycle + SSIM + critic                L1 and FID
 -> the model adjusts itself to            -> we compare with Pix2Pix and CollaGAN-3
    make the loss smaller
```
L1 appears in both places: as a **loss** it teaches the model; as a **metric** it measures the finished
model. FID is only a metric, because it needs thousands of images at once.

---

## Slide 8: How our model works (architecture)

**On the slide**
- **GAN** = two networks that learn against each other:
  - **Generator:** draws the missing view
  - **Critic:** judges "is this a real sprite or a drawn one?" and "which direction is it facing?"
- Generator parts:
  1. **4 encoders:** one per view; each studies its view and shrinks it from 64 px to a 4 px summary
  2. **Join:** puts what all encoders found together
  3. **Decoder:** builds the new 64 x 64 sprite back up, using details passed straight across from the encoders (skip connections)
- **Orange = our improvements** (Phase 2): cross-view attention, palette snap, plus training tricks

**Explained simply**

*The generator, step by step (missing front example):*
1. The back, left and right views go into their own encoders (the front's encoder gets an empty picture,
   plus a label saying "draw the front").
2. Each encoder turns its picture into a compact description: "green cap here, blue overalls there,
   brown hair, ...".
3. The descriptions are joined, so the model knows everything the 3 views show.
4. The decoder draws the front pixel by pixel. Skip connections pass small details (like the exact cap
   edge) directly from the encoders to the decoder, so they are not lost.

*The critic (the judge):*
The critic sees real sprites and drawn sprites and tries to tell them apart. The generator tries to fool
it. As both get better, the drawings become sharper and more realistic. That is how a GAN avoids blurry results.

*Our improvements (orange boxes), tested one by one in Phase 2:*
- **Cross-view attention:** lets the missing view "look at" the most useful pixels of the other views.
  For example, to draw the face in the front, it looks closely at the face seen in the left and right views.
- **Palette snap:** pixel art uses a small set of colours. After drawing, each pixel is snapped to the
  nearest colour that already exists in the given views, so no muddy in-between colours remain.
- **Training tricks:** a stricter critic that judges small patches of the image, a mirror trick (left and
  right are almost mirror images, which gives free extra examples), and EMA (keeping a smoothed average
  of the model for steadier results).

**Image:** `docs/architecture.svg` (grey = from the paper, orange = ours)

![architecture](docs/architecture.svg)

---

## Slide 9: Where the work runs

**On the slide**
- Training needs a strong GPU, so we use the **college HPC** (NVIDIA RTX PRO 6000 Blackwell)
- Code is written on the laptop, sent through GitHub, and run on the HPC
- Results (scores, images, trained models) are copied back to the laptop

**Explained simply**
- A laptop GPU would take days per training run, while the HPC GPU takes a few hours.
- **Flow:** write the code on the laptop -> `git push` to GitHub -> `git pull` on the HPC -> run it as a
  job -> copy the results back with `scp`.
- Jobs run in a queue (`sbatch`), so training keeps going even when the laptop is closed.

**Image:** `ppt/images/06_workflow.png`

![workflow](ppt/images/06_workflow.png)

---

## Slide 10: Phase 0, checking that our measuring is correct

**On the slide**
- **Issue:** the paper's FID numbers (1 to 4) were on a very different scale from normal FID (about 36)
- **Reason:** the authors' FID code scales the images in an unusual way, which makes every FID small
- **Fix:** we copied their exact FID code and tested it on **their own trained model**
- **Result:** we get the paper's numbers, so our measuring matches theirs

| | L1 | FID |
|---|---|---|
| Paper says (CollaGAN-3) | 0.04078 | 1.508 |
| We measured (same model, same test data) | **0.04078** (exact) | **1.437** (within 5%) |

**Explained simply**
- To compare our model with the paper's table, we must measure **exactly the way the paper does**.
  Otherwise it would be like comparing centimetres with inches.
- So we downloaded the authors' finished model, let it draw the missing views for all 2,128 test
  characters, and scored the results with our copy of their method.
- Same model + same data should give the same score. It does: L1 matches to 5 decimal places, and FID
  is within 5% (the small difference comes from newer software versions).
- **Why this matters:** when our own model gets, for example, FID 3.0, we can honestly say it beats
  Pix2Pix (4.091).
- We did **not** train anything here. We only borrowed the authors' model to test our measuring.

**Image:** `ppt/images/07_calibration_fid.png` (blue = measured by us, orange = paper)

![calibration](ppt/images/07_calibration_fid.png)

---

## Slide 11: Phase 0, model check and speed

**On the slide**
- We rebuilt the authors' model in PyTorch, layer by layer
- Same size as theirs, to the exact number:
  - generator **104,887,616** weights
  - critic **44,726,272** weights
- Speed-ups that do **not** change the results: bf16 numbers, cuDNN benchmark, channels-last layout
- One full training run: **8.9 h -> 3.2 h** (2.8x faster)

**Explained simply**
- The authors published the size of every layer of their model. Our copy has exactly the same number of
  weights (the values the model learns), which shows the structure is copied correctly.
- We also checked that the 4 encoders really are separate: changing only the left view changed only the
  left encoder.
- **Speed:**
  - **bf16** stores numbers with less precision (16 bits instead of 32). The GPU is much faster with it,
    and the pictures differ by less than one colour step.
  - **cuDNN benchmark** tries a few ways of computing each layer once and keeps the fastest.
  - **Channels-last** stores the image data in the order the GPU prefers.
- Training once takes about **3.2 hours** instead of 8.9, which lets us try more ideas in Phase 2.

**Image:** `ppt/images/08_speed.png`

![speed](ppt/images/08_speed.png)

---

## Slide 12: Progress so far

**On the slide**

| Phase | What happens | Status |
|---|---|---|
| 0 | Set up the GPU, check the data, check the scores, match the paper's scale, check the model | ✅ done |
| 1 | Train our copy of the paper's model (replica) and compare it with the paper | next |
| 2 | Add our improvements one at a time and keep what helps | to do |
| 3 | Train the final model, show results and pictures, demo, presentation | to do |

**Explained simply**
- **Phase 0** made sure every tool is correct before spending hours on training.
- **Phase 1** proves we can reproduce the paper's result.
- **Phase 2** is where our own ideas are added and tested fairly, one at a time.
- **Phase 3** puts it all together.

**Image:** `ppt/images/09_progress.png`

![progress](ppt/images/09_progress.png)

---

## Key words (for the audience)

| Word | Meaning in our project |
|---|---|
| Sprite | a small pixel-art picture of a character (64 x 64 pixels) |
| View / direction | back, left, front or right picture of a character |
| Model | the program that learns to draw the missing view |
| Training | showing the model thousands of examples so it improves |
| Test set | 2,128 characters kept aside to measure the model fairly |
| GAN | generator (draws) + critic (judges) learning against each other |
| Encoder / decoder | the part that studies the input / the part that draws the output |
| L1 | average pixel difference (lower = better) |
| FID | how real the drawings look as a group (lower = better) |
| Baseline | the result to beat (Pix2Pix) |
| Replica | our exact copy of the paper's model |
| GPU / HPC | the powerful graphics card / the college computer that has it |

---

## TO FILL IN LATER

### Slide: Phase 1, replica results *(after Phase 1)*
- Training curve (L1 / FID over the training steps)
- Replica vs paper table
- Pictures during training (step 1k, 50k, 240k), showing the model improving
- Replace the green "goal" box on slide 2 with what our model really draws

### Slide: Phase 2, what each improvement changes *(after Phase 2)*
- Table: runs A-F, FID and L1 for each improvement
- Before / after pictures

### Slide: Final results *(after Phase 3)*
- Table: Pix2Pix vs CollaGAN-3 vs ours (FID, L1)
- The same as a bar chart

### Slide: Output examples *(after Phase 3)*
- Grid: given views | replica | ours | real
- Good examples and failure cases (and why they fail)

### Slide: Demo *(after Phase 3)*
- Demo web page: upload 3 sprites, choose the missing direction, press Generate, get the 4th
- Screenshot of the page + a live demo during the presentation
- Command-line version: `generate.py`

### Slide: Conclusion and future work *(after Phase 3)*
