# Project Plan: Character Sprite Generation (Missing-Pose GAN)

## 1. The goal in one line

Give the model a game character seen from the **back, left and right**, and it draws the **missing front** (or any other missing side).

![What the output will look like](docs/output_preview.png)

## 2. What we must achieve

| Model | Average FID ↓ | Average L1 ↓ | Our target |
|---|---|---|---|
| Pix2Pix (paper) | 4.091 | 0.05273 | **must beat this** |
| StarGAN (paper) | 2.288 | 0.06577 | – |
| CollaGAN-1 / 2 (paper) | 8.393 / 4.277 | 0.06449 / 0.05035 | – |
| **CollaGAN-3 (paper)** | **1.508** | **0.04078** | **get as close as possible** |

↓ means lower is better. **L1** measures how different the pixels are from the real answer. **FID** measures how real the images look.

> **Baseline decision:** we do **not** retrain Pix2Pix. We use the paper's published numbers (above) as the baseline.
> **Note:** the GitHub repo has no FID code, so we write our own. **L1** is simple to compare with the paper. **FID** can shift slightly depending on how it is computed, so we follow the paper's setup as closely as we can and say so in the reports.

## 2b. Dataset

We use the **same dataset as the paper**, already in `dataset/`: all 5 sources combined, with the train/test split already done.

| Source | Style | Train chars | Test chars |
|---|---|---|---|
| `miscellaneous` | Mixed web sprites + assembled characters | 10,517 | 1,855 |
| `tiny-hero` | Tiny Hero (LPC) | 776 | 136 |
| `rpg-maker-vxace` | RPG Maker VX Ace | 347 | 61 |
| `rpg-maker-xp` | RPG Maker XP | 250 | 44 |
| `rpg-maker-2000` | RPG Maker 2000 | 184 | 32 |
| **Total** | | **12,074** | **2,128** |

- Each character has **4 images**, one per direction: `0-back`, `1-left`, `2-front`, `3-right`. The same file name in each folder is the same character. Total: 14,202 characters = 56,808 images.
- Every image is **64 × 64 PNG with transparency (RGBA)**.
- This matches the paper exactly (12,074 / 2,128, an 85% / 15% split), so our numbers are comparable with theirs.
- We **train** on all train folders together and **test** on all test folders together. Per-source scores are also reported, to show which art style is easiest or hardest.

## 3. How our model works: a simple story

![Architecture](docs/architecture.svg)

> **How to read this section.** Every step has three parts:
> - **🔙 BEFORE:** how the original model (the CollaGAN paper + GitHub repo) does it.
> - **🔜 AFTER:** how **our** model does it, and what we changed.
> - **🎨 EXAMPLE:** what that step means for our example character.
>
> `★ CHANGED` = we improved this step. `✔ KEPT` = we keep it as it is, and why.

### 3.0 The problem in everyday words

A game artist draws a character facing 4 directions: **back, left, front and right**. That is a lot of repeated work. Imagine the artist has already drawn 3 of them and is tired.

**We want a computer to draw the 4th one.**

A good human artist would not draw the front from memory. They would **look at all 3 drawings they already have**:

- the **back** shows the hair and the cape,
- the **left** and **right** show the face from the side, the nose and the scarf,
- **together** they tell you almost everything about how the front should look.

Our model does exactly that. It **looks at every drawing it has, at the same time**, and then draws the missing one.

Pix2Pix, the old method, looks at **only one** drawing, so it has to guess a lot more. That is the main reason we expect to win.

---

### 3.1 The whole journey on one page

**🔙 BEFORE (original CollaGAN):**

```
 3 drawings ──► sticky ──► 4 readers ──► mixer ──────────────────────► painter ──────────────────► new front
 + 1 blank      note                                                                               (colours a bit muddy)
```

**🔜 AFTER (ours), with the two new boxes marked ★:**

```
 3 drawings ──► sticky ──► 4 readers ──► mixer ──► ★ VIEWS TALK ──► painter ──► ★ PALETTE SNAP ──► new front
 + 1 blank      note                              (attention)                   (clean colours)    (crisp pixel art)
    ▲
    └── ★ during practice: mirror trick doubles the examples
```

Behind the scenes, two more things change during **training**: a ★ stricter critic that grades small patches, and an ★ averaged artist (EMA). Both are explained in section 3b.

Our example character is **"Green-Hat Guy"**, a real sprite from the test set: a green hat, a red scarf with white dots, a brown jacket and blue overalls. We follow him through every step.

---

### 3.2 Step 1: The input (3 drawings + 1 blank) `★ CHANGED (during training only)`

**What a picture looks like to a computer:** a grid of **64 × 64 dots** (pixels). Each dot has **4 numbers**: how much **red**, **green** and **blue**, and how **see-through** it is. So one picture = 64 × 64 × 4 = **16,384 numbers**.

**🔙 BEFORE:** the model gets 4 "seats", one per direction. The 3 drawings we have go in their seats, and the missing one is a **blank sheet** (all zeros). During practice, the original adds variety only by **recolouring** characters and **shifting** them a little.

```
     BACK          LEFT          RIGHT         FRONT
   +-------+     +-------+     +-------+     +-------+
   |  ___  |     |  ___  |     |  ___  |     |       |
   | [___] |     | [___] |     | [___] |     |   ?   |
   | (   ) |     | ( o>  |     |  <o ) |     | blank |
   | /###\ |     | /##>  |     |  <##\ |     |       |
   |  | |  |     |  | |  |     |  | |  |     |       |
   +-------+     +-------+     +-------+     +-------+
     have          have          have         MISSING
```

**🔜 AFTER:** the input stays the same when we **use** the model. But during **practice** we add the ★ **mirror trick**: we flip the character like a mirror. The LEFT drawing, flipped, becomes a RIGHT drawing, and vice versa. So we **swap** their seats.

```
   ORIGINAL character (scarf knot on HIS left side = "*")

      BACK      LEFT      FRONT     RIGHT
      ___       ___       ___       ___
     [___]     [___]     [___]     [___]
     (   )     ( o>      (o o)      <o )
     /#*#\     /#*>      /*~#\      <##\
      | |       | |       | |       | |

                   |  flip every picture like a mirror
                   v

   MIRRORED character (knot now on the OTHER side), a new practice example

      BACK      LEFT      FRONT     RIGHT
      ___       ___       ___       ___
     [___]     [___]     [___]     [___]
     (   )     ( o>      (o o)      <o )
     /#*#\     /##>      /#~*\      <*#\
      | |       | |       | |       | |
                 ^                    ^
      the flipped RIGHT picture   the flipped LEFT picture
      goes in the LEFT seat       goes in the RIGHT seat
```

**🎨 EXAMPLE:** Green-Hat Guy has his scarf knot slightly on his left side. The mirrored version has it on his right side. To the model, this is a **new character** it can practise on. **12,074 characters become 24,148 practice examples, at no cost.**

**Why it helps:** more practice examples mean the model memorises less and generalises more, so it does better on characters it has never seen.

---

### 3.3 Step 2: The sticky note "draw FRONT" `✔ KEPT`

**🔙 BEFORE:** the wanted direction is written as 4 numbers, with a **1** in the wanted position:

```
   (back, left, FRONT, right)
        [ 0,   0,   1,    0 ]   ← "the 1 is on FRONT"
```

This note is stuck onto **every** picture, as 4 extra layers covering the whole image. So each picture becomes 64 × 64 × **8** numbers (4 for colour + 4 for the note).

**The same note goes on all 4 pictures.** The note does **not** say "this picture is the back". It says "**the one we want is the FRONT**":

```
   BACK picture   + note [0, 0, 1, 0]  ──► Reader 1
   LEFT picture   + note [0, 0, 1, 0]  ──► Reader 2      ← same note
   RIGHT picture  + note [0, 0, 1, 0]  ──► Reader 3      ← same note
   FRONT (blank)  + note [0, 0, 1, 0]  ──► Reader 4      ← same note
```

**How the 4 numbers become 4 layers:** each number is copied into every pixel of its own 64×64 layer:

```
   layer "back?"   layer "left?"   layer "FRONT?"   layer "right?"
   0 0 0 0 ...     0 0 0 0 ...     1 1 1 1 ...      0 0 0 0 ...
   0 0 0 0 ...     0 0 0 0 ...     1 1 1 1 ...      0 0 0 0 ...
   ...             ...             ...              ...
   (all zeros)     (all zeros)     (all ones)       (all zeros)
```

**So how does the model know which picture is which?** By its **seat**. Picture 1 always goes to Reader 1, which always gets the BACK. Each reader has its own weights and learns its own direction. The note only answers the other question: **"what should we draw?"**

**Why put the note on every picture?** So every reader knows the goal **from the very first layer**. For example, when the goal is FRONT, the LEFT reader pays extra attention to the face side, because faces matter for a front view.

**🔜 AFTER:** **no change.**

**🎨 EXAMPLE:** to draw Green-Hat Guy's front, the note says `[0, 0, 1, 0]`. To draw his back instead, we only change the note to `[1, 0, 0, 0]`. The **same model** does both jobs.

**Why we keep it:** it is simple and it works. Thanks to this note, **one model handles all 4 directions**, while Pix2Pix needs 12 separate models.

---

### 3.4 Step 3: Four READERS study the drawings (encoders) `✔ KEPT`

Each of the 4 pictures gets its **own reader**. A reader is like a student taking notes: it looks at the picture, **zooms out step by step**, and writes down what it understood at each level.

**🔙 BEFORE:** this part has a history:

```
   CollaGAN paper (2019)       MDIGAN repo (2024)              OURS
   ─────────────────────       ──────────────────────          ──────────────
   8 small readers       ──►   4 readers, 4× bigger      ──►   same as repo
   6.5 million numbers         105 million numbers             (no change)
   128×128 photos              64×64 sprites
```

The repo's authors already improved this part: 4 bigger readers suited to sprites. We keep their version.

**🔜 AFTER:** **no change.** Each reader zooms out like this:

```
   ZOOM LEVEL     SIZE      WHAT THE READER NOTICES (for the LEFT drawing)
   ──────────     ─────     ──────────────────────────────────────────────
   close-up       64×64     single pixels, edges, outlines
   step back      32×32     small parts: an eye, a button, a shoe
   further        16×16     bigger parts: "green hat", "red scarf", "blue overalls"
   far            8×8       layout: "hat on top, scarf in the middle, legs at the bottom"
   very far       4×4       one summary: "a short man with a green hat and red scarf"
```

**🎨 EXAMPLE:** what each reader learns about Green-Hat Guy:
- **BACK reader:** "green hat from behind, brown jacket, no face visible."
- **LEFT reader:** "face pointing left, red scarf, a nose, blue overalls."
- **RIGHT reader:** "same as left but mirrored; the scarf has white dots."
- **FRONT reader:** sees a blank sheet → "nothing here". That is fine.

**Why we keep it:** the readers are already strong. Our improvements go where the views are **combined** (next steps), because that is where the original makes mistakes.

---

### 3.5 Step 4: The MIXER puts all notes together `✔ KEPT (but now feeds into attention)`

**🔙 BEFORE:** the 4 tiny summaries (each 4×4) are stacked side by side into one pile, processed by 2 layers, and then sent **straight to the painter**.

```
   BACK notes  ─┐
   LEFT notes  ─┤
   RIGHT notes ─┼──►  🗂️ MIXER (one pile) ──────────────────────► PAINTER
   FRONT notes ─┘
```

**🔜 AFTER:** the mixer itself is the same, but its output now goes through the ★ **attention** step before reaching the painter.

```
   BACK notes  ─┐
   LEFT notes  ─┤
   RIGHT notes ─┼──►  🗂️ MIXER (one pile) ──► ★ VIEWS TALK ──► PAINTER
   FRONT notes ─┘
```

**🎨 EXAMPLE:** the pile now holds everything about Green-Hat Guy: "green hat" (from all views), "red scarf" (from left and right), "brown jacket" (from back), and so on.

**Why we keep it:** collecting all views in one place is the key idea of CollaGAN ("collaborative" GAN). What we fix is **how** that pile is used (next step).

---

### 3.6 Step 5: The views TALK to each other (attention) `★ CHANGED: NEW STEP`

#### First: what is a "view"?

A **view** is simply **one drawing of the character from one direction**. Our character has 4 views:

```
   VIEW 1: BACK        VIEW 2: LEFT        VIEW 3: FRONT       VIEW 4: RIGHT
   (we see his back)   (he faces left)     (he faces us)       (he faces right)

       ___                 ___                 ___                 ___
      [___]  hat          [___]               [___]               [___]
      (   )  no face      ( o>  face          (o o) face          <o )  face
      /###\  jacket       /##>  scarf         /#~#\ scarf         <##\  scarf
       | |                 | |                 | |                 | |
```

Each view **shows some parts** of the character and **hides others**:

| Body part | BACK view | LEFT view | RIGHT view | Where to look for it |
|---|---|---|---|---|
| Face, eyes | ❌ hidden | ✅ half visible | ✅ half visible | LEFT + RIGHT |
| Scarf | ❌ hidden (only the knot) | ✅ visible | ✅ visible | LEFT + RIGHT |
| Back of the jacket | ✅ visible | ❌ hidden | ❌ hidden | BACK |
| Hat | ✅ visible | ✅ visible | ✅ visible | all of them |

So to draw a missing view, the model must **take each body part from the views that can actually see it**.

---

#### 🔙 BEFORE (no attention): one fixed recipe for everyone

In the original model, the notes from the views are combined by a **fixed recipe**. The recipe is learned during training, and **after that it never changes**. It is the **same for every character** and **the same for every spot in the picture**.

Think of a cook who always makes soup the same way:

```
   "Always use: 30% from BACK + 35% from LEFT + 35% from RIGHT"
         ↑ for the head, the scarf, the feet... for every character, every time
```

The recipe can't **look at this particular character** and decide "for **this** scarf, ignore the back view". It just blends.

**Why that is a problem, step by step:**

```
   Goal: draw the BACK view.   Available: LEFT, FRONT, RIGHT.

   The LEFT and RIGHT views have EYES in them.
   The BACK view should have NO eyes, since you can't see a face from behind.

   Fixed recipe: "take a bit of everything"
        → a little bit of the eyes from LEFT/RIGHT gets mixed in
        → result: a back view with FAINT EYES  ✗
```

```
   GENERATED BACK (before)          REAL BACK
         ___                           ___
        [___]                         [___]
        ( . . )  ← faint eyes ✗       (   )   ← no face ✓
        /###\                         /###\
         | |                           | |
```

The paper itself reports this mistake: generated back views show "the faint presence of details from the character's face". The paper doesn't say exactly why. **Our guess** is that the views are blended without checking whether each one can actually see that part. That is what attention is meant to fix. Phase 2 will test whether it really helps.

---

#### 🔜 AFTER (with attention): decide fresh for every character and every spot

With attention, **each spot of the drawing asks a question**, and the model **decides how much to trust each view, fresh every time**, by looking at the actual pictures.

Think of a detective asking witnesses. Each witness saw the person from a different side, and the detective trusts whoever **actually saw** the thing being asked about.

```
   Drawing the BACK. Spot: the head. Question: "Is there a face here?"

        LEFT  view → "I see eyes."               trust  5%   (can't be seen from behind → ignore)
        RIGHT view → "I see eyes."               trust  5%   (ignore)
        FRONT view → "I see eyes and a mouth."   trust  5%   (ignore)
        The model's knowledge of backs → "no face"  trust 85%

   → NO face on the back ✓  (the faint-eyes problem goes away)
```

```
   Drawing the FRONT. Spot: the middle. Question: "What does the scarf look like?"

        BACK  view → "I can't see a scarf."       trust  5%   (ignored)
        LEFT  view → "It's red."                  trust 45%
        RIGHT view → "Red with white dots."       trust 50%

   → a RED scarf WITH WHITE DOTS ✓
```

```
   Drawing the FRONT. Spot: the top. Question: "What's on the head?"

        BACK  view → "Green hat."                 trust 34%
        LEFT  view → "Green hat with a brim."     trust 33%
        RIGHT view → "Green hat with a brim."     trust 33%

   → all views agree, so they are trusted equally: a GREEN HAT ✓
```

---

#### Before vs after in one table

| | 🔙 Before (fixed recipe) | 🔜 After (attention) |
|---|---|---|
| How views are combined | Same blend every time | Decided fresh for every character and every spot |
| Can it ignore a view that can't see the part? | ❌ No | ✅ Yes |
| Back view of a character | May show faint eyes | No face |
| Everyday comparison | A cook who always uses the same soup recipe | A detective who trusts the witness who actually saw it |

**🎨 EXAMPLE:** for Green-Hat Guy's front, the scarf comes mostly from the left and right views, the hat from all views, and nothing about the face is taken from the back view.

**Note:** the trust numbers above (5%, 45%, ...) are **made-up examples** to show the idea. The real numbers are **learned automatically** during training; nobody sets them by hand. Attention is a small extra block in the middle of the model, so it adds only a little memory and training time.

---

### 3.7 Step 6: The PAINTER draws the new front (decoder) `✔ KEPT`

**🔙 BEFORE:** the painter does the **opposite** of the readers. It starts from the tiny summary and **zooms back in**, adding detail at every step. **Shortcut links** pass each reader's notes straight to the painter at the same zoom level, so fine details such as eyes and buttons are not lost.

```
   READERS (zooming out)                 PAINTER (zooming in)
   64×64 notes ─────────── shortcut ───────────► 64×64  finished sprite
   32×32 notes ─────────── shortcut ───────────► 32×32  eyes, scarf, buttons
   16×16 notes ─────────── shortcut ───────────► 16×16  shapes + main colours
    8×8  notes ─────────── shortcut ───────────►  8×8   rough blob: head, body, legs
                 ↘                         ↗
                   4×4 summary (mixer)
```

**🔜 AFTER:** the painter's design is **unchanged**. The only difference is that its 4×4 starting point now comes from the ★ attention step, so it starts from a **better-organised** summary.

```
                 ↘                         ↗
                   4×4 summary (mixer + ★ attention)   ← cleaner starting point
```

**🎨 EXAMPLE:** at 16×16 the painter places a green blob on top (hat) and a red band in the middle (scarf). At 32×32 the shortcut links add the eyes and the white dots on the scarf. At 64×64, Green-Hat Guy is finished.

**Why we keep it:** this U-shaped design (zoom out, zoom in, with shortcuts) is a proven design for image-to-image tasks; even Pix2Pix uses it. Without shortcuts the sprites would be blurry.

---

### 3.8 Step 7: Palette snap, cleaning the colours `★ CHANGED: NEW STEP`

**🔙 BEFORE (no clean-up):** the painter's output is the final answer. But a neural network works with smooth numbers, so it produces **"almost" colours**: a green that is slightly off, or a brown that is a bit too light. Real pixel art uses a **small set of exact colours**, so this looks muddy. The paper itself says its models use "many variations of the same tones instead of a small palette".

```
   BEFORE: zoom into the hat
   ┌──┬──┬──┬──┐
   │G1│G2│G1│G3│   G1, G2, G3 = three slightly different greens
   │G2│G1│G3│G1│   → looks noisy and muddy
   └──┴──┴──┴──┘
```

**🔜 AFTER (palette snap):**
1. Collect every colour used in the **input drawings**. That set is the character's **palette**.
2. Replace each pixel with the **closest colour from that palette**.

```
   AFTER: same hat, snapped to the palette
   ┌──┬──┬──┬──┐
   │G │G │G │G │   G = the exact green from the input drawings
   │G │G │G │G │   → crisp, clean pixel art
   └──┴──┴──┴──┘
```

**🎨 EXAMPLE:** Green-Hat Guy's palette is about 12 colours: hat green, scarf red, dot white, jacket brown, overalls blue, skin, black outline, and a few shades. Every pixel of the new front is snapped to one of those 12. The off-greens become the exact hat green.

**Why it helps:** the result looks like **real pixel art**. It runs **after** drawing, so it costs no training time. The paper suggests this idea but never tested it on this model, so we test it.

---

### 3.9 The result

```
     BACK     LEFT     RIGHT                                  FRONT (new!)
     ___      ___       ___                                    ___
    [___]    [___]     [___]                                  [___]
    (   )    ( o>       <o )    ──►  ★ our model ★  ──►       (o o)
    /###\    /##>       <##\                                  /#~#\
     | |      | |       | |                                    | |
```

From 3 drawings, the model drew the 4th: a green hat, a red scarf with white dots and blue overalls, all facing **front**, with clean palette colours.

---

## 3b. How the model LEARNS (training), step by step

Everything above describes the model **after** it has learned. At the start it knows **nothing**, and its drawings are random noise. It learns by **practising thousands of times and getting graded**, like a student.

### One practice round

Each round (we do about **240,000** rounds):

```
 ① Pick 4 random characters from the training set (a "batch").
        │      ★ NEW: sometimes mirror them (mirror trick, step 1)
 ② For each one, pick a random direction to hide (e.g. FRONT).
        │
 ③ Sometimes hide 1 or 2 MORE views as well (practice with less info).
        │
 ④ The model draws the hidden view.
        │
 ⑤ THREE TEACHERS grade the drawing (see below).
        │
 ⑥ The model adjusts its numbers a tiny bit to get a better grade next time.
        │      ★ NEW: the averaged artist (EMA) updates too
        └──► repeat
```

### The three teachers

```
                        ┌──────────────────────────────────────────┐
                        │  👩‍🏫 1. ANSWER KEY                         │
                        │  "Compare with the REAL front.            │
                        │   Every wrong pixel loses points."        │
                        ├──────────────────────────────────────────┤
  model's new FRONT ───►│  🧐 2. CRITIC                              │
                        │  "Does this look like REAL pixel art?     │
                        │   And is it really facing FRONT?"         │
                        ├──────────────────────────────────────────┤
                        │  🔁 3. CHECK-BACK                          │
                        │  "Use YOUR front to redraw the LEFT.      │
                        │   Does it match the real left?"           │
                        └──────────────────────────────────────────┘
```

---

#### Teacher 1: the answer key `✔ KEPT`

**🔙 BEFORE / 🔜 AFTER (same):** compares the drawing with the real image, pixel by pixel (**L1**), and checks that shapes and edges look similar (**SSIM**). This teacher's grade counts the most (×100).

**🎨 EXAMPLE:** if the model draws Green-Hat Guy's scarf orange instead of red, every orange pixel loses points.

**Why we keep it:** it is the main teacher that makes the drawing match the real answer.

---

#### Teacher 2: the critic (discriminator) `★ CHANGED`

The critic is a **second network** that trains alongside the artist. Its job is to **catch fakes**. It is shown real sprites and the model's drawings, mixed together, and answers: **"real or fake?"** and **"which direction is this facing?"** As the critic gets better at spotting fakes, the artist must get better at drawing. They push each other up, like two chess players. This "artist vs critic" game is what **GAN** (Generative Adversarial Network) means.

**🔙 BEFORE (one grade for the whole picture):** the original critic shrinks the whole 64×64 image down to **one single score**.

```
   ┌──────────────────┐
   │                  │
   │   whole sprite   │ ──►  ONE grade:  "7/10 real"
   │                  │
   └──────────────────┘
   A smudged eye can hide behind a good overall picture.
```

**🔜 AFTER (a grade for every small patch):** our critic gives a **separate grade to each small area**, about 16×16 pixels each:

```
   ┌────┬────┬────┬────┐
   │ 9  │ 9  │ 8  │ 9  │   ← hat: looks real
   ├────┼────┼────┼────┤
   │ 9  │ 3  │ 8  │ 9  │   ← "3" = this patch has a smudged eye ✗
   ├────┼────┼────┼────┤
   │ 8  │ 8  │ 9  │ 8  │   ← body: fine
   ├────┼────┼────┼────┤
   │ 9  │ 9  │ 9  │ 9  │   ← feet: fine
   └────┴────┴────┴────┘
   The artist knows EXACTLY where to fix things.
```

We also add ★ **spectral norm**, a "speed limit" on the critic so it cannot become too harsh too fast. Without it, the critic sometimes wins too easily, the artist stops learning, and training falls apart.

**🎨 EXAMPLE:** if Green-Hat Guy's eye is smudged, the old critic might still say "7/10, looks fine overall". The new critic says "**the patch with the eye** is wrong", so the artist learns to fix the eye.

**Why it helps:** sharper small details, which matters a lot in pixel art where every pixel counts, and steadier training.

---

#### Teacher 3: check-back (cycle) `✔ KEPT`

**🔙 BEFORE / 🔜 AFTER (same):** if the new front is truly correct, the model should be able to **use it** to redraw the other views:

```
   real BACK + real RIGHT + NEW FRONT  ──►  model draws LEFT  ──►  compare with the REAL left
   real LEFT + real RIGHT + NEW FRONT  ──►  model draws BACK  ──►  compare with the REAL back
   real BACK + real LEFT  + NEW FRONT  ──►  model draws RIGHT ──►  compare with the REAL right
```

**🎨 EXAMPLE:** if the new front forgot the white dots on the scarf, then redrawing the right view **from that front** also loses the dots, and the check-back teacher takes points off.

**Why we keep it:** it forces the model to put **real information** into its drawing, not just something that looks nice.

---

### Practice tricks: before vs after

| Trick | 🔙 Before | 🔜 After | Why |
|---|---|---|---|
| **Hide extra views** | 60% of rounds show 3 views, 30% show 2, 10% show 1 | ✔ same | Like a quiz where the teacher sometimes covers more pictures; the model also works with only 1–2 drawings |
| **Forward replacer** | During check-back, only the hidden view is replaced by the new drawing | ✔ same | Stops wrong-direction copying (the paper saw characters with too many eyes without it) |
| **Colour shift + small shift** | Randomly recolour and nudge characters | ✔ same | Learns **shapes**, not just colours |
| **Mirror trick** | ✗ not used | ★ flip + swap LEFT ↔ RIGHT | Twice the practice data, at no cost (see step 1) |
| **Averaged artist (EMA)** | ✗ not used: final results come from the last learning model | ★ keep a calm, averaged copy and use it for final results | See below |

#### The averaged artist (EMA) `★ CHANGED`

**🔙 BEFORE:** the model changes a little after **every** round. Some rounds it gets a bit better and some rounds a bit worse, so its quality **wobbles**. Whatever version you stop at is the one you get.

```
   quality
     ▲      /\    /\  /\      /\
     │  /\/  \/\/  \/  \/\/\/  \     ← learning model: wobbly
     │ /
     └──────────────────────────────► rounds
```

**🔜 AFTER:** we keep a **second copy** that moves **slowly**: each round it moves only 0.1% towards the learning model. It averages out the wobbles. We use this calm copy to make the final drawings.

```
   quality
     ▲          ______________________
     │      ___/                         ← averaged artist: smooth and steady
     │   __/
     │ _/
     └──────────────────────────────► rounds
```

**🎨 EXAMPLE:** on an unlucky round, the learning model might draw Green-Hat Guy's hat a bit purple. The averaged artist barely moves, so its hat stays green.

**Why it helps:** fewer random bad drawings, which usually gives a **better FID**. It costs only some extra memory.

### How we know it's getting better

Every 1,000 rounds we test the model on the **test set**, characters it has **never seen** during practice:
- **L1:** how different the pixels are from the real answer (lower is better).
- **FID:** how "real" the drawings look overall (lower is better).
- We save a **preview image** so we can see the progress with our own eyes.
- We keep the version with the **best score** (early stopping), not just the last one.

---

## 3c. Pix2Pix (the baseline) vs ours

```
 PIX2PIX:   LEFT ──► [ 1 reader → painter ] ──► FRONT
            • sees only ONE drawing
            • needs 12 separate models (left→front, back→front, right→front, ...)
            • if the scarf isn't visible in that one drawing, it has to GUESS

 OURS:      BACK  ─┐
            LEFT  ─┼─► [ 4 readers → mixer → ★attention → painter → ★palette snap ] ──► FRONT
            RIGHT ─┘
            • sees ALL the drawings it has
            • ONE model for every direction
            • still works with only 1 or 2 drawings
```

**More information leads to better drawings.** That is why we expect to beat Pix2Pix, and why our ★ upgrades should bring us close to CollaGAN-3.

### Summary: what's old, what's new

| Part | Old (paper + repo) | ★ New (ours) |
|---|---|---|
| 4 readers + mixer + painter + shortcut links | ✅ | |
| Sticky note (target direction) | ✅ | |
| Views talk to each other (attention) | | ★ |
| Critic: "real or fake?" + "which direction?" | ✅ | |
| Critic grades small patches + spectral norm | | ★ |
| Answer key, check-back, hide extra views, colour shift | ✅ | |
| Mirror trick | | ★ |
| Averaged artist (EMA) | | ★ |
| Palette snap | | ★ |
| Code in PyTorch (repo is TensorFlow) | | ★ (same design, new code) |

Each ★ upgrade is tested **one at a time** in Phase 2. We keep it only if the numbers improve.

## 4. Phases

```mermaid
flowchart LR
  P0[Phase 0<br/>Setup + data + metrics] --> P1[Phase 1<br/>CollaGAN replica]
  P1 --> P2[Phase 2<br/>Our upgrades + ablation]
  P2 --> P3[Phase 3<br/>Final results + demo]
```

| Phase | Work | Done when | Report |
|---|---|---|---|
| **0. Setup** | Python 3.11 venv on D:, test the GPU with the current driver, data loader (64×64 RGBA, 4 directions), L1 + FID code, image-grid viewer | GPU test passes; dataset loads; metrics run on real-vs-real images | `reports/phase0/report.md` |
| **1. CollaGAN replica** | The repo's model, rewritten in PyTorch | Beats Pix2Pix (paper numbers); CollaGAN-1/2/3 table | `reports/phase1/report.md` |
| **2. Our upgrades** | Add the ★ upgrades one by one, ablation table | Best combination chosen, close to CollaGAN-3 | `reports/phase2/report.md` |
| **3. Final** | Final model, full output gallery, `generate.py` demo (give it 1–3 sprites, it returns the missing one) | All numbers + pictures in one place | `reports/final/report.md` |

Every report uses simple language and includes: what we did, a diagram where it helps, a results table compared against the paper's Pix2Pix and CollaGAN-3, and example outputs (inputs → replica → ours → real).

## 5. Can we show the output? Yes

- **During training:** every 1,000 steps a preview image is saved (inputs | generated | real).
- **After each phase:** a gallery like the picture at the top, with the **?** cells filled in.
- **At the end:** `generate.py` takes your own sprites (1, 2 or 3 directions) and writes the missing direction as a PNG.

## 6. Hardware and storage

| Item | Status |
|---|---|
| GPU GTX 1660 Ti, 6 GB | Enough (the paper used a weaker GTX 1050) |
| NVIDIA driver 457.49 (CUDA 11.1) | **Not updating.** We use a PyTorch build for CUDA 11.x (CUDA 11 minor-version compatibility). This gets tested first in Phase 0. Fallback: PyTorch 1.10 + cu111 |
| RAM 16 GB, D: 531 GB free | Enough |
| C: 8 GB free | **Nothing goes on C:** |

**Everything stays on D:.** The venv lives in the project folder, and `TMP`, `TEMP`, `PIP_CACHE_DIR` and `TORCH_HOME` point to `D:\tmp`. Checkpoints, outputs and reports also stay inside `D:\Character_Sprite_Generation`.

**Estimated training time:** each model run about 1–2 h (no Pix2Pix training needed).

## 7. Planned folder layout

```
D:\Character_Sprite_Generation
├─ dataset\            (given: 14,202 characters × 4 directions)
├─ documents\          (the two papers)
├─ docs\               (diagrams for the plan)
├─ src\                (data.py, models\, losses.py, metrics.py, train_*.py)
├─ outputs\            (checkpoints, previews; git-ignored)
├─ reports\phaseN\     (report.md + images for each phase)
├─ generate.py         (demo)
└─ plan.md             (this file)
```
