r"""Draws the pictures used in plan2.md, from REAL sprites of the test set (Pillow only).
Run from the project folder:   .venv\Scripts\python.exe docs\make_plan2_images.py
Output: docs/plan2_images/*.png
Example character: rpg-maker-xp, test, id 10 ("Green-Hat Guy").
"""
import math
import os
import random

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = os.path.join(ROOT, "dataset")
OUT = os.path.join(ROOT, "docs", "plan2_images")
os.makedirs(OUT, exist_ok=True)

DIRS = ["0-back", "1-left", "2-front", "3-right"]
NAMES = ["Back", "Left", "Front", "Right"]
SRC, IDX = "rpg-maker-xp", 10

INK, INK2 = "#191919", "#666666"
BLUE, ORANGE, GREEN, RED = "#257de0", "#f47230", "#008a17", "#dc3c3d"
FONTS = "C:/Windows/Fonts/"


def font(size, bold=False):
    return ImageFont.truetype(FONTS + ("arialbd.ttf" if bold else "arial.ttf"), size)


def load(view, src=SRC, idx=IDX):
    return Image.open(os.path.join(DS, src, "test", DIRS[view], f"{idx}.png")).convert("RGBA")


def checker(w, h, s=8):
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    for y in range(0, h, s):
        for x in range(0, w, s):
            if (x // s + y // s) % 2:
                d.rectangle([x, y, x + s - 1, y + s - 1], fill="#ececec")
    return im


def show(rgba, scale=3):
    big = rgba.resize((rgba.width * scale, rgba.height * scale), Image.NEAREST)
    bg = checker(big.width, big.height).convert("RGBA")
    bg.alpha_composite(big)
    return bg.convert("RGB")


def blank(size):
    im = Image.new("RGB", (size, size), "#f3f4f6")
    d = ImageDraw.Draw(im)
    tc(d, (size / 2, size / 2 - 42), "?", font(64, True), "#9ca3af")
    tc(d, (size / 2, size / 2 + 34), "all zeros", font(18), "#9ca3af")
    return im


def tc(d, xy, s, f, fill=INK):
    d.text((xy[0] - d.textlength(s, font=f) / 2, xy[1]), s, font=f, fill=fill)


def arrow(d, x0, y0, x1, y1, color="#374151", w=4):
    d.line([x0, y0, x1, y1], fill=color, width=w)
    ang = math.atan2(y1 - y0, x1 - x0)
    a, L = 0.45, 16
    d.polygon([(x1, y1), (x1 - L * math.cos(ang - a), y1 - L * math.sin(ang - a)),
               (x1 - L * math.cos(ang + a), y1 - L * math.sin(ang + a))], fill=color)


def frame(d, x, y, s, color="#9ca3af", w=2):
    d.rectangle([x - 1, y - 1, x + s, y + s], outline=color, width=w)


def title(d, t, sub=None):
    d.text((30, 20), t, font=font(30, True), fill=INK)
    if sub:
        d.text((30, 62), sub, font=font(19), fill=INK2)


# ------------------------------------------------------------------ 1. input: 4 seats
def input_seats():
    S, gap = 192, 34
    W, H = 30 + 4 * (S + gap) + 10, 430
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    title(d, "Model input: 4 seats, one per direction",
          "The 3 known views go in their seats. The missing seat (here FRONT) gets an empty image of zeros.")
    for v in range(4):
        x, y = 40 + v * (S + gap), 120
        tc(d, (x + S / 2, y - 30), f"seat {v}: {NAMES[v].upper()}", font(20, True))
        if v == 2:
            im.paste(blank(S), (x, y))
            frame(d, x, y, S, ORANGE, 4)
            tc(d, (x + S / 2, y + S + 14), "MISSING (to draw)", font(20, True), ORANGE)
        else:
            im.paste(show(load(v)), (x, y))
            frame(d, x, y, S)
            tc(d, (x + S / 2, y + S + 14), "known", font(20), INK2)
    d.text((40, 380), "Each image = 64 x 64 pixels x 4 numbers (red, green, blue, transparency), scaled to [-1, 1].",
           font=font(18), fill=INK2)
    im.save(os.path.join(OUT, "01_input_seats.png"))


# ------------------------------------------------------------------ 2. mirror trick
def mirror():
    S, gap = 192, 24
    W, H = 220 + 4 * (S + gap), 730
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    title(d, "Mirror trick (training only): flip, then swap LEFT and RIGHT",
          "A left-facing sprite, flipped, faces right. The result is a valid, different-looking character.")
    views = [load(v) for v in range(4)]
    flipped = [v.transpose(Image.FLIP_LEFT_RIGHT) for v in views]
    mirrored = [flipped[0], flipped[3], flipped[2], flipped[1]]   # swap left/right seats
    rows = [("Original", views, [None] * 4), ("Mirrored", mirrored, [None, "flipped RIGHT", None, "flipped LEFT"])]
    for r, (name, ims, notes) in enumerate(rows):
        y = 140 + r * (S + 150)
        d.text((30, y + S / 2 - 14), name, font=font(24, True), fill=INK)
        for v in range(4):
            x = 200 + v * (S + gap)
            if r == 0:
                tc(d, (x + S / 2, y - 32), NAMES[v], font(20, True))
            else:
                tc(d, (x + S / 2, y - 32), NAMES[v] + " seat", font(20, True))
            im.paste(show(ims[v], scale=3), (x, y))
            frame(d, x, y, S, ORANGE if notes[v] else "#9ca3af", 4 if notes[v] else 2)
            if notes[v]:
                tc(d, (x + S / 2, y + S + 10), notes[v], font(18, True), ORANGE)
    # arrow between rows
    arrow(d, 110, 140 + S + 20, 110, 140 + S + 130)
    d.text((130, 140 + S + 60), "flip every image left <-> right", font=font(18), fill=INK2)
    im.save(os.path.join(OUT, "02_mirror.png"))


# ------------------------------------------------------------------ 3. target label planes
def target_planes():
    S = 128
    W, H = 1300, 470
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    title(d, "Target label: which direction to draw (one-hot, 4 planes)",
          "Target = FRONT -> [0, 0, 1, 0]. Each number fills a whole 64 x 64 plane. The same 4 planes go with every view.")
    x, y = 40, 140
    im.paste(show(load(1), scale=2), (x, y))
    frame(d, x, y, S)
    tc(d, (x + S / 2, y + S + 12), "LEFT view", font(18, True))
    tc(d, (x + S / 2, y + S + 36), "4 channels (RGBA)", font(16), INK2)
    d.text((x + S + 26, y + S / 2 - 30), "+", font=font(48, True), fill=INK)
    x2 = x + S + 80
    for i, (n, val) in enumerate(zip(["back?", "left?", "FRONT?", "right?"], [0, 0, 1, 0])):
        px = x2 + i * (S + 16)
        d.rectangle([px, y, px + S, y + S], fill="white" if val else "#1f2937", outline="#9ca3af", width=2)
        tc(d, (px + S / 2, y + S / 2 - 22), str(val), font(36, True), INK if val else "white")
        tc(d, (px + S / 2, y + S + 12), f"plane '{n}'", font(18, True), ORANGE if val else INK)
        tc(d, (px + S / 2, y + S + 36), "all 1s" if val else "all 0s", font(16), INK2)
    xr = x2 + 4 * (S + 16) + 10
    d.text((xr, y + S / 2 - 30), "=", font=font(48, True), fill=INK)
    d.text((xr + 50, y + S / 2 - 34), "8 channels", font=font(26, True), fill=INK)
    d.text((xr + 50, y + S / 2 + 4), "into the LEFT", font=font(20), fill=INK2)
    d.text((xr + 50, y + S / 2 + 30), "encoder", font=font(20), fill=INK2)
    d.text((40, 400), "The SEAT tells the model which view an image is. The PLANES tell it which view to DRAW.",
           font=font(20, True), fill=INK)
    d.text((40, 430), "To draw the back instead, only the planes change to [1, 0, 0, 0]: one model for all 4 directions.",
           font=font(18), fill=INK2)
    im.save(os.path.join(OUT, "03_target_planes.png"))


# ------------------------------------------------------------------ 4. encoder resolution levels
def encoder_levels():
    S = 160
    levels = [(64, "64 x 64", "64 channels", "edges, outlines,\nsingle pixels"),
              (32, "32 x 32", "128 channels", "small parts:\neye, button, shoe"),
              (16, "16 x 16", "256 channels", "bigger parts:\nhat, scarf, overalls"),
              (8, "8 x 8", "512 channels", "layout: hat on top,\nlegs at the bottom"),
              (4, "4 x 4", "1024 channels", "summary of the\nwhole character")]
    W, H = 40 + len(levels) * (S + 70), 520
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    title(d, "One encoder: the image gets smaller, the description gets richer",
          "Illustration with the LEFT view. Real encoder outputs are feature maps (many channels), not pictures.")
    src = load(1)
    for i, (r, size, ch, what) in enumerate(levels):
        x, y = 40 + i * (S + 70), 130
        small = src.resize((r, r), Image.BOX)
        im.paste(show(small.resize((S, S), Image.NEAREST), scale=1), (x, y))
        frame(d, x, y, S)
        tc(d, (x + S / 2, y + S + 12), size + " px", font(20, True))
        tc(d, (x + S / 2, y + S + 40), ch, font(17), BLUE)
        for j, ln in enumerate(what.split("\n")):
            tc(d, (x + S / 2, y + S + 72 + j * 24), ln, font(17), INK2)
        if i < len(levels) - 1:
            arrow(d, x + S + 10, y + S / 2, x + S + 60, y + S / 2)
    d.text((40, 470), "Each step: 2 x (conv 3x3 + InstanceNorm + ReLU), then a 2x2 stride-2 conv halves the size.",
           font=font(18), fill=INK2)
    im.save(os.path.join(OUT, "04_encoder_levels.png"))


# ------------------------------------------------------------------ 5. who can see what
def visibility():
    S = 192
    W, H = 40 + 4 * (S + 30), 500
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    title(d, "Each view shows some parts and hides others",
          "To draw a missing view, each part should come from the views that can actually see it.")
    notes = [["hat: yes", "face: NO", "scarf: knot only", "jacket back: yes"],
             ["hat: yes", "face: half", "scarf: yes", "jacket back: NO"],
             ["hat: yes", "face: yes", "scarf: yes", "jacket back: NO"],
             ["hat: yes", "face: half", "scarf: yes", "jacket back: NO"]]
    for v in range(4):
        x, y = 40 + v * (S + 30), 120
        tc(d, (x + S / 2, y - 30), NAMES[v], font(20, True))
        im.paste(show(load(v), scale=3), (x, y))
        frame(d, x, y, S)
        for j, n in enumerate(notes[v]):
            col = RED if "NO" in n else INK
            tc(d, (x + S / 2, y + S + 14 + j * 26), n, font(17, "NO" in n), col)
    im.save(os.path.join(OUT, "05_visibility.png"))


# ------------------------------------------------------------------ 6. palette snap (real palette)
def palette_snap():
    rnd = random.Random(0)
    given = [load(0), load(1), load(3)]
    counts = {}
    for g in given:
        for p in g.get_flattened_data():
            if p[3] > 0:
                counts[p[:3]] = counts.get(p[:3], 0) + 1
    palette = sorted(counts, key=lambda c: -counts[c])
    real = load(2)
    # simulated network output: real front with small colour errors (what a network typically produces)
    noisy = real.copy()
    px = noisy.load()
    for yy in range(64):
        for xx in range(64):
            r, g, b, a = px[xx, yy]
            if a:
                px[xx, yy] = tuple(max(0, min(255, c + rnd.randint(-22, 22))) for c in (r, g, b)) + (a,)
    snapped = noisy.copy()
    sp = snapped.load()
    for yy in range(64):
        for xx in range(64):
            r, g, b, a = sp[xx, yy]
            if a:
                best = min(palette, key=lambda c: (c[0] - r) ** 2 + (c[1] - g) ** 2 + (c[2] - b) ** 2)
                sp[xx, yy] = best + (a,)

    def ncolors(img):
        return len({p[:3] for p in img.get_flattened_data() if p[3]})

    S = 192
    W, H = 1300, 640
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    title(d, "Palette snap: every pixel takes the nearest colour from the input views",
          "Real palette of Green-Hat Guy (from back, left, right). The noisy image simulates a network's 'almost right' colours.")
    # palette swatches
    d.text((30, 110), f"Palette from the 3 given views: {len(palette)} colours", font=font(20, True), fill=INK)
    sw = 26
    per_row = 40
    for i, c in enumerate(palette[:80]):
        x = 30 + (i % per_row) * (sw + 4)
        y = 145 + (i // per_row) * (sw + 4)
        d.rectangle([x, y, x + sw, y + sw], fill=c, outline="#d1d5db")
    y0 = 240
    items = [(noisy, f"network output (simulated)", f"{ncolors(noisy)} different colours", RED),
             (snapped, "after palette snap", f"{ncolors(snapped)} colours, all from the palette", GREEN),
             (real, "real front (answer)", f"{ncolors(real)} colours", INK)]
    for i, (img, lab, sub, col) in enumerate(items):
        x = 60 + i * (S + 230)
        im.paste(show(img, scale=3), (x, y0))
        frame(d, x, y0, S, col, 3)
        tc(d, (x + S / 2, y0 + S + 14), lab, font(20, True), col)
        tc(d, (x + S / 2, y0 + S + 42), sub, font(17), INK2)
        if i < 2:
            arrow(d, x + S + 40, y0 + S / 2, x + S + 190, y0 + S / 2)
            tc(d, (x + S + 115, y0 + S / 2 - 34), "snap" if i == 0 else "compare", font(18, True))
    d.text((30, 590), "Zoom in: the left image has many slightly different greens in the hat; after the snap there is one exact green.",
           font=font(18), fill=INK2)
    im.save(os.path.join(OUT, "06_palette_snap.png"))


# ------------------------------------------------------------------ 7. critic: one score vs patch scores
def critic():
    S = 256
    W, H = 1200, 470
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    title(d, "Critic: one score for the whole image (before) vs one score per patch (after)",
          "Illustration. Scores are made up; 1 = looks real, 0 = looks fake.")
    spr = show(load(2), scale=4)
    for k in range(2):
        x, y = 60 + k * 560, 120
        im.paste(spr, (x, y))
        frame(d, x, y, S)
        if k == 0:
            arrow(d, x + S + 20, y + S / 2, x + S + 110, y + S / 2)
            d.rounded_rectangle([x + S + 120, y + S / 2 - 36, x + S + 250, y + S / 2 + 36], radius=10,
                                fill="#eef2f7", outline="#5b6b82", width=2)
            tc(d, (x + S + 185, y + S / 2 - 16), "0.7", font(30, True))
            tc(d, (x + 128, y + S + 16), "BEFORE: one number (1 x 1 output)", font(19, True))
        else:
            scores = [[0.9, 0.9, 0.9, 0.9], [0.9, 0.3, 0.8, 0.9], [0.8, 0.8, 0.9, 0.8], [0.9, 0.9, 0.9, 0.9]]
            p = S // 4
            for r in range(4):
                for c in range(4):
                    bx, by = x + c * p, y + r * p
                    bad = scores[r][c] < 0.5
                    d.rectangle([bx, by, bx + p, by + p], outline=RED if bad else BLUE, width=4 if bad else 1)
                    t = f"{scores[r][c]:.1f}"
                    d.rectangle([bx + 3, by + 3, bx + 40, by + 24], fill="white")
                    d.text((bx + 6, by + 4), t, font=font(16, True), fill=RED if bad else BLUE)
            tc(d, (x + 128, y + S + 16), "AFTER: a 4 x 4 grid of scores", font(19, True))
            d.text((x + S + 30, y + 70), "The patch with a", font=font(19), fill=INK)
            d.text((x + S + 30, y + 96), "wrong eye gets 0.3,", font=font(19, True), fill=RED)
            d.text((x + S + 30, y + 122), "so the generator", font=font(19), fill=INK)
            d.text((x + S + 30, y + 148), "knows WHERE to fix.", font=font(19), fill=INK)
    im.save(os.path.join(OUT, "07_critic_patches.png"))


# ------------------------------------------------------------------ 8. cycle check
def cycle():
    S = 128
    W, H = 1340, 560
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    title(d, "Cycle check: use the drawn view to redraw a known view",
          "If the drawn FRONT is correct, the model can use it to redraw LEFT, and that must match the real LEFT.")

    def put(img, x, y, lab, col="#9ca3af", w=2, lc=INK):
        if img is None:
            im.paste(blank(S), (x, y))
        else:
            im.paste(show(img, scale=2), (x, y))
        frame(d, x, y, S, col, w)
        tc(d, (x + S / 2, y + S + 8), lab, font(17, True), lc)

    y1 = 120
    put(load(0), 30, y1, "back"); put(load(1), 170, y1, "left"); put(load(3), 310, y1, "right")
    put(None, 450, y1, "front ?", ORANGE, 3, ORANGE)
    arrow(d, 600, y1 + S / 2, 680, y1 + S / 2)
    d.text((610, y1 + S / 2 - 34), "draw", font=font(17, True), fill=INK)
    put(load(2), 700, y1, "drawn FRONT", BLUE, 4, BLUE)
    d.text((850, y1 + 40), "step 1 (forward):", font=font(19, True), fill=INK)
    d.text((850, y1 + 66), "loss = L1(drawn front, real front)", font=font(18), fill=INK2)

    y2 = 340
    put(load(0), 30, y2, "back"); put(None, 170, y2, "left ? (hidden)", ORANGE, 3, ORANGE)
    put(load(3), 310, y2, "right"); put(load(2), 450, y2, "drawn FRONT", BLUE, 4, BLUE)
    arrow(d, 600, y2 + S / 2, 680, y2 + S / 2)
    d.text((610, y2 + S / 2 - 34), "draw", font=font(17, True), fill=INK)
    put(load(1), 700, y2, "redrawn LEFT", GREEN, 4, GREEN)
    d.text((850, y2 + 40), "step 2 (cycle):", font=font(19, True), fill=INK)
    d.text((850, y2 + 66), "loss = L1(redrawn left, real left)", font=font(18), fill=INK2)
    d.text((850, y2 + 92), "(also for back and right)", font=font(18), fill=INK2)
    arrow(d, 764, y1 + S + 34, 520, y2 - 10, BLUE, 3)
    d.text((30, 520), "Images here are the real sprites, used as stand-ins for the model's output.", font=font(16), fill=INK2)
    im.save(os.path.join(OUT, "08_cycle.png"))


# ------------------------------------------------------------------ 9. Pix2Pix vs ours
def pix2pix_vs_ours():
    S = 128
    W, H = 1300, 520
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    title(d, "Pix2Pix (baseline) vs ours: how many views the model can use")
    # pix2pix
    x, y = 40, 130
    d.text((x, y - 36), "Pix2Pix: 1 input view", font=font(22, True), fill=INK)
    im.paste(show(load(1), scale=2), (x, y + 70)); frame(d, x, y + 70, S)
    tc(d, (x + S / 2, y + 70 + S + 8), "left", font(17, True))
    arrow(d, x + S + 16, y + 70 + S / 2, x + S + 80, y + 70 + S / 2)
    d.rounded_rectangle([x + S + 90, y + 100, x + S + 250, y + 170], radius=12, fill="#eef2f7", outline="#5b6b82", width=2)
    tc(d, (x + S + 170, y + 120), "1 encoder", font(18, True))
    arrow(d, x + S + 260, y + 70 + S / 2, x + S + 320, y + 70 + S / 2)
    im.paste(blank(S), (x + S + 330, y + 70)); frame(d, x + S + 330, y + 70, S)
    tc(d, (x + S + 330 + S / 2, y + 70 + S + 8), "front", font(17, True))
    for j, t in enumerate(["sees only ONE view", "separate model per (input, output) pair",
                           "must guess what that view hides"]):
        d.text((x, y + 260 + j * 28), "- " + t, font=font(18), fill=INK2)
    # ours
    x = 680
    d.text((x, y - 36), "Ours (CollaGAN based): all known views", font=font(22, True), fill=INK)
    for i, v in enumerate([0, 1, 3]):
        im.paste(show(load(v), scale=1).resize((80, 80), Image.NEAREST), (x, y + i * 92))
        frame(d, x, y + i * 92, 80)
    for i in range(3):
        arrow(d, x + 90, y + 40 + i * 92, x + 170, y + 136)
    d.rounded_rectangle([x + 175, y + 100, x + 365, y + 172], radius=12, fill="#fff1e0", outline=ORANGE, width=3)
    tc(d, (x + 270, y + 112), "4 encoders +", font(18, True))
    tc(d, (x + 270, y + 138), "join + decoder", font(18, True))
    arrow(d, x + 375, y + 136, x + 430, y + 136)
    im.paste(blank(S), (x + 440, y + 72)); frame(d, x + 440, y + 72, S, ORANGE, 3)
    tc(d, (x + 440 + S / 2, y + 72 + S + 8), "front", font(17, True))
    for j, t in enumerate(["sees ALL known views at once", "ONE model for all 4 directions",
                           "works with 3, 2 or 1 views"]):
        d.text((x, y + 290 + j * 28), "- " + t, font=font(18), fill=INK2)
    im.save(os.path.join(OUT, "09_pix2pix_vs_ours.png"))


# ------------------------------------------------------------------ 10. EMA (illustration)
def ema():
    W, H = 1100, 440
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    title(d, "EMA: a slowly averaged copy of the generator (illustration)",
          "Blue = the generator being trained (its quality wobbles). Orange = EMA copy (moves 0.1% per step): smoother.")
    x0, x1, y0, y1 = 80, W - 40, 110, H - 60
    d.line([x0, y1, x1, y1], fill="#9ca3af", width=2)
    d.line([x0, y0, x0, y1], fill="#9ca3af", width=2)
    d.text((x0 - 60, y0), "quality", font=font(16), fill=INK2)
    tc(d, ((x0 + x1) / 2, y1 + 18), "training steps", font(16), INK2)
    rnd = random.Random(3)
    pts, ema_pts, e = [], [], None
    n = 300
    for i in range(n):
        t = i / (n - 1)
        base = 1 - math.exp(-5 * t)
        q = base + 0.12 * math.sin(i * 0.9) * (0.3 + t) + rnd.uniform(-0.08, 0.08)
        e = q if e is None else e + 0.06 * (q - e)
        X = x0 + (x1 - x0) * t
        pts.append((X, y1 - (y1 - y0) * max(0, min(1.1, q)) / 1.15))
        ema_pts.append((X, y1 - (y1 - y0) * max(0, min(1.1, e)) / 1.15))
    d.line(pts, fill=BLUE, width=2)
    d.line(ema_pts, fill=ORANGE, width=4)
    d.line([x1 - 300, y1 - 70, x1 - 270, y1 - 70], fill=BLUE, width=3)
    d.text((x1 - 260, y1 - 80), "trained generator", font=font(17, True), fill=BLUE)
    d.line([x1 - 300, y1 - 40, x1 - 270, y1 - 40], fill=ORANGE, width=4)
    d.text((x1 - 260, y1 - 50), "EMA copy (used for results)", font=font(17, True), fill=ORANGE)
    im.save(os.path.join(OUT, "10_ema.png"))


for f in [input_seats, mirror, target_planes, encoder_levels, visibility, palette_snap, critic, cycle,
          pix2pix_vs_ours, ema]:
    f()
print("\n".join(sorted(os.listdir(OUT))))
