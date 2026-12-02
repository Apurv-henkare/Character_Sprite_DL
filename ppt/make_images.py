"""Draws the slide images for ppt.md with Pillow only. Output: D:/Character_Sprite_Generation/ppt/images/"""
import os
import shutil
from PIL import Image, ImageDraw, ImageFont

ROOT = "D:/Character_Sprite_Generation"
DS = f"{ROOT}/dataset"
OUT = f"{ROOT}/ppt/images"
os.makedirs(OUT, exist_ok=True)
DIRS = ["0-back", "1-left", "2-front", "3-right"]
NAMES = ["Back", "Left", "Front", "Right"]

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#008a17"
F = "C:/Windows/Fonts/"


def font(size, bold=False):
    return ImageFont.truetype(F + ("arialbd.ttf" if bold else "arial.ttf"), size)


def checker(w, h, s=8):
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    for y in range(0, h, s):
        for x in range(0, w, s):
            if (x // s + y // s) % 2:
                d.rectangle([x, y, x + s - 1, y + s - 1], fill="#ececec")
    return im


def sprite(source, idx, view, scale=3):
    im = Image.open(f"{DS}/{source}/test/{DIRS[view]}/{idx}.png").convert("RGBA")
    im = im.resize((64 * scale, 64 * scale), Image.NEAREST)
    bg = checker(im.width, im.height).convert("RGBA")
    bg.alpha_composite(im)
    return bg.convert("RGB")


def text_c(d, xy, s, f, fill=INK):
    w = d.textlength(s, font=f)
    d.text((xy[0] - w / 2, xy[1]), s, font=f, fill=fill)


def arrow(d, x0, y, x1, color="#374151", w=4):
    d.line([x0, y, x1 - 14, y], fill=color, width=w)
    d.polygon([(x1, y), (x1 - 16, y - 10), (x1 - 16, y + 10)], fill=color)


# ---------------------------------------------------------------- 1. problem
def problem():
    S = 192
    W, H = 1560, 500
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    d.text((40, 28), "The problem: draw the missing view of a character", font=font(36, True), fill=INK)
    d.text((40, 78), "Example: test character from RPG Maker XP. Back, left and right are given; the front is missing.",
           font=font(22), fill=INK2)
    x, y = 40, 150
    for v in [0, 1, 3]:
        im.paste(sprite("rpg-maker-xp", 10, v), (x, y))
        d.rectangle([x - 1, y - 1, x + S, y + S], outline="#9ca3af", width=2)
        text_c(d, (x + S / 2, y + S + 12), NAMES[v] + " (given)", font(22))
        x += S + 24
    # missing
    d.rectangle([x, y, x + S, y + S], fill="#f3f4f6", outline="#9ca3af", width=2)
    text_c(d, (x + S / 2, y + S / 2 - 40), "?", font(80, True), fill="#9ca3af")
    text_c(d, (x + S / 2, y + S + 12), "Front (missing)", font(22))
    x += S + 20
    arrow(d, x, y + S / 2, x + 70)
    x += 80
    d.rounded_rectangle([x, y + 46, x + 170, y + S - 46], radius=14, fill="#fff1e0", outline=ORANGE, width=3)
    text_c(d, (x + 85, y + S / 2 - 30), "Our", font(26, True))
    text_c(d, (x + 85, y + S / 2 + 2), "model", font(26, True))
    x += 180
    arrow(d, x, y + S / 2, x + 70)
    x += 80
    im.paste(sprite("rpg-maker-xp", 10, 2), (x, y))
    d.rectangle([x - 1, y - 1, x + S, y + S], outline=GREEN, width=4)
    text_c(d, (x + S / 2, y + S + 12), "Front (goal)", font(22, True), fill=GREEN)
    d.text((40, 440), "Green box: the real front, i.e. what a perfect model would draw. Our model's real output comes in Phase 1-3.",
           font=font(20), fill=INK2)
    im.save(f"{OUT}/01_problem.png")


# ---------------------------------------------------------------- 2. dataset samples
def samples():
    S = 128
    picks = [("rpg-maker-xp", 10), ("rpg-maker-2000", 5), ("rpg-maker-vxace", 7),
             ("tiny-hero", 12), ("miscellaneous", 100), ("miscellaneous", 400)]
    W = 60 + 4 * (S + 16) + 260
    H = 110 + len(picks) * (S + 14)
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    d.text((30, 20), "Dataset: every character is drawn from 4 directions", font=font(28, True), fill=INK)
    for i, n in enumerate(NAMES):
        text_c(d, (40 + i * (S + 16) + S / 2, 70), n, font(20, True))
    for r, (src, idx) in enumerate(picks):
        y = 100 + r * (S + 14)
        for v in range(4):
            x = 40 + v * (S + 16)
            im.paste(sprite(src, idx, v, scale=2), (x, y))
            d.rectangle([x - 1, y - 1, x + S, y + S], outline="#d1d5db")
        d.text((40 + 4 * (S + 16) + 6, y + S / 2 - 12), src, font=font(20), fill=INK2)
    im.save(f"{OUT}/02_dataset_samples.png")


# ---------------------------------------------------------------- horizontal bar chart helper
def hbars(path, title, subtitle, rows, unit_fmt, color=BLUE, highlight=None, xmax=None):
    W, rowh = 1200, 62
    H = 150 + rowh * len(rows) + 40
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    d.text((40, 24), title, font=font(30, True), fill=INK)
    d.text((40, 68), subtitle, font=font(20), fill=INK2)
    lx, rx = 330, W - 170
    xmax = xmax or max(v for _, v in rows)
    top = 120
    d.line([lx, top - 8, lx, top + rowh * len(rows)], fill="#9ca3af", width=2)
    for i, (name, v) in enumerate(rows):
        y = top + i * rowh
        c = color if highlight is None or i == highlight else "#b6d5f8"
        x1 = lx + (rx - lx) * v / xmax
        d.rounded_rectangle([lx, y + 12, max(x1, lx + 6), y + rowh - 12], radius=4, fill=c)
        d.rectangle([lx, y + 12, lx + 4, y + rowh - 12], fill=c)
        w = d.textlength(name, font=font(22))
        d.text((lx - 16 - w, y + rowh / 2 - 13), name, font=font(22), fill=INK)
        d.text((x1 + 12, y + rowh / 2 - 13), unit_fmt(v), font=font(22, True), fill=INK)
    im.save(path)


def sources():
    rows = [("miscellaneous", 12372), ("tiny-hero", 912), ("rpg-maker-vxace", 408),
            ("rpg-maker-xp", 294), ("rpg-maker-2000", 216)]
    hbars(f"{OUT}/03_dataset_sources.png", "Characters per source (train + test)",
          "14,202 characters x 4 views = 56,808 images of 64 x 64 px.  Train 12,074 / test 2,128.",
          rows, lambda v: f"{v:,}")


def speed():
    rows = [("fp32 (normal)", 8.9), ("TF32", 5.5), ("bf16 + benchmark", 3.5), ("bf16 + bench + ch_last", 3.2)]
    hbars(f"{OUT}/08_speed.png", "Time for one full training run (240k steps)",
          "RTX PRO 6000 Blackwell, 2g.48gb slice, batch 4. Lower is better. Same model, same results.",
          rows, lambda v: f"{v} h", highlight=3)


# ---------------------------------------------------------------- grouped bars (2 series)
def grouped(path, title, subtitle, cats, a, b, la, lb, fmt, ymax):
    W, H = 1200, 620
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    d.text((40, 24), title, font=font(30, True), fill=INK)
    d.text((40, 68), subtitle, font=font(20), fill=INK2)
    # legend
    lx = 40
    for c, lab in [(BLUE, la), (ORANGE, lb)]:
        d.rounded_rectangle([lx, 110, lx + 22, 132], radius=4, fill=c)
        d.text((lx + 32, 108), lab, font=font(20), fill=INK)
        lx += 50 + d.textlength(lab, font=font(20)) + 30
    x0, x1, y0, y1 = 110, W - 40, 160, H - 70
    for t in [i * 0.5 for i in range(int(ymax / 0.5) + 1)]:
        y = y1 - (y1 - y0) * t / ymax
        d.line([x0, y, x1, y], fill=GRID, width=1)
        s = fmt(t)
        d.text((x0 - 12 - d.textlength(s, font=font(16)), y - 9), s, font=font(16), fill=INK2)
    d.line([x0, y1, x1, y1], fill="#9ca3af", width=2)
    gw = (x1 - x0) / len(cats)
    bw = gw * 0.3
    for i, cat in enumerate(cats):
        cx = x0 + gw * (i + 0.5)
        for j, (vals, c) in enumerate([(a, BLUE), (b, ORANGE)]):
            v = vals[i]
            bx = cx - bw - 2 if j == 0 else cx + 2
            top = y1 - (y1 - y0) * v / ymax
            d.rounded_rectangle([bx, top, bx + bw, y1], radius=4, fill=c)
            d.rectangle([bx, y1 - 6, bx + bw, y1], fill=c)
            s = fmt(v)
            text_c(d, (bx + bw / 2, top - 26), s, font(18, True))
        text_c(d, (cx, y1 + 12), cat, font(22, True))
    im.save(path)


def calibration():
    grouped(f"{OUT}/07_calibration_fid.png",
            "Same model, same score: our FID scale = the paper's",
            "Authors' trained CollaGAN-3 on our 2,128 test characters. Paper-style FID, lower is better.",
            ["Back", "Left", "Front", "Right", "Average"],
            [2.115, 0.930, 1.841, 0.862, 1.437], [2.054, 1.037, 1.955, 0.987, 1.508],
            "Measured by us", "Paper", lambda v: f"{v:.3f}" if v not in (0, 0.5, 1, 1.5, 2, 2.5) else f"{v:.1f}", 2.5)


def targets():
    W, H = 1200, 560
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    d.text((40, 24), "Our target (numbers from the paper, lower is better)", font=font(30, True), fill=INK)
    panels = [("FID", [("Pix2Pix", 4.091), ("CollaGAN-3", 1.508), ("Ours", None)], 4.5, "{:.3f}"),
              ("L1", [("Pix2Pix", 0.05273), ("CollaGAN-3", 0.04078), ("Ours", None)], 0.06, "{:.5f}")]
    for p, (name, rows, ymax, f) in enumerate(panels):
        ox = 40 + p * 580
        d.text((ox, 90), name, font=font(26, True), fill=INK)
        x0, x1, y0, y1 = ox + 20, ox + 540, 150, H - 70
        d.line([x0, y1, x1, y1], fill="#9ca3af", width=2)
        gw = (x1 - x0) / 3
        for i, (lab, v) in enumerate(rows):
            cx = x0 + gw * (i + 0.5)
            bw = gw * 0.5
            if v is None:
                d.rectangle([cx - bw / 2, y0 + 120, cx + bw / 2, y1], outline=ORANGE, width=3)
                text_c(d, (cx, y0 + 200), "?", font(60, True), fill=ORANGE)
                text_c(d, (cx, y0 + 84), "Phase 1-3", font(18, True), fill=ORANGE)
            else:
                top = y1 - (y1 - y0) * v / ymax
                c = "#9ca3af" if lab == "Pix2Pix" else BLUE
                d.rounded_rectangle([cx - bw / 2, top, cx + bw / 2, y1], radius=4, fill=c)
                d.rectangle([cx - bw / 2, y1 - 6, cx + bw / 2, y1], fill=c)
                text_c(d, (cx, top - 28), f.format(v), font(20, True))
            text_c(d, (cx, y1 + 12), lab, font(20, True))
    d.text((40, H - 30), "Pix2Pix = baseline we must beat.  CollaGAN-3 = best model in the paper, we try to get close.",
           font=font(18), fill=INK2)
    im.save(f"{OUT}/04_targets.png")


# ---------------------------------------------------------------- workflow
def box(d, xy, title, lines, fill, outline):
    x0, y0, x1, y1 = xy
    d.rounded_rectangle(xy, radius=16, fill=fill, outline=outline, width=3)
    text_c(d, ((x0 + x1) / 2, y0 + 18), title, font(26, True))
    for i, s in enumerate(lines):
        text_c(d, ((x0 + x1) / 2, y0 + 62 + i * 30), s, font(20), fill=INK2)


def workflow():
    W, H = 1300, 440
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    d.text((40, 24), "Where the work happens", font=font(30, True), fill=INK)
    box(d, (40, 100, 380, 290), "Laptop", ["PyCharm, D: drive", "write code", "read results"], "#eef2f7", "#5b6b82")
    box(d, (480, 120, 800, 270), "GitHub", ["stores the code"], "#eef2f7", "#5b6b82")
    box(d, (900, 100, 1260, 290), "College HPC", ["RTX PRO 6000 GPU", "train + score", "(sbatch jobs)"],
        "#fff1e0", ORANGE)
    arrow(d, 380, 175, 478)
    text_c(d, (430, 140), "git push", font(18, True))
    arrow(d, 800, 175, 898)
    text_c(d, (850, 140), "git pull", font(18, True))
    # back arrow
    d.line([1080, 290, 1080, 380], fill="#374151", width=4)
    d.line([1080, 380, 210, 380], fill="#374151", width=4)
    d.line([210, 380, 210, 306], fill="#374151", width=4)
    d.polygon([(210, 292), (200, 310), (220, 310)], fill="#374151")
    text_c(d, (645, 392), "scp: scores, logs, images, models back to the laptop", font(20, True))
    im.save(f"{OUT}/06_workflow.png")


# ---------------------------------------------------------------- phases timeline
def phases():
    W, H = 1300, 300
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    d.text((40, 24), "Project progress", font=font(30, True), fill=INK)
    items = [("Phase 0", "Setup + checks", "DONE", GREEN),
             ("Phase 1", "Train replica", "next", "#9ca3af"),
             ("Phase 2", "Our upgrades", "to do", "#9ca3af"),
             ("Phase 3", "Final + demo + PPT", "to do", "#9ca3af")]
    n = len(items)
    xs = [140 + i * (W - 280) / (n - 1) for i in range(n)]
    y = 190
    d.line([xs[0], y, xs[-1], y], fill="#d1d5db", width=8)
    d.line([xs[0], y, (xs[0] + xs[1]) / 2, y], fill=GREEN, width=8)
    for x, (p, t, s, c) in zip(xs, items):
        d.ellipse([x - 26, y - 26, x + 26, y + 26], fill=c if s == "DONE" else "white", outline=c, width=6)
        if s == "DONE":
            d.line([x - 12, y, x - 3, y + 10, x + 13, y - 10], fill="white", width=6)
        text_c(d, (x, y - 90), p, font(26, True))
        text_c(d, (x, y - 56), t, font(20), fill=INK2)
        text_c(d, (x, y + 44), s, font(22, True), fill=c if s == "DONE" else INK2)
    im.save(f"{OUT}/09_progress.png")


problem(); samples(); sources(); targets(); workflow(); calibration(); speed(); phases()
shutil.copy(f"{ROOT}/reports/phase0/data_grid.png", f"{OUT}/05_augmentation_grid.png")
print("\n".join(sorted(os.listdir(OUT))))
