"""Phase 0 / check 0.6: does the dataset load correctly?

Run (no GPU needed, runs on the login node):
    python -m src.checks.check_data
Writes: outputs/checks/data_grid.png
"""
import os
import random
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.data import (SpriteDataset, AugmentConfig, SOURCES, DIRECTION_NAMES,
                      hue_rotate, random_shift, mirror_sample, to_uint8, to_tensor)

EXPECTED = {"train": 12074, "test": 2128}
OUT_DIR = os.path.join("outputs", "checks")
failures = []


def check(cond, msg):
    print(("  OK   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def line(title):
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


def checker(size, cell=8):
    c = Image.new("RGBA", (size, size), (255, 255, 255, 255))
    d = ImageDraw.Draw(c)
    for y in range(0, size, cell):
        for x in range(0, size, cell):
            if (x // cell + y // cell) % 2 == 0:
                d.rectangle([x, y, x + cell - 1, y + cell - 1], fill=(225, 225, 225, 255))
    return c


def save_grid(rows, path, scale=2, gap=6, group_gap=18):
    """rows: list of lists of view-groups; each group is a float tensor (4, 4, 64, 64)."""
    s = 64 * scale
    n_groups = len(rows[0])
    W = n_groups * (4 * s + 3 * gap) + (n_groups - 1) * group_gap + 2 * gap
    H = len(rows) * (s + gap) + gap + 24
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    titles = ["original (back, left, front, right)", "hue + shift (training augmentation)",
              "mirrored (left/right seats swapped)"]
    for g in range(n_groups):
        d.text((gap + g * (4 * s + 3 * gap + group_gap), 6), titles[g], fill="black")
    for r, groups in enumerate(rows):
        y = 24 + gap + r * (s + gap)
        for g, views in enumerate(groups):
            imgs = to_uint8(views)
            for v in range(4):
                x = gap + g * (4 * s + 3 * gap + group_gap) + v * (s + gap)
                tile = checker(s)
                tile.alpha_composite(Image.fromarray(imgs[v], "RGBA").resize((s, s), Image.NEAREST))
                canvas.paste(tile.convert("RGB"), (x, y))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    canvas.save(path)


def main():
    random.seed(42); torch.manual_seed(42)

    line("Loading")
    datasets = {}
    for split in ("train", "test"):
        t = time.perf_counter()
        datasets[split] = SpriteDataset(split)
        print(f"  {split}: loaded in {time.perf_counter() - t:.1f} s")

    line("Counts (characters, each = 4 images)")
    print(f"  {'source':18s} {'train':>7s} {'test':>7s}")
    tr, te = datasets["train"].source_counts(), datasets["test"].source_counts()
    for s in SOURCES:
        print(f"  {s:18s} {tr.get(s, 0):7d} {te.get(s, 0):7d}")
    print(f"  {'TOTAL':18s} {len(datasets['train']):7d} {len(datasets['test']):7d}")
    for split, ds in datasets.items():
        check(len(ds) == EXPECTED[split], f"{split} = {len(ds)} characters (expected {EXPECTED[split]})")
        check(len(ds.incomplete) == 0, f"{split}: {len(ds.incomplete)} characters missing a direction")
    check(len(datasets["train"]) * 4 + len(datasets["test"]) * 4 == 56808, "total images = 56,808")

    line("One sample")
    x = datasets["test"][0]
    print(f"  shape {tuple(x.shape)}  dtype {x.dtype}  min {x.min():.3f}  max {x.max():.3f}")
    print(f"  views (seats): {DIRECTION_NAMES}")
    check(tuple(x.shape) == (4, 4, 64, 64), "shape is (4 views, 4 channels RGBA, 64, 64)")
    check(x.min() >= -1 and x.max() <= 1, "values are in [-1, 1]")

    line("Whole test set")
    allx = to_tensor(datasets["test"].data.reshape(-1, 64, 64, 4))  # (N*4, 4, 64, 64)
    alpha = allx[:, 3]
    transparent = alpha <= -1 + 1e-6
    rgb_on_transparent = allx[:, :3].permute(1, 0, 2, 3)[:, transparent]
    print(f"  opaque pixels per image (avg): {(~transparent).float().sum((1, 2)).mean():.0f} of 4096")
    print(f"  distinct alpha values: {torch.unique(alpha).numel()}")
    check(bool((rgb_on_transparent <= -1 + 1e-6).all()), "transparent pixels are all -1 (RGBA zeroed)")
    check(bool(((~transparent).sum((1, 2)) > 0).all()), "no empty images")

    line("Augmentation")
    v = datasets["train"][5]
    h = hue_rotate(v, 0.3)
    check(torch.equal(h[:, 3], v[:, 3]), "hue rotation keeps transparency unchanged")
    changed = any(not torch.allclose(hue_rotate(datasets["train"][i], 0.3)[:, :3], datasets["train"][i][:, :3])
                  for i in range(20))
    check(changed, "hue rotation changes the colours")
    sh = random_shift(v, random.Random(1))
    check(int((sh[:, 3] > -1).sum()) == int((v[:, 3] > -1).sum()), "shift keeps the whole character inside 64x64")
    m = mirror_sample(v)
    check(torch.equal(m[1], torch.flip(v[3], dims=[-1])), "mirror: new LEFT = flipped old RIGHT")
    check(torch.equal(m[3], torch.flip(v[1], dims=[-1])), "mirror: new RIGHT = flipped old LEFT")
    check(torch.equal(mirror_sample(m), v), "mirror twice = original")
    aug_ds = SpriteDataset("test", augment_cfg=AugmentConfig(mirror=True), verbose=False)
    a = aug_ds[0]
    check(tuple(a.shape) == (4, 4, 64, 64) and a.min() >= -1 and a.max() <= 1, "augmented sample: shape + range OK")

    line("Picture")
    test = datasets["test"]
    idx = [0, 40, 400, 900, 1500, 2000]
    rows = []
    for i in idx:
        v = test[i]
        rows.append([v, random_shift(hue_rotate(v, 0.35), random.Random(i)), mirror_sample(v)])
    path = os.path.join(OUT_DIR, "data_grid.png")
    save_grid(rows, path)
    print(f"  saved {path}  (test characters {idx})")

    line("Result")
    if failures:
        print(f"RESULT: FAIL - {len(failures)} problem(s):")
        for f in failures:
            print("   -", f)
        sys.exit(1)
    print("RESULT: PASS - dataset loads correctly.")


if __name__ == "__main__":
    main()
