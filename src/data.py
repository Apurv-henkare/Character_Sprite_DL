"""Dataset: pixel-art characters seen from 4 directions.

Folder layout (already in dataset/):
    dataset/<source>/<split>/<direction>/<id>.png
    source    : miscellaneous, rpg-maker-2000, rpg-maker-vxace, rpg-maker-xp, tiny-hero
    split     : train, test
    direction : 0-back, 1-left, 2-front, 3-right
The same <id>.png in the 4 direction folders is the same character.

One sample = tensor of shape (4 views, 4 channels RGBA, 64, 64), values in [-1, 1].
View order ("seats") is always: 0 back, 1 left, 2 front, 3 right.
Transparent pixels (alpha = 0) are set to all-zero RGBA before scaling (as in the repo),
so in [-1, 1] they become -1 in every channel.
"""
import os
import random
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

DIRECTIONS = ["0-back", "1-left", "2-front", "3-right"]
DIRECTION_NAMES = ["back", "left", "front", "right"]
SOURCES = ["miscellaneous", "rpg-maker-2000", "rpg-maker-vxace", "rpg-maker-xp", "tiny-hero"]
IMAGE_SIZE = 64
N_VIEWS = 4
LEFT, RIGHT = 1, 3


def default_root():
    """dataset/ folder next to src/."""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset")


def list_characters(root, split, sources=SOURCES):
    """Return [(source, file_name)] for every character that has all 4 directions.
    Also returns the characters that are missing a direction (should be empty)."""
    items, incomplete = [], []
    for src in sources:
        folders = [os.path.join(root, src, split, d) for d in DIRECTIONS]
        names = [set(f for f in os.listdir(p) if f.lower().endswith(".png")) for p in folders]
        complete = set.intersection(*names)
        everything = set.union(*names)
        incomplete += [(src, n) for n in sorted(everything - complete)]
        key = lambda n: (int(os.path.splitext(n)[0]) if os.path.splitext(n)[0].isdigit() else 10**9, n)
        items += [(src, n) for n in sorted(complete, key=key)]
    return items, incomplete


def load_views_uint8(root, split, source, name):
    """Load the 4 PNGs of one character -> uint8 array (4, 64, 64, 4) RGBA.
    Transparent pixels are set to all-zero."""
    views = []
    for d in DIRECTIONS:
        im = Image.open(os.path.join(root, source, split, d, name)).convert("RGBA")
        if im.size != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"{source}/{split}/{d}/{name} has size {im.size}, expected 64x64")
        a = np.asarray(im, dtype=np.uint8).copy()
        a[a[..., 3] == 0] = 0
        views.append(a)
    return np.stack(views)


def to_tensor(views_uint8):
    """uint8 (..., 64, 64, 4) -> float (..., 4, 64, 64) in [-1, 1].
    Works for one character (4, 64, 64, 4) and for a whole set (N, 4, 64, 64, 4)."""
    t = torch.from_numpy(views_uint8).movedim(-1, -3).float()
    return t / 127.5 - 1.0


def to_uint8(views):
    """float (..., 4, 64, 64) in [-1, 1] -> uint8 (..., 64, 64, 4). For saving images."""
    x = ((views.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return x.movedim(-3, -1).cpu().numpy()


# ----------------------------------------------------------------------------- augmentation
@dataclass
class AugmentConfig:
    prob: float = 0.8          # chance to augment a sample at all (repo: 0.8)
    hue: bool = True           # same random hue rotation for all 4 views
    max_hue: float = 0.5       # hue shift in [-0.5, 0.5] of the colour circle (repo: 0.5)
    translate: bool = True     # same random shift for all 4 views, character stays inside
    mirror: bool = False       # ★ NEW: flip horizontally + swap left/right seats (prob 0.5)


def hue_rotate(views, delta):
    """views: (4, 4, H, W) in [-1, 1]. Rotate the hue of RGB, keep alpha.
    Transparent pixels stay all -1."""
    rgb01 = (views[:, :3] + 1) / 2
    rgb01 = TF.adjust_hue(rgb01, delta)
    out = views.clone()
    out[:, :3] = rgb01 * 2 - 1
    transparent = views[:, 3:4] <= -1 + 1e-6
    out[:, :3] = torch.where(transparent, torch.full_like(out[:, :3], -1.0), out[:, :3])
    return out


def random_shift(views, rng):
    """Shift all 4 views by the same (dy, dx) so that every opaque pixel stays inside 64x64."""
    opaque = (views[:, 3] > -1 + 1e-6).any(dim=0)          # (H, W) union over the 4 views
    ys, xs = torch.nonzero(opaque, as_tuple=True)
    if len(ys) == 0:
        return views
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    dy = rng.randint(-y0, IMAGE_SIZE - 1 - y1)
    dx = rng.randint(-x0, IMAGE_SIZE - 1 - x1)
    if dy == 0 and dx == 0:
        return views
    out = torch.full_like(views, -1.0)
    H = W = IMAGE_SIZE
    src_y = slice(max(0, -dy), H - max(0, dy)); dst_y = slice(max(0, dy), H - max(0, -dy))
    src_x = slice(max(0, -dx), W - max(0, dx)); dst_x = slice(max(0, dx), W - max(0, -dx))
    out[..., dst_y, dst_x] = views[..., src_y, src_x]
    return out


def mirror_sample(views):
    """★ Mirror trick: flip every view left<->right, then swap the LEFT and RIGHT seats.
    (A left-facing sprite, mirrored, faces right.)"""
    flipped = torch.flip(views, dims=[-1])
    out = flipped.clone()
    out[LEFT], out[RIGHT] = flipped[RIGHT], flipped[LEFT]
    return out


def augment(views, cfg, rng=random):
    """rng: Python's `random` module by default. PyTorch's DataLoader gives every worker
    its own seed for `random`, so workers don't repeat each other's augmentations."""
    if rng.random() < cfg.prob:
        if cfg.hue:
            views = hue_rotate(views, rng.uniform(-cfg.max_hue, cfg.max_hue))
        if cfg.translate:
            views = random_shift(views, rng)
    if cfg.mirror and rng.random() < 0.5:
        views = mirror_sample(views)
    return views


# ----------------------------------------------------------------------------- dataset
class SpriteDataset(Dataset):
    """All characters of one split. Images are pre-loaded into RAM as uint8
    (train set: 12,074 x 4 x 64 x 64 x 4 bytes ~ 0.8 GB), so training never waits for disk."""

    def __init__(self, split, root=None, sources=SOURCES, augment_cfg=None, verbose=True):
        assert split in ("train", "test")
        self.root = root or default_root()
        self.split = split
        self.items, self.incomplete = list_characters(self.root, split, sources)
        self.augment_cfg = augment_cfg
        if verbose:
            print(f"[data] loading {split}: {len(self.items)} characters into RAM ...", flush=True)
        self.data = np.stack([load_views_uint8(self.root, split, s, n) for s, n in self.items])
        self.sources = [s for s, _ in self.items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        views = to_tensor(self.data[i])
        if self.augment_cfg is not None:
            views = augment(views, self.augment_cfg)
        return views

    def source_counts(self):
        out = {}
        for s in self.sources:
            out[s] = out.get(s, 0) + 1
        return out
