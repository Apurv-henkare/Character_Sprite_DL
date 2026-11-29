"""Calibration: run the AUTHORS' published model on our test set and score it with the
paper-style FID (src/paper_fid.py) and L1.

If we get about FID 1.5 and L1 0.041 (paper's CollaGAN-3), our paper-style ruler matches theirs,
and we can use it to compare OUR models with the paper's table.

Runs in the separate "tfcalib" environment (TensorFlow, CPU is fine):
    sbatch jobs/cpu_job.sh tfcalib src.calibrate_paper --model ~/mdigan-characters-model
Writes outputs/calibration/:
    results.json              all numbers
    author_fakes_3inputs.npy  the authors' model outputs, float16 (N, 4 targets, 64, 64, 4)
"""
import argparse
import json
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")      # CPU only: avoids GPU/driver issues with TF
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from PIL import Image
import tensorflow as tf

from src import paper_fid

DIRECTIONS = ["0-back", "1-left", "2-front", "3-right"]
NAMES = ["back", "left", "front", "right"]
SOURCES = ["miscellaneous", "rpg-maker-2000", "rpg-maker-vxace", "rpg-maker-xp", "tiny-hero"]
PAPER = {"Pix2Pix": (4.091, 0.05273), "CollaGAN-3": (1.508, 0.04078),
         "CollaGAN-3 per target FID": dict(back=2.054, left=1.037, front=1.955, right=0.987),
         "CollaGAN-3 per target L1": dict(back=0.04530, left=0.03439, front=0.04985, right=0.03360)}


def line(t):
    print(f"\n=== {t} " + "=" * max(0, 60 - len(t)), flush=True)


def load_split(root, split):
    """(N, 4 views, 64, 64, 4) float32 in [-1, 1], transparent pixels all -1 (same as src/data.py
    and the authors' loader). Numpy only, so this file does not need torch."""
    out = []
    for src in SOURCES:
        folders = [os.path.join(root, src, split, d) for d in DIRECTIONS]
        names = set.intersection(*[set(f for f in os.listdir(p) if f.endswith(".png")) for p in folders])
        for n in sorted(names, key=lambda n: int(n[:-4]) if n[:-4].isdigit() else 10**9):
            views = []
            for p in folders:
                a = np.asarray(Image.open(os.path.join(p, n)).convert("RGBA"), dtype=np.uint8).copy()
                a[a[..., 3] == 0] = 0
                views.append(a)
            out.append(np.stack(views))
    return np.stack(out).astype(np.float32) / 127.5 - 1.0


def make_generator(model_dir):
    """Load the authors' Keras SavedModel (TF 2.10) with plain tf.saved_model.load."""
    m = tf.saved_model.load(model_dir)
    fn = m.signatures["serving_default"]
    _, kw = fn.structured_input_signature
    print("  inputs :", {k: (v.shape, v.dtype.name) for k, v in kw.items()})
    print("  outputs:", {k: (v.shape, v.dtype.name) for k, v in fn.structured_outputs.items()})
    img_key = next(k for k in kw if "source" in k or "image" in k)
    tgt_key = next(k for k in kw if k != img_key)
    tgt_spec = kw[tgt_key]
    out_key = next(iter(fn.structured_outputs))

    def generate(images, targets, batch=64):
        """images (B, 4, 64, 64, 4) with the target seat already zeroed; targets (B,) ints."""
        res = []
        for s in range(0, len(images), batch):
            x = tf.constant(images[s:s + batch], dtype=tf.float32)
            t = np.asarray(targets[s:s + batch]).reshape([-1] + [1] * (len(tgt_spec.shape) - 1))
            t = tf.constant(t.astype(tgt_spec.dtype.as_numpy_dtype))
            res.append(fn(**{img_key: x, tgt_key: t})[out_key].numpy())
        return np.concatenate(res)
    return generate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.expanduser("~/mdigan-characters-model"))
    p.add_argument("--data", default="dataset")
    p.add_argument("--out", default=os.path.join("outputs", "calibration"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(42)
    print(f"tensorflow {tf.__version__}, CPU threads {os.environ.get('SLURM_CPUS_PER_TASK', '?')}")

    line("Loading data")
    test = load_split(a.data, "test")
    train = load_split(a.data, "train")
    print(f"  test {test.shape}  train {train.shape}")

    line("Loading the authors' model")
    generate = make_generator(a.model)

    line("Generating with 3 inputs (each target direction)")
    fakes = np.zeros_like(test)                       # (N, 4 targets, 64, 64, 4)
    for t in range(4):
        x = test.copy()
        x[:, t] = 0.0                                 # missing view = zeros, as in the authors' code
        ts = time.time()
        fakes[:, t] = generate(x, np.full(len(x), t))
        print(f"  target {NAMES[t]:5s}: {len(x)} images in {time.time() - ts:.0f} s")
    np.save(os.path.join(a.out, "author_fakes_3inputs.npy"), fakes.astype(np.float16))

    line("L1 (authors' model, 3 inputs)")
    l1 = {NAMES[t]: float(np.abs(fakes[:, t] - test[:, t]).mean()) for t in range(4)}
    for k, v in l1.items():
        print(f"  {k:5s}: {v:.5f}   (paper CollaGAN-3: {PAPER['CollaGAN-3 per target L1'][k]:.5f})")
    l1_avg = float(np.mean(list(l1.values())))
    print(f"  avg  : {l1_avg:.5f}   (paper CollaGAN-3: 0.04078)")

    line("Paper-style FID (authors' model, 3 inputs)")
    fid = {}
    for t in range(4):
        ts = time.time()
        fid[NAMES[t]] = paper_fid.compare(test[:, t], fakes[:, t])
        print(f"  {NAMES[t]:5s}: {fid[NAMES[t]]:.4f}   (paper CollaGAN-3: "
              f"{PAPER['CollaGAN-3 per target FID'][NAMES[t]]:.3f})   [{time.time() - ts:.0f} s]", flush=True)
    fid_avg = float(np.mean(list(fid.values())))
    print(f"  avg  : {fid_avg:.4f}   (paper CollaGAN-3: 1.508)")

    # Like the authors' training-time evaluation: 500 random (character, random target) pairs
    idx = rng.choice(len(test), 500, replace=False)
    tgt = rng.integers(0, 4, 500)
    fid500 = paper_fid.compare(test[idx, tgt], fakes[idx, tgt])
    print(f"  500 random examples, random targets (authors' training-time setup): {fid500:.4f}")

    line("Reference: paper-style FID of REAL vs REAL (test vs 2128 random train)")
    rr = {}
    for t in range(4):
        sub = train[rng.choice(len(train), len(test), replace=False), t]
        rr[NAMES[t]] = paper_fid.compare(test[:, t], sub)
        print(f"  {NAMES[t]:5s}: {rr[NAMES[t]]:.4f}", flush=True)

    res = dict(l1=l1, l1_avg=l1_avg, paper_fid=fid, paper_fid_avg=fid_avg, paper_fid_500_random=fid500,
               paper_fid_real_vs_real=rr, paper=PAPER, minutes=(time.time() - t0) / 60)
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(res, f, indent=2)

    line("Result")
    ok_l1 = abs(l1_avg - 0.04078) < 0.006
    ok_fid = 0.5 * 1.508 < fid_avg < 2.0 * 1.508
    print(f"L1  avg {l1_avg:.5f} vs paper 0.04078 -> {'MATCH' if ok_l1 else 'DIFFERENT'}")
    print(f"FID avg {fid_avg:.4f} vs paper 1.508  -> {'MATCH (same scale)' if ok_fid else 'DIFFERENT'}")
    print(f"saved {a.out}/results.json  ({res['minutes']:.1f} min)")


if __name__ == "__main__":
    main()
