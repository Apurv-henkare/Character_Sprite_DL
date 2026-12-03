"""Bridge between the two FID scales: score the AUTHORS' CollaGAN drawings with OUR standard FID.

During training we only see the standard FID (src/metrics.py, about 50 for our runs). The paper's
CollaGAN-3 number (1.508) is on the paper scale, so the two cannot be compared directly. This script
measures the authors' drawings (made in Phase 0, outputs/calibration/author_fakes_3inputs.npy) with
the SAME standard FID code as training, so both are on one scale:
    our standard FID (training log)  vs  CollaGAN's standard FID (this script)

Same setting as the training-log FID: test set, 3 inputs, FID per direction against the real test
views, then the average. Also prints L1 as a check that the file is right (should be about 0.0408).

Runs in the "sprite" environment, CPU is fine (about 10 min):
    sbatch -A msai-ai-dl --time=00:40:00 jobs/cpu_job.sh sprite src.checks.author_standard_fid
Optional: also score other drawings in the same layout, e.g. our evaluation output:
    ... src.checks.author_standard_fid --extra outputs/replica_notran/eval/fakes_3inputs.npy
Writes outputs/calibration/author_standard_fid.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from PIL import Image

from src.metrics import FID

DIRECTIONS = ["0-back", "1-left", "2-front", "3-right"]
NAMES = ["back", "left", "front", "right"]
SOURCES = ["miscellaneous", "rpg-maker-2000", "rpg-maker-vxace", "rpg-maker-xp", "tiny-hero"]


def load_split(root, split):
    """Same loader as src/calibrate_paper.py (same character order as the author file).
    (N, 4 views, 64, 64, 4) float32 in [-1, 1], transparent pixels all -1."""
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


def to_torch(x):
    """(N, 4, 64, 64, 4) numpy -> (N, 4, C=4, 64, 64) float32 torch."""
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).permute(0, 1, 4, 2, 3).contiguous()


def score(name, fakes_np, real, real_np, fid, real_stats):
    assert fakes_np.shape == real_np.shape, f"{name}: {fakes_np.shape} != {real_np.shape}"
    fakes = to_torch(fakes_np)
    r = dict(fid={}, l1={})
    for t in range(4):
        ts = time.time()
        r["fid"][NAMES[t]] = fid.distance_to_stats(fakes[:, t], real_stats[t])
        r["l1"][NAMES[t]] = float(np.abs(fakes_np[:, t].astype(np.float32) - real_np[:, t]).mean())
        print(f"  {name}  {NAMES[t]:5s}: standard FID {r['fid'][NAMES[t]]:7.3f}  L1 {r['l1'][NAMES[t]]:.5f}"
              f"   [{time.time() - ts:.0f} s]", flush=True)
    r["fid_avg"] = float(np.mean(list(r["fid"].values())))
    r["l1_avg"] = float(np.mean(list(r["l1"].values())))
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="dataset")
    p.add_argument("--author", default="outputs/calibration/author_fakes_3inputs.npy")
    p.add_argument("--extra", nargs="*", default=[], help="more fakes_3inputs.npy files to score the same way")
    p.add_argument("--out", default="outputs/calibration/author_standard_fid.json")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1)))
    print(f"device {device}, threads {torch.get_num_threads()}", flush=True)

    real_np = load_split(a.data, "test")
    real = to_torch(real_np)
    print(f"test set: {len(real)} characters", flush=True)
    fid = FID(device=device)
    ts = time.time()
    real_stats = [fid.stats(real[:, t]) for t in range(4)]
    print(f"real test statistics done [{time.time() - ts:.0f} s]", flush=True)

    res = {"CollaGAN (authors' model)": score("CollaGAN", np.load(a.author), real, real_np, fid, real_stats)}
    for path in a.extra:
        name = os.path.normpath(path).split(os.sep)[1] if path.startswith("outputs") else path
        res[name] = score(name, np.load(path), real, real_np, fid, real_stats)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)

    print("\nStandard FID (same scale as the training log), test set, 3 inputs. Lower is better.")
    print(f"| Model | standard FID | L1 | " + " | ".join(f"FID {n}" for n in NAMES) + " |")
    print("|---|---:|---:|" + "---:|" * 4)
    for name, r in res.items():
        print(f"| {name} | {r['fid_avg']:.3f} | {r['l1_avg']:.5f} | "
              + " | ".join(f"{r['fid'][n]:.3f}" for n in NAMES) + " |")
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
