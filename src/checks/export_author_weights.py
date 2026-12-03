"""Weight-loading test, part 1 of 2 (TensorFlow side): save the AUTHORS' trained generator weights.

Reads their published model (~/mdigan-characters-model, from Phase 0) and writes every weight array,
with its TensorFlow name, to one .npz file. Part 2 (src/checks/check_author_weights.py, PyTorch)
loads these numbers into OUR Generator and checks it draws the same images as their model.
This is only a TEST of our code: nothing is trained and these weights are never reported as ours.

Runs in the "tfcalib" environment on the CPU (about 1 min):
    sbatch -A msai-ai-dl --time=00:20:00 jobs/cpu_job.sh tfcalib src.checks.export_author_weights
Writes outputs/calibration/author_generator_weights.npz (about 420 MB; can be deleted after the test).
"""
import argparse
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.expanduser("~/mdigan-characters-model"))
    p.add_argument("--out", default=os.path.join("outputs", "calibration", "author_generator_weights.npz"))
    a = p.parse_args()

    m = tf.saved_model.load(a.model)
    found = {}
    sources = [getattr(m, "variables", None), m.signatures["serving_default"].variables]
    for src in sources:
        for v in (src or []):
            found.setdefault(v.name, v.numpy())
    names = sorted(found)
    total = sum(found[n].size for n in names)
    print(f"tensorflow {tf.__version__}: {len(names)} weight arrays, {total:,} numbers")
    for n in names:
        print(f"  {n:45s} {tuple(found[n].shape)}")
    assert total == 104_887_616, f"expected the generator's 104,887,616 numbers, got {total:,}"

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez(a.out, names=np.array(names), **{f"v{i}": found[n] for i, n in enumerate(names)})
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
