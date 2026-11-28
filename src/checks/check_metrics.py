"""Phase 0 / check 0.7: do L1 and FID work, and what is the "real vs real" floor?

Before the first run, download the FID network weights ON THE LOGIN NODE (it has internet):
    python -c "from pytorch_fid.inception import fid_inception_v3; fid_inception_v3()"
Then run on a GPU node:
    srun -p rtx --gres=gpu:2g.48gb:1 --time=00:20:00 python -m src.checks.check_metrics
"""
import sys
import time

import torch

from src.data import SpriteDataset, to_tensor, DIRECTION_NAMES
from src.metrics import l1, FID

failures = []


def check(cond, msg):
    print(("  OK   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def line(title):
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


def views_of(ds, v):
    """All images of one direction v from a dataset -> (N, 4, 64, 64) in [-1, 1]."""
    return to_tensor(ds.data[:, v])


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    if device == "cpu":
        print("WARNING: no GPU - FID will be very slow. Run this with srun on a GPU node.")

    train = SpriteDataset("train")
    test = SpriteDataset("test")

    line("L1")
    front = views_of(test, 2)
    check(l1(front, front) == 0.0, f"L1(test fronts, same) = {l1(front, front):.6f}  (expected 0)")
    noisy = (front + 0.1 * torch.randn_like(front)).clamp(-1, 1)
    print(f"  L1(test fronts, + small noise) = {l1(noisy, front):.5f}")
    print(f"  L1(test fronts vs test backs)  = {l1(views_of(test, 0), front):.5f}  (different direction)")
    print("  paper for reference: Pix2Pix 0.05273, CollaGAN-3 0.04078")

    line("FID: loading Inception network")
    t = time.perf_counter()
    fid = FID(device=device)
    print(f"  ready in {time.perf_counter() - t:.1f} s")

    line("FID sanity checks (front direction)")
    t = time.perf_counter()
    same = fid.distance(front, front)
    print(f"  one FID on {len(front)} images took {time.perf_counter() - t:.1f} s")
    check(abs(same) < 1e-2, f"FID(test fronts, same) = {same:.5f}  (expected ~0)")
    fid_noise = fid.distance(noisy, front)
    fid_back = fid.distance(views_of(test, 0), front)
    print(f"  FID(test fronts + small noise, test fronts) = {fid_noise:.3f}")
    print(f"  FID(test backs, test fronts)                = {fid_back:.3f}  (wrong direction: should be large)")
    check(fid_back > fid_noise > same, "wrong direction > small noise > identical")

    line("Real-vs-real floor: FID(test, train), per direction")
    print("  (two different sets of REAL sprites: no model can be expected to score much below this)")
    floors = []
    for v, name in enumerate(DIRECTION_NAMES):
        f = fid.distance(views_of(test, v), views_of(train, v))
        floors.append(f)
        print(f"  {name:6s}: {f:8.3f}")
    avg = sum(floors) / 4
    print(f"  {'average':6s}: {avg:8.3f}")
    print("  paper for reference (generated vs real): Pix2Pix 4.091, CollaGAN-3 1.508")
    check(all(f > 0 for f in floors), "floors are positive")

    line("Result")
    if failures:
        print(f"RESULT: FAIL - {len(failures)} problem(s):")
        for f in failures:
            print("   -", f)
        sys.exit(1)
    print("RESULT: PASS - L1 and FID work.")
    print(f"FID floor (real test vs real train), average over directions: {avg:.3f}")


if __name__ == "__main__":
    main()
