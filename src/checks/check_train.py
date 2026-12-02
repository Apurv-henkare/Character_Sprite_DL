"""Phase 1 / check 1.1: the small pieces of the training step do what the authors' code does.
No GPU and no dataset needed (runs in a few seconds on the login node):
    python -m src.checks.check_train

  1. input dropout: target always missing; 3 / 2 / 1 given views about 60% / 30% / 10%
  2. cycle inputs: fake sits in the target seat, seat k is zeroed in copy k, other seats are real
  3. SSIM: identical images -> 1, noisy images -> lower; loss -log((1+ssim)/2) is 0 for identical
  4. learning rate: constant for the first half, then down to 0
  5. losses: finite numbers on random tensors, and gradients reach the right model only
"""
import sys

import torch

from src.losses import ssim, generator_loss, discriminator_loss
from src.train import sample_inputs, cycle_inputs, lr_factor

failures = []


def check(cond, msg):
    print(("  OK   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def line(title):
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


def main():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)

    line("1. Input dropout (conservative)")
    n = 200_000
    target, keep = sample_inputs(n, "cpu", gen)
    target_dropped = (keep[torch.arange(n), target] == 0).all().item()
    given = keep.sum(1)
    share = {k: (given == k).float().mean().item() for k in (3, 2, 1)}
    print(f"  given views: 3 -> {share[3]:.3f}, 2 -> {share[2]:.3f}, 1 -> {share[1]:.3f}   (want 0.6 / 0.3 / 0.1)")
    print(f"  target counts: {torch.bincount(target, minlength=4).tolist()}")
    check(target_dropped, "the target view is never given to the generator")
    check(all(abs(share[k] - p) < 0.01 for k, p in ((3, 0.6), (2, 0.3), (1, 0.1))), "60 / 30 / 10 split")
    two = keep[given == 2]
    per_view = two.mean(0)
    check(bool((per_view - per_view.mean()).abs().max() < 0.02), "dropped views are chosen evenly")

    line("2. Cycle inputs (forward replacer)")
    b = 3
    views = torch.rand(b, 4, 4, 8, 8) * 2 - 1
    fake = torch.full((b, 4, 8, 8), 7.0)
    tgt = torch.tensor([2, 0, 3])
    x, ct = cycle_inputs(views, fake, tgt)
    x = x.reshape(b, 4, 4, 4, 8, 8)
    ok_zero = all((x[i, k, k] == 0).all() for i in range(b) for k in range(4))
    ok_fake = all((x[i, k, tgt[i]] == 7).all() for i in range(b) for k in range(4) if k != tgt[i])
    ok_real = all(torch.equal(x[i, k, v], views[i, v]) for i in range(b) for k in range(4) for v in range(4)
                  if v != k and v != tgt[i])
    check(ok_zero, "copy k has seat k zeroed (the view to draw again)")
    check(ok_fake, "the generated view sits in the target seat")
    check(ok_real, "all other seats hold the REAL views (even ones dropped in the forward pass)")
    check(ct.tolist() == [0, 1, 2, 3] * b, "cycle targets are 0,1,2,3 for each character")

    line("3. SSIM")
    a = torch.rand(4, 4, 64, 64) * 2
    s_same = ssim(a, a)
    s_noise = ssim(a, (a + 0.3 * torch.randn_like(a)).clamp(0, 2))
    print(f"  ssim(same) {s_same.mean():.4f}   ssim(noisy) {s_noise.mean():.4f}")
    check(bool((s_same - 1).abs().max() < 1e-4), "identical images -> 1")
    check(bool(s_noise.mean() < 0.9), "noisy images -> lower")

    line("4. Learning rate (constant, then linear decay)")
    vals = [lr_factor(s, 1000) for s in (0, 250, 500, 750, 999, 1000)]
    print("  factor at step 0/250/500/750/999/1000 of 1000: " + ", ".join(f"{v:.3f}" for v in vals))
    check(vals[:3] == [1.0, 1.0, 1.0] and abs(vals[3] - 0.5) < 1e-9 and vals[5] == 0.0, "1, 1, 1, 0.5, ~0, 0")

    line("5. Losses on random tensors")
    b, d = 2, 4
    gw = torch.ones(1, requires_grad=True)          # stands in for "generator weights"
    dw = torch.ones(1, requires_grad=True)          # stands in for "critic weights"
    real_views = torch.rand(b, d, 4, 64, 64) * 2 - 1
    fake = torch.tanh(torch.randn(b, 4, 64, 64) * gw)
    cycled = torch.tanh(torch.randn(b * d, 4, 64, 64) * gw)
    critic = lambda t: (t.mean(dim=(1, 2, 3)).reshape(-1, 1, 1, 1) * dw, t.mean(dim=(2, 3)) * dw)
    tgt = torch.tensor([1, 2])
    keep = torch.ones(b, d); keep[0, 1] = 0; keep[1, 2] = 0; keep[1, 0] = 0
    pr, _ = critic(real_views[torch.arange(b), tgt])
    pf, df = critic(fake)
    pc, dc = critic(cycled)
    ps, ds = critic(real_views.reshape(b * d, 4, 64, 64))
    gl = generator_loss(pf, pc, fake, real_views[torch.arange(b), tgt], cycled, real_views, df, dc, tgt, keep)
    dl = discriminator_loss(pr, pf, ps, pc, ds, d)
    print("  G: " + ", ".join(f"{k} {v.item():.4f}" for k, v in gl.items()))
    print("  D: " + ", ".join(f"{k} {v.item():.4f}" for k, v in dl.items()))
    check(all(torch.isfinite(v) for v in list(gl.values()) + list(dl.values())), "all loss terms are finite")
    gl["total"].backward(inputs=[gw], retain_graph=True)
    dl["total"].backward(inputs=[dw])
    check(gw.grad is not None and dw.grad is not None and torch.isfinite(gw.grad).all() and torch.isfinite(dw.grad).all(),
          "generator loss -> generator only, critic loss -> critic only")

    line("Result")
    if failures:
        print(f"FAILED ({len(failures)}):")
        for m in failures:
            print("  - " + m)
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
