"""Phase 0 / check 0.8: is the replica built exactly like the authors' model, does a full training
step fit on the GPU, and how fast is it?

Run on a GPU node (from ~/Character_Sprite_Generation):
    sbatch --time=00:20:00 jobs/gpu_job.sh src.checks.check_model
It also times speed options (cudnn.benchmark, channels_last, bf16, torch.compile) to pick the
fastest for training. Add  --no-compile  to skip the torch.compile timings (they take ~1-2 min each
to compile first).

Checks:
  1. parameter counts == the authors' published summary (104,887,616 / 44,726,272)
  2. output shapes and value range
  3. the 4 encoder branches really are separate (changing view 1 does not touch branch 0)
  4. one full training step like the paper (batch 4): forward + cycle (4 x batch) + critic on
     real/fake/cycled/source images, both optimizers -> time per step and peak GPU memory,
     in fp32, TF32 and bf16. Then the estimated time for 240k steps (Phase 1) and 120k (Phase 2).
Uses random images (no dataset needed): speed and memory do not depend on the pixel values.
"""
import argparse
import sys
import time

import torch
import torch.nn.functional as F

from src.models import Generator, Discriminator, count_params, use_channels_last, EXPECTED_PARAMS, N_VIEWS

failures = []


def check(cond, msg):
    print(("  OK   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def line(title):
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)), flush=True)


def random_views(b, device):
    """Fake sprites: (B, 4 views, 4 ch, 64, 64) in [-1, 1]."""
    return torch.rand(b, N_VIEWS, 4, 64, 64, device=device) * 2 - 1


def train_step(G, D, opt_g, opt_d, views, target, dtype):
    """One training step shaped like the authors' train_step (losses simplified: LSGAN + L1 + cycle L1
    + direction CE; SSIM is cheap and left out here). Returns nothing; we only time it."""
    b = views.shape[0]
    ar = torch.arange(b, device=views.device)
    is_target = F.one_hot(target, N_VIEWS).bool()[:, :, None, None, None]         # (B, 4, 1, 1, 1)
    keep = 1.0 - torch.eye(N_VIEWS, device=views.device)[None, :, :, None, None, None]
    real_img = views[ar, target]

    # ---- generator step -------------------------------------------------------------------------
    for p in D.parameters():
        p.requires_grad_(False)
    with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
        fake = G(views.masked_fill(is_target, 0.0), target)                          # (B, 4, 64, 64)
        # cycle: put the fake back in its seat, then regenerate EVERY view from the other three
        base = torch.where(is_target, fake[:, None], views)                          # (B, 4, 4, 64, 64)
        cyc_in = (base[:, None] * keep).reshape(b * N_VIEWS, N_VIEWS, 4, 64, 64)     # (4B, 4, 4, 64, 64)
        cyc_t = torch.arange(N_VIEWS, device=views.device).repeat(b)
        cycled = G(cyc_in, cyc_t)                                                    # (4B, 4, 64, 64)
        pf, df = D(fake)
        pc, dc = D(cycled)
        g_loss = ((pf - 1) ** 2).mean() + ((pc - 1) ** 2).mean() \
            + 100 * (fake - real_img).abs().mean() \
            + 10 * (cycled - views.reshape(b * N_VIEWS, 4, 64, 64)).abs().mean() \
            + 10 * (F.cross_entropy(df.float(), target) + F.cross_entropy(dc.float(), cyc_t))
    opt_g.zero_grad(set_to_none=True)
    g_loss.backward()
    opt_g.step()

    # ---- critic step ----------------------------------------------------------------------------
    for p in D.parameters():
        p.requires_grad_(True)
    with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
        source = views.reshape(b * N_VIEWS, 4, 64, 64)
        pr, dr = D(real_img)
        ps, ds = D(source)
        pfd, _ = D(fake.detach())
        pcd, _ = D(cycled.detach())
        d_loss = ((pr - 1) ** 2).mean() + (pfd ** 2).mean() + ((ps - 1) ** 2).mean() + (pcd ** 2).mean() \
            + 10 * (F.cross_entropy(dr.float(), target) + F.cross_entropy(ds.float(), cyc_t))
    opt_d.zero_grad(set_to_none=True)
    d_loss.backward()
    opt_d.step()


def time_mode(name, dtype, tf32, batch, device, benchmark=False, channels_last=False, compile_model=False,
              warmup=5, steps=30):
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.backends.cudnn.benchmark = benchmark      # try several conv algorithms once, keep the fastest
    torch.manual_seed(0)
    G, D = Generator().to(device), Discriminator().to(device)
    if channels_last:
        use_channels_last(G)
        if not compile_model:        # torch.compile + channels_last trips on the critic's 3x3 conv at
            use_channels_last(D)     # 1x1 px (stride assert); the critic is tiny, so keep it normal there
    if compile_model:
        G, D = torch.compile(G), torch.compile(D)
    opt_g = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.5, 0.999))
    views = random_views(batch, device)
    target = torch.randint(0, N_VIEWS, (batch,), device=device)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(warmup):
        train_step(G, D, opt_g, opt_d, views, target, dtype)
    torch.cuda.synchronize()
    warm_s = time.time() - t0
    t0 = time.time()
    for _ in range(steps):
        train_step(G, D, opt_g, opt_d, views, target, dtype)
    torch.cuda.synchronize()
    ms = (time.time() - t0) / steps * 1000
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"  {name:34s} batch {batch}: {ms:7.1f} ms/step   peak memory {peak:5.2f} GB   "
          f"(warm-up {warm_s:.0f} s)   240k steps ~ {ms * 240_000 / 3.6e6:5.1f} h   "
          f"120k ~ {ms * 120_000 / 3.6e6:5.1f} h", flush=True)
    del G, D, opt_g, opt_d
    return ms, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-compile", action="store_true", help="skip the torch.compile timings")
    ap.add_argument("--batch", type=int, default=4, help="batch size (paper: 4)")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__}, device {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    line("1. Parameter counts vs the authors' published model")
    G, D = Generator(), Discriminator()
    ng, nd = count_params(G), count_params(D)
    print(f"  generator     {ng:>12,}   (encoder {count_params(G.encoder):,} + decoder {count_params(G.decoder):,})")
    print(f"  discriminator {nd:>12,}")
    check(ng == EXPECTED_PARAMS["generator"], f"generator params == {EXPECTED_PARAMS['generator']:,}")
    check(nd == EXPECTED_PARAMS["discriminator"], f"discriminator params == {EXPECTED_PARAMS['discriminator']:,}")

    line("2. Shapes and value range")
    G, D = G.to(device).eval(), D.to(device).eval()
    views = random_views(3, device)
    target = torch.tensor([0, 2, 3], device=device)
    with torch.no_grad():
        out = G(views, target)
        patches, domain = D(out)
    print(f"  generator out {tuple(out.shape)}  min {out.min().item():.3f}  max {out.max().item():.3f}")
    print(f"  critic patches {tuple(patches.shape)}   domain {tuple(domain.shape)}")
    check(tuple(out.shape) == (3, 4, 64, 64), "generator output is (B, 4, 64, 64)")
    check(out.abs().max().item() <= 1.0, "generator output inside [-1, 1] (tanh)")
    check(tuple(patches.shape) == (3, 1, 1, 1) and tuple(domain.shape) == (3, 4),
          "critic outputs: patches (B, 1, 1, 1) + direction logits (B, 4)")

    line("3. The 4 encoder branches are separate")
    with torch.no_grad():
        skips_a, _ = G.encoder(views, target)
        changed = views.clone()
        changed[:, 1] = random_views(3, device)[:, 1]                 # change only view 1 (left)
        skips_b, _ = G.encoder(changed, target)
    f = skips_a[0].shape[1] // N_VIEWS                                # 64 channels per branch
    diff = [(skips_a[0][:, d * f:(d + 1) * f] - skips_b[0][:, d * f:(d + 1) * f]).abs().max().item()
            for d in range(N_VIEWS)]
    print("  change in each branch's features after changing ONLY the left view: "
          + ", ".join(f"{n} {v:.4f}" for n, v in zip(["back", "left", "front", "right"], diff)))
    check(max(diff[0], diff[2], diff[3]) < 1e-6 and diff[1] > 1e-3,
          "only the left branch changed (branches have separate weights and inputs)")
    del G, D

    if device != "cuda":
        print("\nNo GPU: skipping the speed / memory test. Run this on a GPU node.")
    else:
        line(f"4. One full training step (batch {a.batch}, like the paper)")
        total_gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        print(f"  GPU memory available: {total_gb:.1f} GB")
        bf16 = torch.bfloat16
        # (name, dtype, tf32, cudnn.benchmark, channels_last, torch.compile)
        modes = [("fp32 strict", None, False, False, False, False),
                 ("tf32", None, True, False, False, False),
                 ("tf32 + benchmark", None, True, True, False, False),
                 ("tf32 + benchmark + channels_last", None, True, True, True, False),
                 ("bf16 + benchmark", bf16, True, True, False, False),
                 ("bf16 + benchmark + channels_last", bf16, True, True, True, False)]
        if not a.no_compile:
            modes += [("tf32 + ch_last + compile", None, True, True, True, True),
                      ("bf16 + ch_last + compile", bf16, True, True, True, True)]
        res = {}
        for name, dt, tf32, bench, cl, comp in modes:
            try:
                res[name] = time_mode(name, dt, tf32, a.batch, device, benchmark=bench, channels_last=cl,
                                      compile_model=comp, warmup=15 if comp else 5)
            except Exception as e:                       # e.g. compile not working: report, keep going
                print(f"  {name:34s} FAILED: {type(e).__name__}: {str(e).splitlines()[0][:150]}")
        peak = max(p for _, p in res.values())
        check(peak < 0.8 * total_gb, f"peak memory {peak:.2f} GB fits easily in {total_gb:.1f} GB")
        best = min(res, key=lambda k: res[k][0])
        print(f"\n  fastest: {best}  ({res['fp32 strict'][0] / res[best][0]:.1f}x faster than strict fp32)"
              f"  -> 240k steps ~ {res[best][0] * 240_000 / 3.6e6:.1f} h on this GPU slice")

        line("5. bf16 gives the same picture as fp32")
        torch.manual_seed(1)
        G = Generator().to(device).eval()
        v = random_views(4, device)
        t = torch.randint(0, N_VIEWS, (4,), device=device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.no_grad():
            o32 = G(v, t)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o16 = G(v, t).float()
        d = (o32 - o16).abs()
        print(f"  |fp32 - bf16| on the [-1, 1] scale: mean {d.mean().item():.4f}  max {d.max().item():.4f}"
              f"   (one 8-bit colour step = {2 / 255:.4f})")
        check(d.mean().item() < 0.02, "bf16 output close to fp32 (mean difference < 0.02)")

    line("Result")
    if failures:
        print(f"FAILED ({len(failures)}):")
        for m in failures:
            print("  - " + m)
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
