"""Phase 2 checks: every ★ upgrade does what we say, before we spend 4+ GPU hours on it.

    sbatch -A msai-ai-dl --time=00:20:00 jobs/gpu_job.sh src.checks.check_phase2

Tests (each prints PASS or FAIL; the job ends with "ALL PASS" or the list of failures):
  1. attention with gamma = 0 gives EXACTLY the replica output (same weights copied in)
  2. attention gives weight 0 to missing views, and the weights add up to 1
  3. patch critic: real/fake scores are a 4 x 4 grid, direction logits unchanged shape (B, 4)
  4. spectral norm: the largest singular value of every critic weight is ~1
  5. switches off = the replica critic (same parameter names)
  6. EMA update: ema = 0.999 * ema + 0.001 * weights
  7. mirror twice = no change
  8. alpha cleanup gives alpha only -1 / 1; palette snap uses only colours of the given views
  9. one full training step with ALL upgrades on (bf16): losses finite, EMA moved, D weights changed
"""
import copy

import torch

from src.data import SpriteDataset, to_tensor, mirror_sample, N_VIEWS
from src.losses import generator_loss, discriminator_loss
from src.models import Generator, Discriminator, present_views
from src.postprocess import alpha_cleanup, palette_snap, palette_of
from src.train import ema_update, sample_inputs, cycle_inputs, autocast

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)
    if not ok:
        failures.append(name)


def main():
    assert torch.cuda.is_available(), "run with sbatch jobs/gpu_job.sh"
    dev = "cuda"
    torch.manual_seed(0)
    test = SpriteDataset("test")
    views = to_tensor(test.data[:8]).to(dev)                       # (8, 4, 4, 64, 64) real test sprites
    b = len(views)
    target = torch.arange(b, device=dev) % N_VIEWS
    keep = torch.ones(b, N_VIEWS, device=dev)
    keep[torch.arange(b), target] = 0
    keep[0, (target[0] + 1) % N_VIEWS] = 0                         # character 0: one more view dropped
    given = views * keep[:, :, None, None, None]

    # 1. attention off-by-gamma = replica
    G0 = Generator().to(dev).eval()
    G1 = Generator(attention=True).to(dev).eval()
    missing = G1.load_state_dict(G0.state_dict(), strict=False).missing_keys
    check("1a only attention weights are new", all(k.startswith("decoder.attention.") for k in missing),
          f"{len(missing)} new tensors")
    with torch.no_grad():
        diff = (G0(given, target) - G1(given, target)).abs().max().item()
    check("1b gamma = 0 -> same output as replica", diff < 1e-6, f"max diff {diff:.2e}")

    # 2. attention mask
    present = present_views(given)
    check("2a present_views finds the given views", torch.equal(present, keep.bool()))
    with torch.no_grad():
        skips, bottom = G1.encoder(given, target)
        x = G1.decoder.fuse(bottom)
        _, w = G1.decoder.attention(x, bottom, present)              # (B, 4, 4, 4)
    w_missing = w.permute(0, 2, 3, 1)[~present[:, None, None, :].expand(-1, 4, 4, -1)].abs().max().item()
    check("2b missing views get weight 0", w_missing == 0.0, f"max weight on missing {w_missing:.2e}")
    s = (w.sum(dim=1) - 1).abs().max().item()
    check("2c weights add up to 1", s < 1e-5, f"max error {s:.2e}")

    # 3 + 4 + 5. critic switches
    img = views[:, 0]
    D0 = Discriminator().to(dev)
    p0, d0 = D0(img)
    D2 = Discriminator(patch=True, spectral_norm=True).to(dev)
    p2, d2 = D2(img)
    check("3a patch critic: 4 x 4 real/fake grid", tuple(p2.shape) == (b, 1, 4, 4), str(tuple(p2.shape)))
    check("3b direction logits (B, 4)", tuple(d2.shape) == (b, N_VIEWS) == tuple(d0.shape))
    check("5 switches off: replica critic shapes", tuple(p0.shape) == (b, 1, 1, 1))
    D2.train()
    with torch.no_grad():
        for _ in range(30):                                          # power iterations converge
            D2(img)
    sig = []
    for m in D2.modules():
        if isinstance(m, torch.nn.Conv2d):
            w_ = m.weight.detach().flatten(1).float()
            sig.append(torch.linalg.matrix_norm(w_, ord=2).item())
    check("4 spectral norm: largest singular value ~1", all(abs(v - 1) < 0.05 for v in sig),
          "values " + " ".join(f"{v:.3f}" for v in sig))

    # 6. EMA math
    A, B_ = torch.nn.Linear(3, 3).to(dev), torch.nn.Linear(3, 3).to(dev)
    expect = 0.999 * A.weight.detach() + 0.001 * B_.weight.detach()
    ema_update(A, B_, 0.999)
    e = (A.weight - expect).abs().max().item()
    check("6 EMA update", e < 1e-7, f"max error {e:.2e}")

    # 7. mirror
    one = views[0].cpu()
    check("7 mirror twice = identity", torch.equal(mirror_sample(mirror_sample(one)), one))

    # 8. alpha cleanup + palette snap (fake = real + noise)
    fakes = torch.stack([views[torch.arange(b), t] + 0.1 * torch.randn_like(views[:, 0])
                         for t in range(N_VIEWS)], dim=1).clamp(-1, 1)  # (B, 4 targets, 4, H, W)
    keep3 = torch.ones(b, N_VIEWS, N_VIEWS)
    for t in range(N_VIEWS):
        keep3[:, t, t] = 0
    clean = alpha_cleanup(fakes)
    check("8a alpha only -1 or 1", bool(((clean[:, :, 3] == 1) | (clean[:, :, 3] == -1)).all()))
    snapped = palette_snap(fakes.cpu(), views.cpu(), keep3)
    ok = True
    for i in range(b):
        for t in range(N_VIEWS):
            pal = palette_of(views[i].cpu()[keep3[i, t].bool()])
            im = snapped[i, t]
            px = im[:3].permute(1, 2, 0)[im[3] >= 0]
            # exact match: every opaque pixel's RGB equals one palette colour
            if len(px) and not (px[:, None, :] == pal[None, :, :]).all(dim=2).any(dim=1).all():
                ok = False
    check("8b snapped colours all come from the given views", ok)
    l1_noisy = (fakes.cpu() - views.cpu()).abs().mean().item()
    l1_snap = (snapped - views.cpu()).abs().mean().item()
    check("8c snap brings a noisy copy closer to the real sprite", l1_snap < l1_noisy,
          f"L1 noisy {l1_noisy:.4f} -> snapped {l1_snap:.4f}")

    # 9. one training step, all upgrades, bf16
    G = Generator(attention=True).to(dev).train()
    D = Discriminator(patch=True, spectral_norm=True).to(dev).train()
    G_ema = copy.deepcopy(G).requires_grad_(False)
    opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    gen = torch.Generator(device=dev).manual_seed(0)
    tgt, kp = sample_inputs(b, dev, gen)
    real = views[torch.arange(b, device=dev), tgt]
    d_before = [p.detach().clone() for p in D.parameters()]
    ema_before = [p.detach().clone() for p in G_ema.parameters()]
    with autocast("bf16"):
        fake = G(views * kp[:, :, None, None, None], tgt)
        cyc_in, cyc_t = cycle_inputs(views, fake, tgt)
        cycled = G(cyc_in, cyc_t)
        source = views.reshape(b * N_VIEWS, *views.shape[2:])
        patches, domain = D(torch.cat([real, fake, cycled, source]))
    sizes = [b, b, b * N_VIEWS, b * N_VIEWS]
    p_real, p_fake, p_cyc, p_src = patches.split(sizes)
    _, d_fake, d_cyc, d_src = domain.split(sizes)
    gl = generator_loss(p_fake, p_cyc, fake, real, cycled, views, d_fake, d_cyc, tgt, kp)
    dl = discriminator_loss(p_real, p_fake, p_src, p_cyc, d_src, N_VIEWS)
    opt_g.zero_grad(); opt_d.zero_grad()
    gl["total"].backward(inputs=list(G.parameters()), retain_graph=True)
    dl["total"].backward(inputs=list(D.parameters()))
    opt_g.step(); opt_d.step()
    ema_update(G_ema, G, 0.999)
    finite = all(torch.isfinite(v).all().item() for v in list(gl.values()) + list(dl.values()))
    check("9a losses finite", finite, f"G {gl['total'].item():.3f}  D {dl['total'].item():.3f}")
    check("9b critic weights changed", any(not torch.equal(a, p) for a, p in zip(d_before, D.parameters())))
    moved = max((a - p).abs().max().item() for a, p in zip(ema_before, G_ema.parameters()))
    check("9c EMA copy moved a little", 0 < moved < 1e-3, f"max change {moved:.2e}")
    g_gamma = G.decoder.attention.gamma.grad
    ok = g_gamma is not None and bool(torch.isfinite(g_gamma).all()) and g_gamma.abs().item() > 0
    check("9d attention gamma gets a gradient", ok, "no grad" if g_gamma is None else f"grad {g_gamma.item():.2e}")

    print("\nALL PASS" if not failures else f"\nFAILED: {failures}", flush=True)


if __name__ == "__main__":
    main()
