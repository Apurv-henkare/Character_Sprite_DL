"""Training loop of the replica (Phase 1). Same steps as the authors' MDIGANModel.train_step.

One training step (batch of B characters, d = 4 directions):
  1. pick a random missing view (target) per character, and input dropout ("conservative"):
       60% of the time 3 views are given, 30% 2 views, 10% 1 view (dropped views are all zeros)
  2. forward : fake = G(given views, target)                                   B images
  3. backward (cycle): copy all 4 real views, put the fake in the target's seat
               ("forward replacer": only the target seat is replaced, dropped views stay real),
               then for EACH of the 4 seats: zero that seat and ask G to draw it    B * 4 images
  4. critic  : scores real target views, fakes, cycled images and all real views (one call)
  5. losses  : src/losses.py (generator + critic), both computed from the SAME critic outputs,
               then the generator is updated and the critic is updated (like the authors' tape)
Adam lr 1e-4, betas (0.5, 0.999), lr constant for the first half then linearly down to 0.

Run (HPC, from ~/Character_Sprite_Generation):
    smoke test : sbatch --time=00:20:00 --job-name=smoke jobs/gpu_job.sh src.train --run smoke --steps 300 --eval-every 100 --ckpt-every 300
    full run   : sbatch --time=12:00:00 --job-name=replica jobs/gpu_job.sh src.train --run replica --steps 240000
    resume     : the same command + --resume  (continues from outputs/<run>/checkpoints/last.pt)

Writes outputs/<run>/: config.json, scores.csv, best_scores.json, previews/step_XXXXXX.png,
checkpoints/last.pt (G + critic + optimizers, to resume) and checkpoints/best.pt (G only, best test L1).

★ Phase 2 upgrades, each with its own switch (all off = the exact Phase 1 replica):
    --mirror          flip characters left <-> right and swap the left/right seats (50% of samples)
    --ema             keep an EMA copy of the generator (decay 0.999); scores, previews and best.pt use it
    --patch-critic    the critic scores a 4 x 4 grid of patches instead of one number
    --spectral-norm   spectral normalisation on every critic conv
    --attention       cross-view attention in the generator
    --phase2          all five at once
    Phase 2 run (same as the replica otherwise):
        sbatch -A msai-ai-dl --time=08:00:00 --mem=16G --gres=gpu:2g.48gb:1 --job-name=phase2 \
            jobs/gpu_job.sh src.train --run phase2 --no-tran --phase2
"""
import argparse
import copy
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data import SpriteDataset, AugmentConfig, to_tensor, to_uint8, DIRECTION_NAMES, N_VIEWS
from src.losses import generator_loss, discriminator_loss, LAMBDAS
from src.models import Generator, Discriminator, use_channels_last, count_params

# Fixed test characters shown in every preview (source, file). The first is "Green-Hat Guy".
PREVIEW_CHARACTERS = [("rpg-maker-xp", "10.png")]
N_PREVIEW = 8
# Input dropout "conservative" (authors' default): how many views are given -> probability
INPUT_DROPOUT = {3: 0.6, 2: 0.3, 1: 0.1}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="name of the run -> outputs/<run>/")
    p.add_argument("--steps", type=int, default=240_000)
    p.add_argument("--batch", type=int, default=4, help="authors: 4")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--eval-every", type=int, default=1000, help="test L1 + preview image")
    p.add_argument("--fid-every", type=int, default=10_000, help="standard FID (0 = never)")
    p.add_argument("--ckpt-every", type=int, default=10_000, help="save last.pt (and best.pt if better)")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--precision", choices=["bf16", "tf32", "fp32"], default="bf16")
    p.add_argument("--no-channels-last", action="store_true")
    p.add_argument("--compile", action="store_true", help="torch.compile the generator (optional speed-up)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    # augmentation (authors: 80% of samples get hue rotation + shift)
    p.add_argument("--no-aug", action="store_true")
    p.add_argument("--no-tran", action="store_true", help="no shift augmentation (hue only), as in the authors' README example")
    p.add_argument("--keep-every", type=int, default=0,
                   help="also keep the generator every N steps as checkpoints/G_stepXXXXXX.pt (0 = off)")
    p.add_argument("--mirror", action="store_true", help="★ mirror trick (off in the replica)")
    p.add_argument("--ema", action="store_true", help="★ EMA copy of the generator, used for all scores")
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--patch-critic", action="store_true", help="★ critic scores a 4 x 4 grid of patches")
    p.add_argument("--spectral-norm", action="store_true", help="★ spectral norm on the critic's convs")
    p.add_argument("--attention", action="store_true", help="★ cross-view attention in the generator")
    p.add_argument("--phase2", action="store_true", help="all ★ upgrades: mirror, EMA, patch critic, "
                                                         "spectral norm, attention")
    p.add_argument("--data", default=None, help="dataset folder (default: ./dataset)")
    a = p.parse_args(argv)
    if a.phase2:
        a.mirror = a.ema = a.patch_critic = a.spectral_norm = a.attention = True
    return a


@torch.no_grad()
def ema_update(ema_model, model, decay):
    """ema = decay * ema + (1 - decay) * weights, for every parameter (moves 0.1% of the way per step)."""
    ema_p = [p for p in ema_model.parameters()]
    cur_p = [p.detach() for p in model.parameters()]
    torch._foreach_lerp_(ema_p, cur_p, 1.0 - decay)


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------
def lr_factor(step, total):
    """Authors' ConstantThenLinearDecay: 1 for the first half, then straight down to 0 at the end."""
    return max(0.0, min(1.0, 2.0 * (1.0 - step / total)))


def sample_inputs(b, device, gen):
    """Target view + input dropout for a batch.
    Returns target (B,) long and keep (B, 4) float: 1 = view given to G, 0 = target or dropped."""
    target = torch.randint(0, N_VIEWS, (b,), device=device, generator=gen)
    u = torch.rand(b, device=device, generator=gen)
    # number of views NOT given (target included): 1 -> 60%, 2 -> 30%, 3 -> 10%
    n_drop = torch.where(u < INPUT_DROPOUT[3], 1, torch.where(u < INPUT_DROPOUT[3] + INPUT_DROPOUT[2], 2, 3))
    score = torch.rand(b, N_VIEWS, device=device, generator=gen)
    score[torch.arange(b, device=device), target] = -1.0               # the target is always dropped first
    rank = score.argsort(dim=1).argsort(dim=1)                          # 0 = dropped first
    keep = (rank >= n_drop[:, None]).float()
    return target, keep


def cycle_inputs(views, fake, target):
    """Backward-pass input. views (B, 4, C, H, W) real; fake (B, C, H, W).
    For each character: 4 copies of its views with the fake in the target seat, copy k has seat k zeroed.
    Returns (B*4, 4, C, H, W) and the cycle targets (B*4,) = 0,1,2,3,0,1,2,3,..."""
    b = views.shape[0]
    is_target = torch.nn.functional.one_hot(target, N_VIEWS).bool()[:, None, :, None, None, None]
    rep = views[:, None].expand(b, N_VIEWS, *views.shape[1:])                     # (B, 4, 4, C, H, W)
    x = torch.where(is_target, fake[:, None, None].to(views.dtype), rep)
    zero_seat = (1.0 - torch.eye(N_VIEWS, device=views.device, dtype=views.dtype))[None, :, :, None, None, None]
    x = (x * zero_seat).reshape(b * N_VIEWS, *views.shape[1:])
    return x, torch.arange(N_VIEWS, device=views.device).repeat(b)


def autocast(precision):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=(precision == "bf16"))


@torch.no_grad()
def generate_all_targets(G, test_views, precision, batch=256):
    """3 given views -> each of the 4 targets. test_views (N, 4, C, H, W) on CPU.
    Returns fakes (N, 4 targets, C, H, W) float32 on CPU."""
    G.eval()
    out = torch.empty_like(test_views)
    for t in range(N_VIEWS):
        for s in range(0, len(test_views), batch):
            v = test_views[s:s + batch].cuda(non_blocking=True)
            v[:, t] = 0.0
            tt = torch.full((len(v),), t, device="cuda", dtype=torch.long)
            with autocast(precision):
                out[s:s + batch, t] = G(v, tt).float().cpu()
    G.train()
    return out


def save_preview(path, real, fake, scale=2):
    """One row per character: [4 real views] | [4 generated views (each from the other 3)].
    Transparent pixels shown on light grey."""
    real8, fake8 = to_uint8(real), to_uint8(fake)                  # (n, 4, 64, 64, 4)
    n, s, gap = len(real8), 64, 8
    w = 8 * s + gap * 2
    canvas = Image.new("RGB", (w, n * (s + 4)), (235, 235, 235))
    for i in range(n):
        for k in range(8):
            img = real8[i, k] if k < 4 else fake8[i, k - 4]
            x = k * s + (gap * 2 if k >= 4 else 0)
            tile = Image.new("RGBA", (s, s), (235, 235, 235, 255))
            tile.alpha_composite(Image.fromarray(img, "RGBA"))
            canvas.paste(tile.convert("RGB"), (x, i * (s + 4)))
    canvas = canvas.resize((canvas.width * scale, canvas.height * scale), Image.NEAREST)
    canvas.save(path)


def preview_indices(test):
    idx = []
    for src, name in PREVIEW_CHARACTERS:
        if (src, name) in test.items:
            idx.append(test.items.index((src, name)))
    rng = random.Random(0)
    others = [i for i in rng.sample(range(len(test)), N_PREVIEW * 2) if i not in idx]
    return (idx + others)[:N_PREVIEW]


class Logger:
    """Prints to the screen and appends to outputs/<run>/log.txt."""

    def __init__(self, path):
        self.f = open(path, "a", buffering=1)

    def __call__(self, msg):
        print(msg, flush=True)
        self.f.write(msg + "\n")


# --------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------
def main(argv=None):
    a = parse_args(argv)
    assert torch.cuda.is_available(), "training needs a GPU: run it with sbatch jobs/gpu_job.sh"
    assert a.eval_every % a.log_every == 0, "--eval-every must be a multiple of --log-every"
    assert a.ckpt_every % a.eval_every == 0, "--ckpt-every must be a multiple of --eval-every"
    assert a.fid_every == 0 or a.fid_every % a.eval_every == 0, "--fid-every must be a multiple of --eval-every"
    assert a.keep_every == 0 or a.keep_every % a.eval_every == 0, "--keep-every must be a multiple of --eval-every"
    out = os.path.join("outputs", a.run)
    for sub in ("", "checkpoints", "previews"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    log = Logger(os.path.join(out, "log.txt"))

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = a.precision != "fp32"
    torch.backends.cudnn.allow_tf32 = a.precision != "fp32"
    device = torch.device("cuda")
    gen = torch.Generator(device=device); gen.manual_seed(a.seed)

    # ---- data
    aug = None if a.no_aug else AugmentConfig(mirror=a.mirror, translate=not a.no_tran)
    train = SpriteDataset("train", root=a.data, augment_cfg=aug)
    test = SpriteDataset("test", root=a.data)
    test_views = to_tensor(test.data)                                  # (N, 4, 4, 64, 64)
    loader = DataLoader(train, batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers,
                        pin_memory=True, persistent_workers=a.workers > 0,
                        generator=torch.Generator().manual_seed(a.seed))
    prev_idx = preview_indices(test)

    # ---- models
    G = Generator(attention=a.attention).to(device)
    D = Discriminator(patch=a.patch_critic, spectral_norm=a.spectral_norm).to(device)
    if not a.no_channels_last:
        use_channels_last(G)
        if not a.compile:            # compile + channels_last trips on the critic (Phase 0, job 18262)
            use_channels_last(D)
    opt_g = torch.optim.Adam(G.parameters(), lr=a.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=a.lr, betas=(0.5, 0.999))
    G_step = torch.compile(G) if a.compile else G
    G_ema = copy.deepcopy(G).requires_grad_(False) if a.ema else None
    G_eval = G_ema if a.ema else G              # the generator that is scored, previewed and kept as best

    start, best = 0, dict(l1=math.inf, step=None, fid=math.inf, fid_step=None)
    last_path = os.path.join(out, "checkpoints", "last.pt")
    if a.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
        if G_ema is not None:
            G_ema.load_state_dict(ck["G_ema"])
        start, best = ck["step"], ck["best"]
        gen.manual_seed(a.seed + start)
        log(f"[resume] from step {start}")
    elif a.resume:
        log("[resume] no last.pt found, starting from step 0")

    config = dict(vars(a), lambdas=LAMBDAS, input_dropout=INPUT_DROPOUT, train_size=len(train),
                  test_size=len(test), params_G=count_params(G), params_D=count_params(D),
                  torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                  augmentation=None if aug is None else vars(aug))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    log(f"run {a.run}: {a.steps} steps, batch {a.batch}, {a.precision}, GPU {config['gpu']}")
    log(f"train {len(train)} / test {len(test)} characters; G {config['params_G']:,} / D {config['params_D']:,} params")
    upgrades = [n for n, on in [("mirror", a.mirror), (f"EMA {a.ema_decay}", a.ema), ("patch critic", a.patch_critic),
                                ("spectral norm", a.spectral_norm), ("attention", a.attention)] if on]
    log(f"Phase 2 upgrades: {', '.join(upgrades) if upgrades else 'none (replica)'}")

    # ---- standard FID (optional): real test statistics per direction, computed once
    fid, real_stats = None, None
    if a.fid_every > 0:
        from src.metrics import FID
        fid = FID(device="cuda")
        real_stats = [fid.stats(test_views[:, t]) for t in range(N_VIEWS)]

    scores_path = os.path.join(out, "scores.csv")
    new_csv = not os.path.exists(scores_path) or start == 0
    fields = ["step", "lr", "g_total", "g_adv", "g_l1_fw", "g_l1_bw", "g_ssim", "g_domain",
              "d_total", "d_real", "d_fake", "d_domain", "test_l1", "test_l1_back", "test_l1_left",
              "test_l1_front", "test_l1_right", "test_l1_raw", "fid", "ms_per_step"]
    csv_f = open(scores_path, "w" if new_csv else "a", newline="")
    writer = csv.DictWriter(csv_f, fieldnames=fields)
    if new_csv:
        writer.writeheader()

    # ---- training loop
    G.train(); D.train()
    sums, n_sum = {}, 0
    t_last, step = time.time(), start
    data_iter = iter(loader)
    while step < a.steps:
        try:
            views = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            views = next(data_iter)
        views = views.to(device, non_blocking=True)
        b = views.shape[0]
        for g in opt_g.param_groups + opt_d.param_groups:
            g["lr"] = a.lr * lr_factor(step, a.steps)

        target, keep = sample_inputs(b, device, gen)
        real = views[torch.arange(b, device=device), target]
        with autocast(a.precision):
            fake = G_step(views * keep[:, :, None, None, None], target)                 # forward
            cyc_in, cyc_t = cycle_inputs(views, fake, target)
            cycled = G_step(cyc_in, cyc_t)                                              # backward (cycle)
            source = views.reshape(b * N_VIEWS, *views.shape[2:])
            patches, domain = D(torch.cat([real, fake, cycled, source]))               # one critic call
        sizes = [b, b, b * N_VIEWS, b * N_VIEWS]
        p_real, p_fake, p_cyc, p_src = patches.split(sizes)
        _, d_fake, d_cyc, d_src = domain.split(sizes)

        gl = generator_loss(p_fake, p_cyc, fake, real, cycled, views, d_fake, d_cyc, target, keep)
        dl = discriminator_loss(p_real, p_fake, p_src, p_cyc, d_src, N_VIEWS)
        opt_g.zero_grad(set_to_none=True); opt_d.zero_grad(set_to_none=True)
        gl["total"].backward(inputs=list(G.parameters()), retain_graph=True)
        dl["total"].backward(inputs=list(D.parameters()))
        opt_g.step(); opt_d.step()
        if G_ema is not None:
            ema_update(G_ema, G, a.ema_decay)
        step += 1

        for k, v in [("g_total", gl["total"]), ("g_adv", gl["adversarial"]), ("g_l1_fw", gl["l1_forward"]),
                     ("g_l1_bw", gl["l1_backward"]), ("g_ssim", gl["ssim"]), ("g_domain", gl["domain"]),
                     ("d_total", dl["total"]), ("d_real", dl["real"]), ("d_fake", dl["fake"]),
                     ("d_domain", dl["domain"])]:
            sums[k] = sums.get(k, 0.0) + v.detach()
        n_sum += 1

        if step % a.log_every == 0 or step == a.steps:
            avg = {k: (v / n_sum).item() for k, v in sums.items()}
            ms = (time.time() - t_last) / n_sum * 1000
            eta_h = ms * (a.steps - step) / 3.6e6
            if any(math.isnan(v) for v in avg.values()):
                log(f"step {step}: NaN in the losses -> stopping"); raise SystemExit(1)
            log(f"step {step:>7}/{a.steps}  G {avg['g_total']:8.3f} (adv {avg['g_adv']:.3f} l1 {avg['g_l1_fw']:.4f} "
                f"cyc {avg['g_l1_bw']:.4f} ssim {avg['g_ssim']:.3f} dir {avg['g_domain']:.3f})  "
                f"D {avg['d_total']:.3f} (real {avg['d_real']:.3f} fake {avg['d_fake']:.3f} dir {avg['d_domain']:.3f})  "
                f"{ms:5.1f} ms/step  ETA {eta_h:4.1f} h")
            row = dict(step=step, lr=opt_g.param_groups[0]["lr"], ms_per_step=round(ms, 2),
                       **{k: round(v, 6) for k, v in avg.items()})
            sums, n_sum, t_last = {}, 0, time.time()

            if step % a.eval_every == 0 or step == a.steps:
                fakes = generate_all_targets(G_eval, test_views, a.precision)
                per_t = [(fakes[:, t] - test_views[:, t]).abs().mean().item() for t in range(N_VIEWS)]
                test_l1 = float(np.mean(per_t))
                row.update(test_l1=round(test_l1, 6),
                           **{f"test_l1_{n}": round(v, 6) for n, v in zip(DIRECTION_NAMES, per_t)})
                msg = f"  [eval] test L1 (3 inputs) {test_l1:.5f}  " + \
                      " ".join(f"{n} {v:.5f}" for n, v in zip(DIRECTION_NAMES, per_t))
                if G_ema is not None:                      # also the raw (non-EMA) generator, for comparison
                    raw = generate_all_targets(G, test_views, a.precision)
                    row["test_l1_raw"] = round((raw - test_views).abs().mean().item(), 6)
                    msg += f"  (raw G {row['test_l1_raw']:.5f})"
                    del raw
                save_preview(os.path.join(out, "previews", f"step_{step:06d}.png"),
                             test_views[prev_idx], fakes[prev_idx])
                if fid is not None and (step % a.fid_every == 0 or step == a.steps):
                    f_t = [fid.distance_to_stats(fakes[:, t], real_stats[t]) for t in range(N_VIEWS)]
                    row["fid"] = round(float(np.mean(f_t)), 4)
                    msg += f"  standard FID {row['fid']:.3f}"
                    if row["fid"] < best["fid"]:
                        best.update(fid=row["fid"], fid_step=step)
                log(msg)
                is_ckpt = step % a.ckpt_every == 0 or step == a.steps
                weights = "ema" if G_ema is not None else "raw"     # best.pt / G_step files hold the scored G
                if test_l1 < best["l1"] and is_ckpt:
                    best.update(l1=test_l1, step=step)
                    torch.save(dict(G=G_eval.state_dict(), weights=weights, step=step, test_l1=test_l1,
                                    config=config), os.path.join(out, "checkpoints", "best.pt"))
                    log(f"  [ckpt] new best test L1 -> checkpoints/best.pt")
                if a.keep_every and step % a.keep_every == 0:
                    torch.save(dict(G=G_eval.state_dict(), weights=weights, step=step, test_l1=test_l1,
                                    config=config), os.path.join(out, "checkpoints", f"G_step{step:06d}.pt"))
                    log(f"  [ckpt] kept checkpoints/G_step{step:06d}.pt")
                if is_ckpt:
                    state = dict(G=G.state_dict(), D=D.state_dict(), opt_g=opt_g.state_dict(),
                                 opt_d=opt_d.state_dict(), step=step, best=best, config=config)
                    if G_ema is not None:
                        state["G_ema"] = G_ema.state_dict()
                    torch.save(state, last_path)
                    with open(os.path.join(out, "best_scores.json"), "w") as f:
                        json.dump(best, f, indent=2)
                    log(f"  [ckpt] saved checkpoints/last.pt (step {step})")
            writer.writerow(row); csv_f.flush()
            t_last = time.time()               # so ms/step measures training only, not evaluation

    log(f"done: {a.steps} steps. best test L1 {best['l1']:.5f} at step {best['step']}. "
        f"Next: python -m src.evaluate --run {a.run}")


if __name__ == "__main__":
    main()
