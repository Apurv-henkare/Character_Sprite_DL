"""Weight-loading test, part 2 of 2 (PyTorch side): is our Generator EXACTLY the authors' model?

Loads the authors' trained weights (saved by src/checks/export_author_weights.py) into OUR PyTorch
Generator (src/models.py), draws the whole test set with 3 inputs, and compares the drawings
pixel by pixel with the drawings of THEIR TensorFlow model (outputs/calibration/author_fakes_3inputs.npy,
made in Phase 0, same inputs).

    same drawings (tiny float noise only)  -> our model code is exact; any FID gap comes from training
    clearly different drawings             -> our code differs somewhere (a bug to find and fix)

This is only a TEST of our code: nothing is trained, and these weights are never reported as ours.
Runs in the "sprite" environment, full fp32 precision; CPU is fine (about 10 min):
    sbatch -A msai-ai-dl --time=00:40:00 jobs/cpu_job.sh sprite src.checks.check_author_weights
Writes outputs/author_weights_test/eval/fakes_3inputs.npy (so src.paper_eval can score it too) and
outputs/author_weights_test/result.json.

How the weights are matched: Keras names layers in the order they are built (conv2d_101, conv2d_102, ...).
The authors build branch 0's encoder, then branch 1's, 2's, 3's, then the decoder; we walk through
our layers in the same order. Our 4 encoder branches are one grouped conv (groups=4), so the 4
branches' kernels are stacked along the output channels. Layouts: TF conv kernel (kh, kw, in, out)
-> PyTorch (out, in, kh, kw); TF transposed-conv kernel (kh, kw, out, in) -> PyTorch (in, out, kh, kw).
"""
import argparse
import json
import os
import re
import time
from collections import defaultdict

import numpy as np
import torch

from src.models import Generator, N_VIEWS
from src.checks.author_standard_fid import load_split, to_torch, NAMES


def parse(name):
    """'conv2d_101/kernel:0' -> ('conv2d', 101, 'kernel');  'instance_normalization/gamma:0' -> (..., 0, 'gamma')."""
    layer, var = name.split("/")[-2:]
    base, idx = re.fullmatch(r"(.+?)(?:_(\d+))?", layer).groups()
    return base, int(idx or 0), var.split(":")[0]


def load_author_layers(path):
    """Returns {"conv2d": [layer, ...], "instance_normalization": [...], "conv2d_transpose": [...]},
    each list in build order, each layer a dict like {"kernel": array, "bias": array}."""
    z = np.load(path)
    layers = defaultdict(dict)
    for i, name in enumerate(z["names"]):
        base, idx, var = parse(str(name))
        layers[(base, idx)][var] = z[f"v{i}"]
    out = defaultdict(list)
    for (base, idx) in sorted(layers):
        out[base].append(layers[(base, idx)])
    return out


def conv_w(k):
    return torch.from_numpy(np.ascontiguousarray(k.transpose(3, 2, 0, 1)))   # (kh,kw,in,out) -> (out,in,kh,kw)


def tconv_w(k):
    return torch.from_numpy(np.ascontiguousarray(k.transpose(3, 2, 0, 1)))   # (kh,kw,out,in) -> (in,out,kh,kw)


def t(a):
    return torch.from_numpy(np.ascontiguousarray(a))


def build_state_dict(author):
    convs, norms, tconvs = iter(author["conv2d"]), iter(author["instance_normalization"]), \
        iter(author["conv2d_transpose"])
    sd = {}

    # ---- encoder: per branch, in the authors' build order; "cb" = conv_block (conv + norm), "down" = 2x2 conv
    enc = [("level0.0", "cb"), ("level0.1", "cb"), ("down1", "down"),
           ("level1.0", "cb"), ("level1.1", "cb"), ("down2", "down"),
           ("level2.0", "cb"), ("level2.1", "cb"), ("down3", "down"),
           ("level3.0", "cb"), ("level3.1", "cb"), ("down4", "down")]
    per_branch = defaultdict(list)                     # our layer name -> [(conv, norm) of branch 0..3]
    for _ in range(N_VIEWS):
        for name, kind in enc:
            per_branch[name].append((next(convs), next(norms) if kind == "cb" else None))
    for name, kind in enc:
        branches = per_branch[name]
        w = torch.cat([conv_w(c["kernel"]) for c, _ in branches])           # stack branches on out channels
        if kind == "cb":
            sd[f"encoder.{name}.conv.weight"] = w
            sd[f"encoder.{name}.conv.bias"] = torch.cat([t(c["bias"]) for c, _ in branches])
            sd[f"encoder.{name}.norm.weight"] = torch.cat([t(n["gamma"]) for _, n in branches])
            sd[f"encoder.{name}.norm.bias"] = torch.cat([t(n["beta"]) for _, n in branches])
        else:
            assert "bias" not in branches[0][0], f"{name}: authors' downsample should have no bias"
            sd[f"encoder.{name}.weight"] = w

    # ---- decoder, in the authors' build order
    dec = [("fuse.0", "cb"), ("fuse.1", "cb"), ("up3", "up"),
           ("dec3.0", "cb"), ("dec3.1", "cb"), ("up2", "up"),
           ("dec2.0", "cb"), ("dec2.1", "cb"), ("up1", "up"),
           ("dec1.0", "cb"), ("dec1.1", "cb"), ("up0", "up"),
           ("dec0.0", "cb"), ("dec0.1", "cb"), ("out", "out")]
    for name, kind in dec:
        if kind == "cb":
            c, n = next(convs), next(norms)
            sd[f"decoder.{name}.conv.weight"] = conv_w(c["kernel"])
            sd[f"decoder.{name}.conv.bias"] = t(c["bias"])
            sd[f"decoder.{name}.norm.weight"] = t(n["gamma"])
            sd[f"decoder.{name}.norm.bias"] = t(n["beta"])
        elif kind == "up":
            c = next(tconvs)
            sd[f"decoder.{name}.weight"] = tconv_w(c["kernel"])
            sd[f"decoder.{name}.bias"] = t(c["bias"])
        else:
            c = next(convs)
            assert "bias" not in c, "authors' last 1x1 conv should have no bias"
            sd[f"decoder.{name}.weight"] = conv_w(c["kernel"])

    for it, what in ((convs, "conv"), (norms, "norm"), (tconvs, "transposed conv")):
        assert next(it, None) is None, f"authors' model has more {what} layers than we used"
    return sd


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="outputs/calibration/author_generator_weights.npz")
    p.add_argument("--author-fakes", default="outputs/calibration/author_fakes_3inputs.npy")
    p.add_argument("--data", default="dataset")
    p.add_argument("--out", default="outputs/author_weights_test")
    p.add_argument("--batch", type=int, default=64)
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False          # full fp32, like the authors
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1)))
    print(f"device {device}, threads {torch.get_num_threads()}, fp32", flush=True)

    # 1. authors' weights -> our Generator (strict: every one of our weights must be filled, shapes must match)
    author = load_author_layers(a.weights)
    print("authors' layers:", {k: len(v) for k, v in author.items()})
    G = Generator()
    sd = build_state_dict(author)
    ours = G.state_dict()
    assert set(sd) == set(ours), f"missing {set(ours) - set(sd)}, extra {set(sd) - set(ours)}"
    for k in ours:
        assert sd[k].shape == ours[k].shape, f"{k}: authors {tuple(sd[k].shape)} vs ours {tuple(ours[k].shape)}"
    G.load_state_dict(sd, strict=True)
    G = G.to(device).eval()
    print(f"loaded {sum(v.numel() for v in sd.values()):,} numbers into our Generator (all shapes match)",
          flush=True)

    # 2. draw the test set with 3 inputs, exactly like the Phase 0 calibration (missing view = zeros)
    real_np = load_split(a.data, "test")
    views = to_torch(real_np)                               # (N, 4, C, H, W)
    fakes = torch.empty_like(views)
    for tgt in range(N_VIEWS):
        ts = time.time()
        for s in range(0, len(views), a.batch):
            x = views[s:s + a.batch].clone()
            x[:, tgt] = 0.0
            tt = torch.full((len(x),), tgt, dtype=torch.long)
            fakes[s:s + a.batch, tgt] = G(x.to(device), tt.to(device)).float().cpu()
        print(f"  target {NAMES[tgt]:5s}: drawn in {time.time() - ts:.0f} s", flush=True)
    ours_np = fakes.permute(0, 1, 3, 4, 2).numpy()          # (N, 4, 64, 64, 4) like the authors' file

    # 3. compare with the authors' own drawings (their TensorFlow model, same inputs)
    theirs = np.load(a.author_fakes).astype(np.float32)
    assert theirs.shape == ours_np.shape, f"{theirs.shape} != {ours_np.shape}"
    res = dict(per_direction={})
    print("\nOur code + authors' weights  vs  authors' TensorFlow model (same inputs):")
    print("  (their file is float16, so differences up to about 0.001 are just rounding)")
    for i, n in enumerate(NAMES):
        d = np.abs(ours_np[:, i] - theirs[:, i])
        l1 = float(np.abs(ours_np[:, i] - real_np[:, i]).mean())
        res["per_direction"][n] = dict(mean_diff=float(d.mean()), max_diff=float(d.max()), l1_vs_real=l1)
        print(f"  {n:5s}: mean difference {d.mean():.6f}   max difference {d.max():.4f}   L1 vs real {l1:.5f}")
    d_all = np.abs(ours_np - theirs)
    res.update(mean_diff=float(d_all.mean()), max_diff=float(d_all.max()),
               l1_vs_real=float(np.abs(ours_np - real_np).mean()))
    res["identical"] = bool(res["mean_diff"] < 1e-3 and res["max_diff"] < 0.02)
    print(f"  all  : mean difference {res['mean_diff']:.6f}   max difference {res['max_diff']:.4f}   "
          f"L1 vs real {res['l1_vs_real']:.5f}  (authors' model: 0.04078)")
    if res["identical"]:
        print("\nRESULT: SAME drawings -> our PyTorch Generator is exactly the authors' model.")
    else:
        print("\nRESULT: DIFFERENT drawings -> our Generator differs from the authors' somewhere.")

    eval_dir = os.path.join(a.out, "eval")
    os.makedirs(eval_dir, exist_ok=True)
    np.save(os.path.join(eval_dir, "fakes_3inputs.npy"), ours_np.astype(np.float16))
    with open(os.path.join(a.out, "result.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"saved {a.out}/result.json and {eval_dir}/fakes_3inputs.npy")
    print("Optional paper-style FID of these drawings (should be about 1.437):")
    print("  sbatch -A msai-ai-dl --time=00:20:00 jobs/cpu_job.sh tfcalib src.paper_eval "
          f"--run {os.path.basename(a.out)} --inputs 3")


if __name__ == "__main__":
    main()
