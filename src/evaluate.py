"""Full test-set evaluation of a trained run (Phase 1 step 1.4).

For every test character (2,128) and every target direction (4), the model draws the missing view from
    3 inputs  (all other views; the paper's main setting, "CollaGAN-3")
    2 inputs  (one more view dropped, chosen at random with a fixed seed)
    1 input   (two more views dropped)
and we score it with L1 and the STANDARD FID (src/metrics.py). The paper-style FID (the paper's ruler,
checked in Phase 0) needs TensorFlow, so it runs afterwards as a CPU job in the "tfcalib" environment:
    step 1 (GPU): sbatch --time=00:30:00 --job-name=eval jobs/gpu_job.sh src.evaluate --run replica
    step 2 (CPU): sbatch jobs/cpu_job.sh tfcalib src.paper_eval --run replica

Uses checkpoints/last.pt (the model at the END of training, like the paper) unless --checkpoint best.
Writes outputs/<run>/eval/:
    results.md / results.csv / results.json   L1 + standard FID per direction and per 3/2/1 inputs
    per_source.csv                            L1 per dataset source (3 inputs)
    grid_<direction>.png                      inputs | generated | real for a few characters
    generated/3_inputs/<direction>/<source>__<id>.png    every generated test sprite (3 inputs)
    fakes_<k>inputs.npy                       all generated images (N, 4 targets, 64, 64, 4), float16,
                                              [-1, 1], same layout as Phase 0 calibration -> src.paper_eval
"""
import argparse
import csv
import json
import os

import numpy as np
import torch
from PIL import Image

from src.data import SpriteDataset, to_tensor, to_uint8, DIRECTION_NAMES, N_VIEWS
from src.metrics import FID
from src.models import Generator
from src.postprocess import alpha_cleanup, palette_snap
from src.train import preview_indices

PAPER = {"Pix2Pix": dict(fid=4.091, l1=0.05273), "CollaGAN-3": dict(fid=1.508, l1=0.04078)}


def make_keep(n, k, seed):
    """keep[i, t, v] = 1 if view v is given when drawing target t of character i, with k given views."""
    rng = np.random.default_rng(seed)
    keep = np.zeros((n, N_VIEWS, N_VIEWS), dtype=np.float32)
    for t in range(N_VIEWS):
        others = [v for v in range(N_VIEWS) if v != t]
        for i in range(n):
            for v in (others if k == 3 else rng.choice(others, k, replace=False)):
                keep[i, t, v] = 1.0
    return torch.from_numpy(keep)


@torch.no_grad()
def generate(G, views, keep, batch, precision):
    """views (N, 4, C, H, W); keep (N, 4 targets, 4 views) -> fakes (N, 4 targets, C, H, W)."""
    out = torch.empty_like(views)
    for t in range(N_VIEWS):
        for s in range(0, len(views), batch):
            v = views[s:s + batch].cuda() * keep[s:s + batch, t, :, None, None, None].cuda()
            tt = torch.full((len(v),), t, device="cuda", dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
                out[s:s + batch, t] = G(v, tt).float().cpu()
    return out


def on_grey(img_rgba, s=64):
    tile = Image.new("RGBA", (s, s), (235, 235, 235, 255))
    tile.alpha_composite(Image.fromarray(img_rgba, "RGBA"))
    return tile.convert("RGB")


def save_grid(path, views, fakes, t, idx, scale=2):
    """One row per character: the 3 given views (target seat empty) | generated | real."""
    s, gap = 64, 10
    v8, f8 = to_uint8(views[idx]), to_uint8(fakes[idx])
    canvas = Image.new("RGB", (4 * s + 2 * gap + 2 * s, len(idx) * (s + 4)), (255, 255, 255))
    for r in range(len(idx)):
        y = r * (s + 4)
        for v in range(N_VIEWS):
            if v != t:
                canvas.paste(on_grey(v8[r, v]), (v * s, y))
        canvas.paste(on_grey(f8[r, t]), (4 * s + gap, y))
        canvas.paste(on_grey(v8[r, t]), (5 * s + 2 * gap, y))
    canvas.resize((canvas.width * scale, canvas.height * scale), Image.NEAREST).save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", default="last", choices=["last", "best"])
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--precision", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--no-png", action="store_true", help="do not save every generated sprite as PNG")
    p.add_argument("--data", default=None)
    p.add_argument("--eval-dir", default="eval", help="output folder inside outputs/<run>/ (e.g. eval_fp32)")
    p.add_argument("--weights", default="auto", choices=["auto", "ema", "raw"],
                   help="Phase 2: EMA or raw generator (auto = EMA when the checkpoint has it)")
    p.add_argument("--palette-snap", action="store_true",
                   help="Phase 2 ★: also score 3 inputs after alpha cleanup and after alpha cleanup + palette snap")
    p.add_argument("--no-npy", action="store_true", help="do not save fakes_<k>inputs.npy (saves disk)")
    a = p.parse_args()
    assert torch.cuda.is_available(), "evaluation needs a GPU: run it with sbatch jobs/gpu_job.sh"
    run_dir = os.path.join("outputs", a.run)
    out = os.path.join(run_dir, a.eval_dir)
    os.makedirs(out, exist_ok=True)

    ck_path = os.path.join(run_dir, "checkpoints", f"{a.checkpoint}.pt")
    ck = torch.load(ck_path, map_location="cuda", weights_only=False)
    G = Generator(attention=ck["config"].get("attention", False)).cuda().eval()
    # last.pt: G = raw, G_ema = EMA (if trained with --ema).  best.pt / G_step: G = the scored one, tag in "weights".
    have = ck.get("weights", "raw")
    if "G_ema" in ck and a.weights in ("auto", "ema"):
        G.load_state_dict(ck["G_ema"]); used = "ema"
    elif a.weights in ("auto", have):
        G.load_state_dict(ck["G"]); used = have
    else:
        raise SystemExit(f"{ck_path} holds only '{have}' weights, not '{a.weights}'")
    print(f"loaded {ck_path} (step {ck['step']}, {used} weights)", flush=True)

    test = SpriteDataset("test", root=a.data)
    views = to_tensor(test.data)
    n = len(views)
    fid = FID(device="cuda")
    real_stats = [fid.stats(views[:, t]) for t in range(N_VIEWS)]

    results, per_source = {}, []
    sources = sorted(set(test.sources))
    src_arr = np.array(test.sources)
    for k in (3, 2, 1):
        keep = make_keep(n, k, seed=42 + k)
        fakes = generate(G, views, keep, a.batch, a.precision)
        l1 = {DIRECTION_NAMES[t]: (fakes[:, t] - views[:, t]).abs().mean().item() for t in range(N_VIEWS)}
        f = {DIRECTION_NAMES[t]: fid.distance_to_stats(fakes[:, t], real_stats[t]) for t in range(N_VIEWS)}
        results[f"{k}_inputs"] = dict(l1=l1, l1_avg=float(np.mean(list(l1.values()))),
                                      fid=f, fid_avg=float(np.mean(list(f.values()))))
        print(f"{k} inputs: L1 {results[f'{k}_inputs']['l1_avg']:.5f}  standard FID "
              f"{results[f'{k}_inputs']['fid_avg']:.3f}", flush=True)
        if not a.no_npy:
            np.save(os.path.join(out, f"fakes_{k}inputs.npy"),
                    fakes.permute(0, 1, 3, 4, 2).numpy().astype(np.float16))
        if k == 3 and a.palette_snap:
            variants = [("3_inputs_alpha", "3 + alpha", alpha_cleanup(fakes)),
                        ("3_inputs_snap", "3 + alpha + snap", palette_snap(fakes, views, keep))]
            for key, label, fx in variants:
                l1 = {DIRECTION_NAMES[t]: (fx[:, t] - views[:, t]).abs().mean().item() for t in range(N_VIEWS)}
                f = {DIRECTION_NAMES[t]: fid.distance_to_stats(fx[:, t], real_stats[t]) for t in range(N_VIEWS)}
                results[key] = dict(l1=l1, l1_avg=float(np.mean(list(l1.values()))),
                                    fid=f, fid_avg=float(np.mean(list(f.values()))), label=label)
                print(f"{label}: L1 {results[key]['l1_avg']:.5f}  standard FID {results[key]['fid_avg']:.3f}",
                      flush=True)
            snapped = variants[1][2]
            idx = preview_indices(test) + list(range(4))
            for t in range(N_VIEWS):
                save_grid(os.path.join(out, f"grid_snap_{DIRECTION_NAMES[t]}.png"), views, snapped, t, idx[:12])
            del variants, snapped
        if k == 3:
            err = (fakes - views).abs().mean(dim=(2, 3, 4)).numpy()          # (N, 4 targets)
            for s in sources:
                m = src_arr == s
                per_source.append(dict(source=s, characters=int(m.sum()), l1_avg=round(float(err[m].mean()), 6),
                                       **{f"l1_{DIRECTION_NAMES[t]}": round(float(err[m, t].mean()), 6)
                                          for t in range(N_VIEWS)}))
            idx = preview_indices(test) + list(range(4))
            for t in range(N_VIEWS):
                save_grid(os.path.join(out, f"grid_{DIRECTION_NAMES[t]}.png"), views, fakes, t, idx[:12])
            if not a.no_png:
                f8 = to_uint8(fakes)
                for t in range(N_VIEWS):
                    d = os.path.join(out, "generated", "3_inputs", DIRECTION_NAMES[t])
                    os.makedirs(d, exist_ok=True)
                    for i, (s, name) in enumerate(test.items):
                        Image.fromarray(f8[i, t], "RGBA").save(os.path.join(d, f"{s}__{name}"))
                print(f"  saved {n * N_VIEWS} PNGs in {out}/generated/3_inputs/", flush=True)

    rows = [(str(k), f"{k}_inputs") for k in (3, 2, 1)]
    rows += [(results[key]["label"], key) for key in ("3_inputs_alpha", "3_inputs_snap") if key in results]
    results["checkpoint"] = dict(file=ck_path, step=ck["step"], weights=used)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["inputs", "metric"] + DIRECTION_NAMES + ["avg"])
        for k, key in rows:
            r = results[key]
            w.writerow([k, "L1"] + [round(r["l1"][d], 6) for d in DIRECTION_NAMES] + [round(r["l1_avg"], 6)])
            w.writerow([k, "standard FID"] + [round(r["fid"][d], 4) for d in DIRECTION_NAMES] + [round(r["fid_avg"], 4)])
    with open(os.path.join(out, "per_source.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_source[0]))
        w.writeheader(); w.writerows(per_source)

    lines = [f"# Evaluation: {a.run} ({a.checkpoint}.pt, step {ck['step']}, {used} weights)", "",
             "L1 on the [-1, 1] scale (lower is better). Standard FID = our normal FID (not the paper's scale).",
             "Paper-style FID: run `src.paper_eval` (tfcalib), it writes paper_results.md.", "",
             "| Inputs | Metric | " + " | ".join(DIRECTION_NAMES) + " | avg |",
             "|---|---|" + "---:|" * (N_VIEWS + 1)]
    for k, key in rows:
        r = results[key]
        lines.append(f"| {k} | L1 | " + " | ".join(f"{r['l1'][d]:.5f}" for d in DIRECTION_NAMES) + f" | **{r['l1_avg']:.5f}** |")
        lines.append(f"| {k} | standard FID | " + " | ".join(f"{r['fid'][d]:.3f}" for d in DIRECTION_NAMES) + f" | {r['fid_avg']:.3f} |")
    lines += ["", f"Paper L1 (3 inputs): Pix2Pix {PAPER['Pix2Pix']['l1']}, CollaGAN-3 {PAPER['CollaGAN-3']['l1']}"]
    with open(os.path.join(out, "results.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nsaved {out}/  Next (CPU): sbatch jobs/cpu_job.sh tfcalib src.paper_eval --run {a.run}")


if __name__ == "__main__":
    main()
