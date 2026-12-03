"""Paper-style FID of a trained run: the paper's ruler, checked in Phase 0 calibration.

Reads outputs/<run>/eval/fakes_<k>inputs.npy (written by src.evaluate) and scores them with exactly
the same code as the calibration (src/paper_fid.py). Runs in the "tfcalib" environment on the CPU
(about 70 s per direction, so about 15 min for 3/2/1 inputs):
    sbatch jobs/cpu_job.sh tfcalib src.paper_eval --run replica
Writes outputs/<run>/eval/paper_results.json and paper_results.md (our model vs the paper's table).
"""
import argparse
import json
import os
import time

import numpy as np

from src import paper_fid
from src.calibrate_paper import load_split, NAMES, PAPER


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--inputs", default="3,2,1", help="which input counts to score, e.g. 3 or 3,2,1")
    p.add_argument("--data", default="dataset")
    p.add_argument("--eval-dir", default="eval", help="folder inside outputs/<run>/ written by src.evaluate")
    a = p.parse_args()
    out = os.path.join("outputs", a.run, a.eval_dir)
    test = load_split(a.data, "test")                       # (N, 4, 64, 64, 4) float32 in [-1, 1]
    calib = os.path.join("outputs", "calibration", "results.json")
    calib = json.load(open(calib)) if os.path.exists(calib) else None

    res = {}
    for k in [int(x) for x in a.inputs.split(",")]:
        fakes = np.load(os.path.join(out, f"fakes_{k}inputs.npy")).astype(np.float32)
        assert fakes.shape == test.shape, f"{fakes.shape} != {test.shape}"
        l1 = {NAMES[t]: float(np.abs(fakes[:, t] - test[:, t]).mean()) for t in range(4)}
        fid = {}
        for t in range(4):
            ts = time.time()
            fid[NAMES[t]] = paper_fid.compare(test[:, t], fakes[:, t])
            print(f"{k} inputs, {NAMES[t]:5s}: paper-style FID {fid[NAMES[t]]:.4f}  L1 {l1[NAMES[t]]:.5f}"
                  f"   [{time.time() - ts:.0f} s]", flush=True)
        res[f"{k}_inputs"] = dict(l1=l1, l1_avg=float(np.mean(list(l1.values()))),
                                  paper_fid=fid, paper_fid_avg=float(np.mean(list(fid.values()))))
    with open(os.path.join(out, "paper_results.json"), "w") as f:
        json.dump(res, f, indent=2)

    lines = [f"# Paper-style comparison: {a.run}", "",
             "Same ruler as the paper (checked in Phase 0). Lower is better for both.", "",
             "| Model (3 inputs) | FID (paper-style) | L1 |", "|---|---:|---:|",
             f"| Pix2Pix (paper, our baseline to beat) | {PAPER['Pix2Pix'][0]} | {PAPER['Pix2Pix'][1]} |",
             f"| CollaGAN-3 (paper) | {PAPER['CollaGAN-3'][0]} | {PAPER['CollaGAN-3'][1]} |"]
    if calib:
        lines.append(f"| Authors' published model, measured by us (Phase 0) | {calib['paper_fid_avg']:.3f} | "
                     f"{calib['l1_avg']:.5f} |")
    if "3_inputs" in res:
        r = res["3_inputs"]
        lines.append(f"| **{a.run} (ours)** | **{r['paper_fid_avg']:.3f}** | **{r['l1_avg']:.5f}** |")
    lines += ["", "Per direction and number of inputs:", "",
              "| Inputs | Metric | " + " | ".join(NAMES) + " | avg |", "|---|---|" + "---:|" * 5]
    for key, r in res.items():
        k = key.split("_")[0]
        lines.append(f"| {k} | paper-style FID | " + " | ".join(f"{r['paper_fid'][n]:.3f}" for n in NAMES)
                     + f" | {r['paper_fid_avg']:.3f} |")
        lines.append(f"| {k} | L1 | " + " | ".join(f"{r['l1'][n]:.5f}" for n in NAMES) + f" | {r['l1_avg']:.5f} |")
    lines.append("| 3 | paper CollaGAN-3 FID | " + " | ".join(
        f"{PAPER['CollaGAN-3 per target FID'][n]:.3f}" for n in NAMES) + " | 1.508 |")
    lines.append("| 3 | paper CollaGAN-3 L1 | " + " | ".join(
        f"{PAPER['CollaGAN-3 per target L1'][n]:.5f}" for n in NAMES) + " | 0.04078 |")
    with open(os.path.join(out, "paper_results.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nsaved {out}/paper_results.md")


if __name__ == "__main__":
    main()
