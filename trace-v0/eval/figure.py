"""Results figure: synthetic training samples, real lemons ranked by the
synthetic-trained grader, and the ROC curve on real data.

    python eval/figure.py --synth ../work/synth --coco ../data/lemons/lemon-dataset --run runs/grade --out docs/results.png
"""
import argparse
import csv
import glob
import json
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True)
    ap.add_argument("--coco", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    random.seed(1)

    rows = list(csv.DictReader(open(os.path.join(args.run, "lemons_scores.csv"))))
    for r in rows:
        r["p"] = float(r["p_reject"])
    res = json.load(open(os.path.join(args.run, "lemons_zero_shot.json")))
    fpr, tpr = np.load(os.path.join(args.run, "roc_A.npy"))

    acc = random.sample(glob.glob(os.path.join(args.synth, "accept", "*.jpg")), 5)
    rej = random.sample(glob.glob(os.path.join(args.synth, "reject", "*.jpg")), 5)
    clean = [r for r in rows if r["mould"] == "0" and r["gangrene"] == "0"]
    mould = [r for r in rows if r["mould"] == "1"]
    real_acc = random.sample([r for r in clean if r["p"] < 0.5], 5)
    real_rej = random.sample([r for r in mould if r["p"] >= 0.5], 5)

    fig = plt.figure(figsize=(13, 6.2))
    gs = fig.add_gridspec(4, 7, width_ratios=[1, 1, 1, 1, 1, 0.45, 2.4], hspace=0.22, wspace=0.05)

    def show(r, c, path, title=None, color=None):
        ax = fig.add_subplot(gs[r, c])
        ax.imshow(Image.open(path).convert("RGB").resize((160, 160)))
        ax.set_xticks([]); ax.set_yticks([])
        if color:
            for s in ax.spines.values():
                s.set_edgecolor(color); s.set_linewidth(2)
        if title:
            ax.set_title(title, fontsize=8, pad=2)
        return ax

    for c, f in enumerate(acc):
        ax = show(0, c, f, color="#2a7")
        if c == 0:
            ax.set_ylabel("synthetic\naccept", fontsize=9)
    for c, f in enumerate(rej):
        ax = show(1, c, f, color="#c33")
        if c == 0:
            ax.set_ylabel("synthetic\nreject", fontsize=9)
    imgdir = os.path.join(args.coco, "images")
    for c, r in enumerate(real_acc):
        ax = show(2, c, os.path.join(imgdir, r["file"]), f"p(reject)={r['p']:.2f}", "#2a7")
        if c == 0:
            ax.set_ylabel("real, clean\n(unseen)", fontsize=9)
    for c, r in enumerate(real_rej):
        ax = show(3, c, os.path.join(imgdir, r["file"]), f"p(reject)={r['p']:.2f}", "#c33")
        if c == 0:
            ax.set_ylabel("real, mould\n(unseen)", fontsize=9)

    ax = fig.add_subplot(gs[:, 6])
    a = res["A_mould_vs_clean"]
    ax.plot(fpr, tpr, color="#c33", lw=2, label=f"3-seed ensemble  AUC {a['auc']:.2f} (95% CI {a['auc_ci95'][0]:.2f}-{a['auc_ci95'][1]:.2f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#999", lw=1)
    ax.set_xlabel("false reject rate (clean lemons)")
    ax.set_ylabel("mould caught")
    ax.set_title(f"Zero-shot on {a['n']} real lemon images ({a['n_pos']} mouldy)\ntrained on synthetic renders only", fontsize=10)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.95)
    ax.set_aspect("equal")
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print("saved", args.out)


if __name__ == "__main__":
    main()
