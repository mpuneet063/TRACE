"""Average the real-lemon scores of several synthetic-trained seeds (no real labels used)
and write the same output files as eval_lemons.py, plus ROC operating points.

    python eval/ensemble.py --runs runs/s0 runs/s1 runs/s2 --out runs/ensemble
"""
import argparse
import csv
import json
import os

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    P, rows = [], None
    for r in args.runs:
        rows = list(csv.DictReader(open(os.path.join(r, "lemons_scores.csv"))))
        P.append([float(x["p_reject"]) for x in rows])
    P = np.array(P)
    pe = P.mean(0)
    mould = np.array([x["mould"] == "1" for x in rows])
    gang = np.array([x["gangrene"] == "1" for x in rows])
    clean = ~mould & ~gang
    mA = mould | clean
    y, p = mould[mA].astype(int), pe[mA]

    # The dataset has many photos of each fruit (file prefix = fruit id), so resample
    # whole fruits, not images, for the confidence interval.
    fid = np.array([x["file"][:4] for x in rows])[mA]
    ids = np.unique(fid)
    members = {i: np.where(fid == i)[0] for i in ids}
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(1000):
        idx = np.concatenate([members[i] for i in rng.choice(ids, len(ids))])
        if y[idx].min() != y[idx].max():
            boot.append(roc_auc_score(y[idx], p[idx]))
    pred = (p >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y, p)
    seeds = [roc_auc_score(y, P[k][mA]) for k in range(len(P))]
    res = {
        "A_mould_vs_clean": dict(
            n=int(len(y)), n_pos=int(y.sum()), n_fruit=int(len(ids)), auc=float(roc_auc_score(y, p)),
            ci_method="bootstrap over fruit (1000 resamples)",
            auc_ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
            per_seed_auc=seeds, per_seed_mean=float(np.mean(seeds)), per_seed_sd=float(np.std(seeds, ddof=1)),
            balanced_acc=float(balanced_accuracy_score(y, pred)),
            recall_reject=float(pred[y == 1].mean()), specificity=float(1 - pred[y == 0].mean()),
            false_reject_at_recall={f"{t:.2f}": float(fpr[np.argmax(tpr >= t)]) for t in (0.8, 0.9, 0.95)},
        ),
        "B_rot_vs_clean": dict(auc=float(roc_auc_score((mould | gang).astype(int), pe))),
    }
    print(json.dumps(res, indent=2))
    json.dump(res, open(os.path.join(args.out, "lemons_zero_shot.json"), "w"), indent=2)
    with open(os.path.join(args.out, "lemons_scores.csv"), "w") as fh:
        fh.write("file,p_reject,mould,gangrene\n")
        for x, pi in zip(rows, pe):
            fh.write(f"{x['file']},{pi:.4f},{x['mould']},{x['gangrene']}\n")
    np.save(os.path.join(args.out, "roc_A.npy"), np.stack([fpr, tpr]))


if __name__ == "__main__":
    main()
