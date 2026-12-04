"""Zero-shot evaluation of the synthetic-trained grader on the real
Lemons Quality Control dataset (SoftwareMill / Amplus, MIT licence).

Image-level labels are derived from the COCO region annotations:
    mould     : image has at least one `mould` region
    gangrene  : image has at least one `gangrene` region
    clean     : neither of the above (minor blemishes, illness spots, pedicel allowed)

Tasks reported
    A  mould vs clean          (visible mould = out-grade)
    B  mould|gangrene vs clean (all rot = out-grade)

    python eval/eval_lemons.py --coco data/lemons/lemon-dataset --ckpt runs/grade/grader.pt --out runs/grade
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))
from grade import build_model  # noqa: E402


def load_labels(root):
    d = json.load(open(os.path.join(root, "annotations", "instances_default.json")))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    per = collections.defaultdict(set)
    for a in d["annotations"]:
        per[a["image_id"]].add(cats[a["category_id"]])
    rows = []
    for im in d["images"]:
        s = per[im["id"]]
        rows.append(dict(file=os.path.join(root, im["file_name"]), mould="mould" in s, gangrene="gangrene" in s))
    return rows


def load_cache(rows, size, cache_dir):
    """Decode + resize the 1056 px real images once; reuse as uint8 array."""
    path = os.path.join(cache_dir, f"lemons_{size}.npy")
    if os.path.exists(path):
        return np.load(path)
    arr = np.zeros((len(rows), size, size, 3), np.uint8)
    for i, r in enumerate(rows):
        im = Image.open(r["file"]).convert("RGB")
        im.draft("RGB", (size * 2, size * 2))
        arr[i] = np.asarray(im.resize((size, size), Image.BILINEAR))
    os.makedirs(cache_dir, exist_ok=True)
    np.save(path, arr)
    return arr


def to_tensor(batch):
    x = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std


def bootstrap_auc(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(roc_auc_score(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5]).tolist()


def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    return dict(
        n=int(len(y)), n_pos=int(y.sum()),
        auc=float(roc_auc_score(y, p)), auc_ci95=bootstrap_auc(y, p),
        acc=float((pred == y).mean()), balanced_acc=float(balanced_accuracy_score(y, pred)),
        f1_reject=float(f1_score(y, pred)),
        recall_reject=float(pred[y == 1].mean()), specificity=float(1 - pred[y == 0].mean()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--adabn", action="store_true", help="re-estimate BatchNorm stats on unlabelled real images")
    ap.add_argument("--tag", default="")
    ap.add_argument("--cache", default="cache")
    args = ap.parse_args()

    rows = load_labels(args.coco)
    model = build_model(None)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()
    imgs = load_cache(rows, args.size, args.cache)
    if args.adabn:
        # Unsupervised test-time adaptation: re-estimate BatchNorm statistics on
        # the unlabelled real images. Uses no real labels.
        for mod in model.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.reset_running_stats()
                mod.momentum = None
                mod.train()
        with torch.no_grad():
            for k in range(0, len(rows), 64):
                model(to_tensor(imgs[k:k + 64]))
        model.eval()
    probs = []
    with torch.no_grad():
        for k in range(0, len(rows), 64):
            x = to_tensor(imgs[k:k + 64])
            probs.extend(torch.sigmoid(model(x).squeeze(1)).tolist())
    p = np.array(probs)
    mould = np.array([r["mould"] for r in rows])
    gang = np.array([r["gangrene"] for r in rows])
    clean = ~mould & ~gang

    res = {}
    mA = mould | clean
    res["A_mould_vs_clean"] = metrics(mould[mA].astype(int), p[mA])
    mB = np.ones(len(rows), bool)
    res["B_rot_vs_clean"] = metrics((mould | gang)[mB].astype(int), p[mB])
    res["gangrene_only_mean_p"] = float(p[gang & ~mould].mean())
    res["clean_mean_p"] = float(p[clean].mean())
    res["mould_mean_p"] = float(p[mould].mean())
    print(json.dumps(res, indent=2))
    json.dump(res, open(os.path.join(args.out, f"lemons_zero_shot{args.tag}.json"), "w"), indent=2)
    with open(os.path.join(args.out, f"lemons_scores{args.tag}.csv"), "w") as fh:
        fh.write("file,p_reject,mould,gangrene\n")
        for r, pi in zip(rows, p):
            fh.write(f"{os.path.basename(r['file'])},{pi:.4f},{int(r['mould'])},{int(r['gangrene'])}\n")
    fpr, tpr, _ = roc_curve(mould[mA].astype(int), p[mA])
    np.save(os.path.join(args.out, f"roc_A{args.tag}.npy"), np.stack([fpr, tpr]))


if __name__ == "__main__":
    main()
