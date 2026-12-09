"""Error analysis: worst false positives and best true positives, with Grad-CAM.

Selects (from the ensemble's real-lemon scores)
    FP : top-k *clean* images (no mould, no gangrene region) by p(reject)
    TP : top-k *mould* images by p(reject)
then computes Grad-CAM for each seed and averages the per-image-normalised maps.

Quantifies where the saliency falls, using the dataset's own region annotations:
    - mass on background / fruit silhouette edge / fruit interior
    - mass inside each annotated region type (mould, blemish, illness, pedicel, ...)
    - "pointing game": is the CAM peak inside a region of that type?
and compares annotation prevalence in the FP set with all clean images.

    python eval/error_analysis.py --coco data/lemon-dataset --scores runs/ensemble/lemons_scores.csv \
        --ckpts runs/s0/grader.pt runs/s1/grader.pt runs/s2/grader.pt --cache cache --out docs/error_analysis
"""
import argparse
import collections
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from scipy import ndimage  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))
sys.path.insert(0, os.path.dirname(__file__))
from grade import build_model  # noqa: E402
from eval_lemons import load_cache, load_labels, to_tensor  # noqa: E402

REGION_TYPES = ["mould", "gangrene", "illness", "blemish", "dark_style_remains", "pedicel", "artifact"]
LAYERS = {"final_5x5": 6, "stride16_10x10": 4}


class GradCAM:
    def __init__(self, model, block_idx):
        self.model = model
        self.acts = None
        self.grads = None
        layer = model.blocks[block_idx]
        layer.register_forward_hook(self._fwd)

    def _fwd(self, _m, _i, out):
        self.acts = out
        out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x):
        self.model.zero_grad()
        logit = self.model(x).squeeze()
        logit.backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().numpy()
        return cam / (cam.max() + 1e-8), torch.sigmoid(logit).item()


def region_masks(coco, size):
    """Per image: {type: bool mask at `size`} from COCO polygons (coords scaled from 1056)."""
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    out = collections.defaultdict(dict)
    by_img = collections.defaultdict(list)
    for a in coco["annotations"]:
        by_img[a["image_id"]].append(a)
    w0 = coco["images"][0]["width"]
    s = size / w0
    for im in coco["images"]:
        layers = {}
        for a in by_img[im["id"]]:
            name = cats[a["category_id"]]
            if name not in REGION_TYPES or not isinstance(a["segmentation"], list):
                continue
            canvas = layers.setdefault(name, Image.new("L", (size, size), 0))
            d = ImageDraw.Draw(canvas)
            for poly in a["segmentation"]:
                pts = [(poly[i] * s, poly[i + 1] * s) for i in range(0, len(poly) - 1, 2)]
                if len(pts) >= 3:
                    d.polygon(pts, fill=1)
        out[im["file_name"].split("/")[-1]] = {k: np.array(v, bool) for k, v in layers.items()}
    return out


def overlay(img, cam, alpha=0.45):
    heat = (cm.jet(cam)[..., :3] * 255).astype(np.uint8)
    return (img * (1 - alpha) + heat * alpha).astype(np.uint8)


def make_sheet(entries, imgs_hi, key, title_fn, path, cols=6):
    tile = 200
    rows = (len(entries) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile * 2, rows * (tile + 18)), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for k, e in enumerate(entries):
        r, c = divmod(k, cols)
        x0, y0 = c * tile * 2, r * (tile + 18)
        hi = imgs_hi[e["idx"]]
        cam = np.array(Image.fromarray((e[key] * 255).astype(np.uint8)).resize((tile, tile), Image.BILINEAR)) / 255.0
        sheet.paste(Image.fromarray(hi), (x0, y0 + 18))
        sheet.paste(Image.fromarray(overlay(hi, cam)), (x0 + tile, y0 + 18))
        d.text((x0 + 4, y0 + 3), title_fn(k, e), fill=(0, 0, 0))
    sheet.save(path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = load_labels(args.coco)
    scores = list(csv.DictReader(open(args.scores)))
    assert [os.path.basename(r["file"]) for r in rows] == [s["file"] for s in scores]
    p = np.array([float(s["p_reject"]) for s in scores])
    mould = np.array([r["mould"] for r in rows])
    gang = np.array([r["gangrene"] for r in rows])
    clean = ~mould & ~gang
    imgs = load_cache(rows, args.size, args.cache)
    coco = json.load(open(os.path.join(args.coco, "annotations", "instances_default.json")))
    masks = region_masks(coco, args.size)

    fp_idx = [i for i in np.argsort(-p) if clean[i]][: args.k]
    tp_idx = [i for i in np.argsort(-p) if mould[i]][: args.k]

    models = []
    for ck in args.ckpts:
        m = build_model(None)
        m.load_state_dict(torch.load(ck, map_location="cpu"))
        m.eval()
        models.append(m)

    def cams_for(i):
        out = {}
        x = to_tensor(imgs[i:i + 1]).requires_grad_(False)
        for name, b in LAYERS.items():
            maps = []
            for m in models:
                g = GradCAM(m, b)
                cam, _ = g(x.clone())
                maps.append(cam)
                m.blocks[b]._forward_hooks.clear()
            avg = np.mean(maps, 0)
            out[name] = avg / (avg.max() + 1e-8)
        return out

    # display images at 200 px from the originals
    imgs_hi = {}
    for i in fp_idx + tp_idx:
        im = Image.open(rows[i]["file"]).convert("RGB")
        im.draft("RGB", (400, 400))
        imgs_hi[i] = np.asarray(im.resize((200, 200), Image.BILINEAR))

    def analyse(idx_list, label):
        entries = []
        for rank, i in enumerate(idx_list):
            e = dict(idx=int(i), rank=rank + 1, file=os.path.basename(rows[i]["file"]), fruit=os.path.basename(rows[i]["file"])[:4],
                     p=float(p[i]))
            e.update(cams_for(i))
            fruit = imgs[i].max(2) > 30
            fruit = ndimage.binary_fill_holes(ndimage.binary_opening(fruit, iterations=1))
            edge = ndimage.binary_dilation(fruit, iterations=3) & ~ndimage.binary_erosion(fruit, iterations=3)
            interior = fruit & ~edge
            bg = ~fruit & ~edge
            mk = masks.get(e["file"], {})
            e["regions_present"] = sorted(mk.keys())
            for lname in LAYERS:
                cam = e[lname]
                tot = cam.sum() + 1e-8
                peak = np.unravel_index(cam.argmax(), cam.shape)
                stats = dict(bg=float(cam[bg].sum() / tot), edge=float(cam[edge].sum() / tot), interior=float(cam[interior].sum() / tot),
                             bg_area=float(bg.mean()), edge_area=float(edge.mean()), interior_area=float(interior.mean()))
                for t in REGION_TYPES:
                    if t in mk:
                        stats[f"in_{t}"] = float(cam[mk[t]].sum() / tot)
                        stats[f"area_{t}"] = float(mk[t].mean() / max(fruit.mean(), 1e-8))
                        # enrichment: CAM mass share / pixel-area share (1.0 = no preference)
                        stats[f"enrich_{t}"] = float((cam[mk[t]].sum() / tot) / max(mk[t].mean(), 1e-8))
                        stats[f"peak_in_{t}"] = bool(ndimage.binary_dilation(mk[t], iterations=2)[peak])
                e[f"stats_{lname}"] = stats
            entries.append(e)
        return entries

    fps = analyse(fp_idx, "FP")
    tps = analyse(tp_idx, "TP")

    for lname in LAYERS:
        make_sheet(fps, imgs_hi, lname, lambda k, e: f"FP#{e['rank']} p={e['p']:.2f} fruit {e['fruit']}",
                   os.path.join(args.out, f"fp_top{args.k}_gradcam_{lname}.jpg"))
        make_sheet(tps, imgs_hi, lname, lambda k, e: f"TP#{e['rank']} p={e['p']:.2f} fruit {e['fruit']}",
                   os.path.join(args.out, f"tp_top{args.k}_gradcam_{lname}.jpg"))

    # ---------------- summary
    def agg(entries, lname):
        S = [e[f"stats_{lname}"] for e in entries]
        res = {k: float(np.mean([s[k] for s in S])) for k in ("bg", "edge", "interior", "bg_area", "edge_area", "interior_area")}
        for k in ("bg", "edge", "interior"):
            res[f"{k}_enrichment"] = float(np.mean([s[k] / max(s[k + "_area"], 1e-8) for s in S]))
        for t in REGION_TYPES:
            have = [s for s in S if f"in_{t}" in s]
            if have:
                res[f"{t}: n_images"] = len(have)
                res[f"{t}: cam_mass_inside"] = float(np.mean([s[f"in_{t}"] for s in have]))
                res[f"{t}: area_share_of_fruit"] = float(np.mean([s[f"area_{t}"] for s in have]))
                res[f"{t}: peak_inside_rate"] = float(np.mean([s[f"peak_in_{t}"] for s in have]))
                res[f"{t}: enrichment_median"] = float(np.median([s[f"enrich_{t}"] for s in have]))
        return res

    clean_idx = np.where(clean)[0]
    prev_clean = collections.Counter(t for i in clean_idx for t in masks.get(os.path.basename(rows[i]["file"]), {}))
    prev_fp = collections.Counter(t for e in fps for t in e["regions_present"])
    summary = dict(
        k=args.k,
        fp_p_range=[min(e["p"] for e in fps), max(e["p"] for e in fps)],
        tp_p_range=[min(e["p"] for e in tps), max(e["p"] for e in tps)],
        fp_fruit_counts=collections.Counter(e["fruit"] for e in fps).most_common(),
        tp_fruit_counts=collections.Counter(e["fruit"] for e in tps).most_common(),
        n_clean_fruits=len({os.path.basename(rows[i]["file"])[:4] for i in clean_idx}),
        region_prevalence_fp=({t: prev_fp[t] / len(fps) for t in REGION_TYPES}),
        region_prevalence_all_clean=({t: prev_clean[t] / len(clean_idx) for t in REGION_TYPES}),
        saliency={lname: dict(FP=agg(fps, lname), TP=agg(tps, lname)) for lname in LAYERS},
    )
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    with open(os.path.join(args.out, "top_lists.csv"), "w") as fh:
        fh.write("set,rank,file,fruit,p_reject,regions,cam_bg,cam_edge,cam_interior\n")
        for tag, ents in (("FP", fps), ("TP", tps)):
            for e in ents:
                s = e["stats_final_5x5"]
                fh.write(f"{tag},{e['rank']},{e['file']},{e['fruit']},{e['p']:.4f},{'|'.join(e['regions_present'])},"
                         f"{s['bg']:.3f},{s['edge']:.3f},{s['interior']:.3f}\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
