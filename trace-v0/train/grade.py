"""Train the accept/reject grader on synthetic renders only.

    python train/grade.py --synth ../work/synth --weights mobilenetv3_large_100_ra-f55367f5.pth --out runs/grade

Backbone: ImageNet-pretrained MobileNetV3-Large (timm). No real images are seen
during training or model selection: the last epoch's weights are kept.
"""
import argparse
import glob
import json
import os
import random
import time

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def train_tf(size):
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.5, 1.0), ratio=(0.8, 1.25)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(180),
        T.ColorJitter(0.35, 0.35, 0.25, 0.03),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
        T.RandomGrayscale(p=0.02),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def eval_tf(size):
    return T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor(), T.Normalize(MEAN, STD)])


class Folder(Dataset):
    def __init__(self, files, labels, tf):
        self.files, self.labels, self.tf = files, labels, tf

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.tf(Image.open(self.files[i]).convert("RGB")), torch.tensor(self.labels[i], dtype=torch.float32)


def build_model(weights):
    m = timm.create_model("mobilenetv3_large_100", pretrained=False, num_classes=1000)
    if weights:
        m.load_state_dict(torch.load(weights, map_location="cpu"))
    m.reset_classifier(1)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out", default="runs/grade")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.synth, "accept", "*.jpg")) + glob.glob(os.path.join(args.synth, "reject", "*.jpg")))
    labels = [1.0 if "/reject/" in f else 0.0 for f in files]
    idx = list(range(len(files)))
    random.shuffle(idx)
    n_val = max(50, len(files) // 10)
    val_i, tr_i = idx[:n_val], idx[n_val:]
    tr = Folder([files[i] for i in tr_i], [labels[i] for i in tr_i], train_tf(args.size))
    va = Folder([files[i] for i in val_i], [labels[i] for i in val_i], eval_tf(args.size))
    dl = DataLoader(tr, batch_size=args.bs, shuffle=True, num_workers=2, drop_last=True)
    dv = DataLoader(va, batch_size=64, num_workers=2)

    model = build_model(args.weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl), pct_start=0.15)
    lossf = nn.BCEWithLogitsLoss()
    log = []
    for ep in range(args.epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl:
            opt.zero_grad()
            loss = lossf(model(x).squeeze(1), y)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        model.eval()
        correct = 0
        with torch.no_grad():
            for x, y in dv:
                correct += ((model(x).squeeze(1) > 0).float() == y).sum().item()
        rec = dict(epoch=ep + 1, train_loss=tot / n, synth_val_acc=correct / len(va), sec=time.time() - t0)
        log.append(rec)
        print(json.dumps(rec), flush=True)
    torch.save(model.state_dict(), os.path.join(args.out, "grader.pt"))
    json.dump(dict(args=vars(args), n_train=len(tr), n_val=len(va), log=log), open(os.path.join(args.out, "train_log.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
