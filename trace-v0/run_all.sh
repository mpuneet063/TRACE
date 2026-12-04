#!/usr/bin/env bash
# Reproduce TRACE v0 end to end on CPU (~1 h render + ~10 min train/eval on 2 cores).
set -euo pipefail
cd "$(dirname "$0")"

# 1. data: real lemons (evaluation only) + ImageNet weights for the backbone
mkdir -p data weights
[ -d data/lemon-dataset ] || {
  git clone --depth 1 https://github.com/softwaremill/lemon-dataset.git data/lemon-repo
  unzip -q data/lemon-repo/data/lemon-dataset.zip -d data
}
W=weights/mobilenetv3_large_100_ra-f55367f5.pth
[ -f $W ] || curl -sL -o $W https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/mobilenetv3_large_100_ra-f55367f5.pth

# 2. render synthetic training data (Blender, Cycles CPU)
python gen/citrus.py --n 1200 --out synth --seed 200

# 3. train three seeds on synthetic data only, evaluate each zero-shot on real lemons
for s in 0 1 2; do
  python train/grade.py --synth synth --weights $W --out runs/s$s --epochs 6 --size 160 --seed $s
  python eval/eval_lemons.py --coco data/lemon-dataset --ckpt runs/s$s/grader.pt --out runs/s$s --size 160 --cache cache
done

# 4. ensemble + figure
python eval/ensemble.py --runs runs/s0 runs/s1 runs/s2 --out runs/ensemble
python eval/figure.py --synth synth --coco data/lemon-dataset --run runs/ensemble --out docs/results.png
