#!/usr/bin/env bash
# Experiments requested by the peer reviews (hyperparameters, clean ablations, other architectures).
# Checkpoints go to models/experiments/ (not in git), one line per run in results_experiments.csv,
# and the learning curve of each run in outputs/history/<run>.csv.
# A run already listed in results_experiments.csv is skipped, so the script can be stopped and restarted
# (an interrupted run is started again from the beginning).
# Then: python evaluate_experiments.py
set -u
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3}
OUT=models/experiments
# Short version (about 3 h): QUICK=1 ./run_experiments.sh  -> seed 0 only, without ConvNeXt-Tiny
SEEDS="0 1 2"; ARCHS_EXTRA="mobilenet_v3_large efficientnet_b0 convnext_tiny"
if [ "${QUICK:-0}" = 1 ]; then SEEDS="0"; ARCHS_EXTRA="mobilenet_v3_large efficientnet_b0"; fi

run() {  # run <tag> <seed> [train.py options...]
  local tag=$1 seed=$2; shift 2
  local arch=resnet18 pre=pretrained noaug="" a
  for a in "$@"; do
    case $a in --scratch) pre=scratch ;; --no-augment) noaug=_noaug ;; esac
  done
  local prev=""
  for a in "$@"; do
    [ "$prev" = "--arch" ] && arch=$a
    prev=$a
  done
  local name="${arch}_${pre}${noaug}${tag}_seed${seed}"
  if grep -q "^$name," results_experiments.csv 2>/dev/null; then echo "skip $name"; return; fi
  echo "=== $name ($(date +%H:%M))"
  "$PYTHON" train.py --seed "$seed" --tag "$tag" --out-dir "$OUT" --results results_experiments.csv "$@"
}

# 1. Reference run (same settings as the report) with its learning curves, and the from-scratch one
run _ref 0
run _ref 0 --scratch
# 2. Clean ablation of pre-training: from scratch with exactly the pre-trained protocol
for s in $SEEDS; do run _sameproto $s --scratch --epochs 10 --lr 1e-4 --head-lr-mult 10; done
# 3. Ablation of data augmentation
for s in $SEEDS; do run "" $s --no-augment; done
# 4. Hyperparameters, one at a time (seed 0)
run _lr1e-3 0 --lr 1e-3
run _lr1e-5 0 --lr 1e-5
run _bs16 0 --batch-size 16
run _bs64 0 --batch-size 64
run _ls0.1 0 --label-smoothing 0.1
run _wd0.05 0 --weight-decay 0.05
# 5. Other pre-trained architectures, same protocol
for a in $ARCHS_EXTRA; do
  for s in $SEEDS; do run "" $s --arch $a; done
done
# 6. Seeds 1 and 2 for the hyperparameter runs (mean ± std)
[ "${QUICK:-0}" = 1 ] || for s in 1 2; do
  run _ref $s
  run _lr1e-3 $s --lr 1e-3
  run _lr1e-5 $s --lr 1e-5
  run _bs16 $s --batch-size 16
  run _bs64 $s --batch-size 64
  run _ls0.1 $s --label-smoothing 0.1
  run _wd0.05 $s --weight-decay 0.05
done
echo "=== done ($(date +%H:%M))"
