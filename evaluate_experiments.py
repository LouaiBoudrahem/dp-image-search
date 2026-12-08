"""Evaluate the checkpoints of run_experiments.sh and draw the learning curves.

For every run in models/experiments/: test top-1, top-5 and precision@5 of the embeddings, grouped by
configuration (mean ± std over the seeds available), with the size of the model and the time per epoch.
Output: outputs/experiments_summary.txt, outputs/experiments_summary.csv, outputs/learning_curves.png
"""
import argparse
import csv
import glob
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch as th
from torch.utils.data import DataLoader
from torchvision import datasets

from evaluate import TEST_TF, load_model, precision_at_k, predict, topk_acc
from train import get_device

INK, MUTED, GRID = "#1F1D1A", "#6B6358", "#E4DED2"
COLORS = {"resnet18_pretrained_ref": "#1E7A47", "resnet18_scratch_ref": "#C97A2E",
          "resnet18_pretrained_noaug": "#6B4E9B"}
LABELS = {"resnet18_pretrained_ref": "ResNet-18 pré-entraîné", "resnet18_scratch_ref": "ResNet-18 depuis zéro",
          "resnet18_pretrained_noaug": "pré-entraîné, sans augmentation"}


def mean_std(values):
    m = statistics.mean(values) * 100
    s = statistics.stdev(values) * 100 if len(values) > 1 else float("nan")
    return m, s


def fmt(m, s):
    return f"{m:.1f} ± {s:.1f}" if s == s else f"{m:.1f}"


def epoch_seconds(run):
    path = f"outputs/history/{run}.csv"
    if not os.path.exists(path):
        return float("nan")
    rows = list(csv.DictReader(open(path)))
    return statistics.mean(float(r["seconds"]) for r in rows) if rows else float("nan")


def curves():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for group, color in COLORS.items():
        path = f"outputs/history/{group}_seed0.csv"
        if not os.path.exists(path):
            continue
        rows = list(csv.DictReader(open(path)))
        ep = [int(r["epoch"]) for r in rows]
        for ax, train_key, val_key in [(axes[0], "train_top1", "val_top1"), (axes[1], "train_loss", "val_loss")]:
            ax.plot(ep, [float(r[train_key]) for r in rows], color=color, lw=2, ls=(0, (3, 2)))
            ax.plot(ep, [float(r[val_key]) for r in rows], color=color, lw=2, label=LABELS[group])
    axes[0].set_title("Précision top-1 (trait plein : validation, pointillés : entraînement)", fontsize=9, loc="left")
    axes[1].set_title("Perte d'entropie croisée", fontsize=9, loc="left")
    for ax in axes:
        ax.set_xlabel("époque")
        ax.grid(color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig("outputs/learning_curves.png", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--dir", default="models/experiments")
    args = p.parse_args()
    device = get_device()
    test = datasets.OxfordIIITPet(args.data_dir, split="test", download=True, transform=TEST_TF)
    loader = DataLoader(test, batch_size=64, shuffle=False, num_workers=min(4, os.cpu_count() or 1))

    groups = {}
    for path in sorted(glob.glob(os.path.join(args.dir, "*.pt"))):
        run = os.path.basename(path)[:-3]
        model = load_model(path, device)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        emb, probs, y = predict(model, loader, device)
        r = (topk_acc(probs, y, 1), topk_acc(probs, y, 5), precision_at_k(emb, y, 5))
        print(f"{run}: top1 {r[0]:.3f} top5 {r[1]:.3f} p@5 {r[2]:.3f}")
        g = groups.setdefault(run.rsplit("_seed", 1)[0], {"runs": [], "params": n_params, "secs": []})
        g["runs"].append(r)
        g["secs"].append(epoch_seconds(run))

    lines = ["Experiments on the test set (mean ± std over the seeds available)", "",
             f"{'configuration':42s} {'seeds':>5s} {'top-1':>13s} {'top-5':>13s} {'precision@5':>13s} "
             f"{'params (M)':>10s} {'s/epoch':>8s}"]
    with open("outputs/experiments_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["configuration", "seeds", "top1_mean", "top1_std", "top5_mean", "top5_std",
                    "p5_mean", "p5_std", "params_m", "seconds_per_epoch"])
        for name, g in groups.items():
            stats = [mean_std([r[k] for r in g["runs"]]) for k in range(3)]
            secs = statistics.mean(g["secs"])
            lines.append(f"{name:42s} {len(g['runs']):5d} {fmt(*stats[0]):>13s} {fmt(*stats[1]):>13s} "
                         f"{fmt(*stats[2]):>13s} {g['params']:10.1f} {secs:8.0f}")
            w.writerow([name, len(g["runs"])] + [f"{v:.2f}" for s in stats for v in s] +
                       [f"{g['params']:.1f}", f"{secs:.0f}"])
    text = "\n".join(lines)
    print("\n" + text)
    with open("outputs/experiments_summary.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    curves()


if __name__ == "__main__":
    main()
