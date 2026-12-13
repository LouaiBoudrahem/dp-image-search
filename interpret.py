"""Where does the model look, and what does it rely on?

1. Grad-CAM on the last convolutional block: heat maps of the image regions that drove the prediction,
   for the 12 random errors of errors.png and for 12 random correct predictions.
2. Grad-CAM checked against the pet segmentation masks of Oxford-IIIT Pet (trimaps): share of the
   heat map that falls on the animal, compared with the share of the image the animal covers.
3. Texture or shape? Test accuracy after transformations that remove one cue at a time:
   grayscale (colour), patch shuffling (shape, texture kept), blur (texture, shape kept),
   background removed, animal removed.

Usage:  python interpret.py            (needs the dataset in data/ and the checkpoints in models/)
Output: outputs/gradcam_errors.png, outputs/gradcam_correct.png, outputs/interpretation.txt
"""
import argparse
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch as th
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

from train import MEAN, STD, arch_from_path, build_model, get_device

MEAN_T = th.tensor(MEAN).view(3, 1, 1)
STD_T = th.tensor(STD).view(3, 1, 1)
CROP = [transforms.Resize(256), transforms.CenterCrop(224)]
CROP_MASK = [transforms.Resize(256, interpolation=InterpolationMode.NEAREST), transforms.CenterCrop(224)]


def load(path, device):
    model = build_model(pretrained=False, arch=arch_from_path(path))
    model.load_state_dict(th.load(path, map_location=device))
    return model.to(device).eval()


def load_test(data_dir):
    """Test images (224 x 224, values in [0, 1]), labels and pet masks (True on the animal)."""
    ds = datasets.OxfordIIITPet(data_dir, split="test", target_types=["category", "segmentation"])
    crop, crop_mask = transforms.Compose(CROP + [transforms.PILToTensor()]), transforms.Compose(CROP_MASK)
    images, labels, masks = [], [], []
    for img, (label, trimap) in ds:
        images.append(crop(img.convert("RGB")))  # uint8, to keep memory low
        labels.append(label)
        # trimap: 1 = animal, 2 = background, 3 = border of the animal (counted as animal)
        masks.append(th.from_numpy(np.array(crop_mask(trimap))) != 2)
    return th.stack(images), th.tensor(labels), th.stack(masks), ds.classes, ds._images


def as_float(x):
    return x.float() / 255


def normalize(x):
    return (x - MEAN_T.to(x.device)) / STD_T.to(x.device)


def gradcam(model, x, device, batch=32):
    """Grad-CAM of the predicted class on layer4 (ResNet). Returns maps (N, 224, 224) in [0, 1] and logits."""
    acts = {}
    layer = model.layer4
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: acts.__setitem__("g", go[0]))
    cams, logits_all = [], []
    for k in range(0, len(x), batch):
        xb = normalize(as_float(x[k:k + batch]).to(device)).requires_grad_(True)
        logits = model(xb)
        model.zero_grad()
        logits.gather(1, logits.argmax(1, keepdim=True)).sum().backward()
        w = acts["g"].mean(dim=(2, 3), keepdim=True)          # importance of each of the 512 channels
        cam = F.relu((w * acts["a"]).sum(1, keepdim=True))    # weighted sum of the 7 x 7 activation maps
        cam = F.interpolate(cam, size=224, mode="bilinear", align_corners=False)[:, 0]
        cam = cam / (cam.flatten(1).max(1).values.view(-1, 1, 1) + 1e-8)
        cams.append(cam.detach().cpu())
        logits_all.append(logits.detach().cpu())
    h1.remove(), h2.remove()
    return th.cat(cams), th.cat(logits_all)


def grid_figure(path, idx, x, cams, y, pred, conf, classes, title):
    fig, axes = plt.subplots(3, 4, figsize=(14, 11))
    for ax, i in zip(axes.flat, idx):
        ax.imshow(x[i].permute(1, 2, 0).numpy())  # uint8 image
        ax.imshow(cams[i].numpy(), cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ax.set_title(f"true: {classes[y[i]]}\npred: {classes[pred[i]]} ({conf[i]:.0%})", fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


@th.no_grad()
def accuracy(model, x, y, masks, change, device, batch=64):
    """Top-1 after applying change(images in [0, 1], masks) batch by batch."""
    correct = 0
    for k in range(0, len(x), batch):
        xb = change(as_float(x[k:k + batch]), masks[k:k + batch][:, None])
        logits = model(normalize(xb.to(device)))
        correct += (logits.argmax(1).cpu() == y[k:k + batch]).sum().item()
    return correct / len(x)


def shuffle_patches(x, n, g):
    """Cut each image into n x n patches and put them back in a random order."""
    p = 224 // n
    out = x.clone()
    for i in range(len(x)):
        tiles = [x[i, :, r * p:(r + 1) * p, c * p:(c + 1) * p] for r in range(n) for c in range(n)]
        order = th.randperm(n * n, generator=g)
        for k, j in enumerate(order):
            r, c = divmod(k, n)
            out[i, :, r * p:(r + 1) * p, c * p:(c + 1) * p] = tiles[j]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--model", default="models/resnet18_pretrained_seed0.pt")
    p.add_argument("--scratch-model", default="models/resnet18_scratch_seed0.pt")
    args = p.parse_args()
    device = get_device()
    os.makedirs("outputs", exist_ok=True)

    x, y, masks, classes, files = load_test(args.data_dir)
    model = load(args.model, device)
    cams, logits = gradcam(model, x, device)
    probs = logits.softmax(1)
    conf, pred = probs.max(1)
    ok = pred == y
    lines = [f"Model: {args.model} | test images: {len(y)} | top-1 {ok.float().mean():.3f}", ""]

    # 1. figures: the same 12 random errors as evaluate.py (random.seed(0)), and 12 random correct ones
    random.seed(0)
    wrong = th.where(~ok)[0].tolist()
    err_idx = random.sample(wrong, min(12, len(wrong)))
    grid_figure("outputs/gradcam_errors.png", err_idx, x, cams, y, pred, conf, classes,
                "Grad-CAM — 12 random errors (red = regions that drove the prediction)")
    rng = random.Random(1)
    ok_idx = rng.sample(th.where(ok)[0].tolist(), 12)
    grid_figure("outputs/gradcam_correct.png", ok_idx, x, cams, y, pred, conf, classes,
                "Grad-CAM — 12 random correct predictions")

    # 2. does the heat map fall on the animal?
    m = masks.float()
    on_pet = (cams * m).flatten(1).sum(1) / (cams.flatten(1).sum(1) + 1e-8)
    area = m.flatten(1).mean(1)
    peak = cams.flatten(1).argmax(1)
    peak_on_pet = m.flatten(1).gather(1, peak[:, None])[:, 0]
    lines.append("Grad-CAM vs pet segmentation (trimaps)")
    for name, sel in [("all", th.ones_like(ok)), ("correct", ok), ("errors", ~ok)]:
        lines.append(f"  {name:8s} n={int(sel.sum()):4d} | heat on the animal {on_pet[sel].mean():.1%} "
                     f"(animal covers {area[sel].mean():.1%} of the image) | "
                     f"peak on the animal {peak_on_pet[sel].mean():.1%}")
    lines.append("")

    # 3. texture or shape? accuracy after removing one cue
    blur = transforms.GaussianBlur(kernel_size=21, sigma=6)
    gen = {}
    variants = [
        ("original", lambda b, m: b),
        ("grayscale (no colour)", lambda b, m: b.mean(1, keepdim=True).expand(-1, 3, -1, -1)),
        ("patches shuffled 2x2 (shape broken)", lambda b, m: shuffle_patches(b, 2, gen["g"])),
        ("patches shuffled 4x4 (shape broken)", lambda b, m: shuffle_patches(b, 4, gen["g"])),
        ("strong blur (texture removed, shape kept)", lambda b, m: blur(b)),
        ("background removed (animal only)", lambda b, m: th.where(m, b, th.full_like(b, 0.5))),
        ("animal removed (background only)", lambda b, m: th.where(m, th.full_like(b, 0.5), b)),
    ]
    scratch = load(args.scratch_model, device) if os.path.exists(args.scratch_model) else None
    lines.append("Test top-1 after removing one cue      fine-tuned   from scratch")
    for name, change in variants:
        gen["g"] = th.Generator().manual_seed(0)  # same shuffles for both models
        a = accuracy(model, x, y, masks, change, device)
        gen["g"] = th.Generator().manual_seed(0)
        b = accuracy(scratch, x, y, masks, change, device) if scratch else float("nan")
        lines.append(f"  {name:40s} {a:8.1%}   {b:8.1%}")
        print(lines[-1])

    text = "\n".join(lines)
    print("\n" + text)
    with open("outputs/interpretation.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
