import argparse
import csv
import os
import random
import time

import numpy as np
import torch as th
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
NUM_CLASSES = 37


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    th.cuda.manual_seed_all(seed)


def get_device():
    if th.cuda.is_available():
        return "cuda"
    if th.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_loaders(data_dir, batch_size, seed, augment=True):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]) if augment else None
    test_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    if train_tf is None:
        train_tf = test_tf


    trainval_aug = datasets.OxfordIIITPet(data_dir, split="trainval", download=True, transform=train_tf)
    trainval_plain = datasets.OxfordIIITPet(data_dir, split="trainval", download=True, transform=test_tf)
    test = datasets.OxfordIIITPet(data_dir, split="test", download=True, transform=test_tf)


    idx = np.random.RandomState(seed).permutation(len(trainval_aug))
    n_val = int(0.15 * len(idx))
    val_idx, train_idx = idx[:n_val].tolist(), idx[n_val:].tolist()

    workers = min(4, os.cpu_count() or 1)
    kw = dict(batch_size=batch_size, num_workers=workers, pin_memory=th.cuda.is_available())
    train_loader = DataLoader(Subset(trainval_aug, train_idx), shuffle=True, **kw)
    val_loader = DataLoader(Subset(trainval_plain, val_idx), shuffle=False, **kw)
    test_loader = DataLoader(test, shuffle=False, **kw)
    return train_loader, val_loader, test_loader


ARCHS = ["resnet18", "resnet50", "mobilenet_v3_large", "efficientnet_b0", "convnext_tiny"]


def arch_from_path(path):
    name = os.path.basename(str(path))
    return next((a for a in ARCHS if name.startswith(a)), "resnet18")


def get_head(model):
    """The final linear layer (37 classes). Its input is the image embedding."""
    return model.fc if hasattr(model, "fc") else model.classifier[-1]


def set_head(model, layer):
    if hasattr(model, "fc"):
        model.fc = layer
    else:
        model.classifier[-1] = layer


def head_prefix(model):
    if hasattr(model, "fc"):
        return "fc."
    return f"classifier.{len(model.classifier) - 1}."


def build_model(pretrained, arch="resnet18"):
    model = getattr(models, arch)(weights="DEFAULT" if pretrained else None)
    set_head(model, nn.Linear(get_head(model).in_features, NUM_CLASSES))
    return model


@th.no_grad()
def evaluate(model, loader, device, loss_fn=None):
    """Returns top-1, top-5 and (if loss_fn is given) the mean loss."""
    model.eval()
    correct1 = correct5 = total = 0
    loss_sum = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        if loss_fn is not None:
            loss_sum += loss_fn(logits, labels).item() * labels.size(0)
        top5 = logits.topk(5, dim=1).indices
        correct1 += (top5[:, 0] == labels).sum().item()
        correct5 += (top5 == labels[:, None]).any(dim=1).sum().item()
        total += labels.size(0)
    if loss_fn is not None:
        return correct1 / total, correct5 / total, loss_sum / total
    return correct1 / total, correct5 / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="resnet18", choices=ARCHS)
    p.add_argument("--scratch", action="store_true", help="train from scratch (no ImageNet weights)")
    p.add_argument("--no-augment", action="store_true", help="ablation: disable data augmentation")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=None, help="default: 10 pretrained, 30 scratch")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=None, help="default: 1e-4 pretrained, 1e-3 scratch")
    p.add_argument("--head-lr-mult", type=float, default=None,
                   help="learning rate of the new head / backbone (default: 10 pretrained, 1 scratch)")
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--weight-decay", type=float, default=0.0, help="> 0 uses AdamW (decoupled weight decay)")
    p.add_argument("--tag", default="", help="suffix added to the run name, e.g. _lr1e-3")
    p.add_argument("--out-dir", default="models", help="where checkpoints go (experiments: models/experiments)")
    p.add_argument("--results", default="results.csv")
    p.add_argument("--data-dir", default="data")
    args = p.parse_args()

    pretrained = not args.scratch
    epochs = args.epochs or (10 if pretrained else 30)
    lr = args.lr or (1e-4 if pretrained else 1e-3)
    device = get_device()
    set_seed(args.seed)

    head_mult = args.head_lr_mult if args.head_lr_mult is not None else (10 if pretrained else 1)
    name = (f"{args.arch}_{'pretrained' if pretrained else 'scratch'}{'_noaug' if args.no_augment else ''}"
            f"{args.tag}_seed{args.seed}")
    print(f"Run: {name} | device: {device} | epochs: {epochs} | lr: {lr} | head x{head_mult} | "
          f"batch: {args.batch_size} | label smoothing: {args.label_smoothing} | weight decay: {args.weight_decay}")

    train_loader, val_loader, test_loader = make_loaders(
        args.data_dir, args.batch_size, args.seed, augment=not args.no_augment)
    model = build_model(pretrained, args.arch).to(device)

    # the new head starts from random weights: it learns head_mult times faster than the backbone
    prefix = head_prefix(model)
    head = list(get_head(model).parameters())
    backbone = [p for n, p in model.named_parameters() if not n.startswith(prefix)]
    groups = [{"params": backbone, "lr": lr}, {"params": head, "lr": lr * head_mult}]
    if args.weight_decay > 0:
        optimizer = th.optim.AdamW(groups, weight_decay=args.weight_decay)
    else:
        optimizer = th.optim.Adam(groups)
    scheduler = th.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    plain_loss = nn.CrossEntropyLoss()  # validation loss without smoothing, comparable across runs
    use_amp = device == "cuda"
    scaler = th.amp.GradScaler("cuda", enabled=use_amp)

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, name + ".pt")
    best_val = -1.0
    os.makedirs(os.path.join("outputs", "history"), exist_ok=True)
    history_path = os.path.join("outputs", "history", name + ".csv")
    with open(history_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_top1", "val_loss", "val_top1", "val_top5", "seconds"])

    for epoch in range(1, epochs + 1):
        model.train()
        start, running_loss, seen, correct = time.time(), 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            with th.autocast(device_type="cuda", dtype=th.float16, enabled=use_amp):
                logits = model(images)
                loss = loss_fn(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += labels.size(0)
        scheduler.step()

        val1, val5, val_loss = evaluate(model, val_loader, device, plain_loss)
        secs = time.time() - start
        print(f"epoch {epoch:2d}/{epochs} | loss {running_loss / seen:.3f} | train top1 {correct / seen:.3f} | "
              f"val loss {val_loss:.3f} top1 {val1:.3f} top5 {val5:.3f} | {secs:.0f}s")
        with open(history_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{running_loss / seen:.4f}", f"{correct / seen:.4f}",
                                    f"{val_loss:.4f}", f"{val1:.4f}", f"{val5:.4f}", f"{secs:.0f}"])
        if val1 > best_val:
            best_val = val1
            th.save(model.state_dict(), ckpt_path)


    model.load_state_dict(th.load(ckpt_path, map_location=device))
    test1, test5 = evaluate(model, test_loader, device)
    print(f"Best val top1 {best_val:.3f} | TEST top1 {test1:.3f} top5 {test5:.3f} | saved {ckpt_path}")

    new_file = not os.path.exists(args.results)
    with open(args.results, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["run", "pretrained", "augment", "seed", "epochs", "val_top1", "test_top1", "test_top5"])
        w.writerow([name, pretrained, not args.no_augment, args.seed, epochs,
                    f"{best_val:.4f}", f"{test1:.4f}", f"{test5:.4f}"])


if __name__ == "__main__":
    main()
