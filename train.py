"""Train the Siamese ResNet-34.

Example: python train.py --data DATA_DIR --out weights --seed 22
Best checkpoint = lowest validation loss. The test split is never read here.
"""
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import ChangeDataset, load_split
from model import SiameseResNet34

ROOT = Path(__file__).resolve().parent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def class_weights(frame, data_dir):
    """1 / sqrt(pixel count), normalised to sum to 3 (rare classes weigh more)."""
    counts = np.zeros(3)
    for _, _, target in ChangeDataset(frame, data_dir):
        counts += np.bincount(target.numpy().ravel(), minlength=3)
    w = 1 / np.sqrt(np.maximum(counts, 1))
    return torch.tensor(w / w.sum() * 3, dtype=torch.float32)


def run_epoch(model, loader, criterion, device, optimizer=None, frozen=False):
    model.train(optimizer is not None)
    if frozen:  # keep the batch-norm statistics of a frozen encoder fixed as well
        for m in (model.bn1, model.layer1, model.layer2, model.layer3, model.layer4):
            m.eval()
    total = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for before, after, target in loader:
            loss = criterion(model(before.to(device), after.to(device)), target.to(device))
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item()
    return total / len(loader)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="folder with <pair>/before.jpg, after_aligned.jpg, mask.png")
    p.add_argument("--splits", default=ROOT / "data_splits.csv")
    p.add_argument("--out", default="weights")
    p.add_argument("--name", default=None)
    p.add_argument("--seed", type=int, default=22)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--diff", choices=["abs", "signed"], default="abs")
    p.add_argument("--swap", action="store_true", help="randomly swap before/after (use with --diff signed)")
    p.add_argument("--freeze-encoder", action="store_true")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--no-pretrained", action="store_true", help="for quick tests only")
    a = p.parse_args()
    if a.swap and a.diff == "abs":
        p.error("--swap needs --diff signed: with |before - after| both orders look identical")

    set_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, val = load_split(a.splits, "train"), load_split(a.splits, "validation")
    train_loader = DataLoader(ChangeDataset(train, a.data, not a.no_augment, a.swap), batch_size=4, shuffle=True)
    val_loader = DataLoader(ChangeDataset(val, a.data), batch_size=4)

    model = SiameseResNet34(pretrained=not a.no_pretrained, diff=a.diff).to(device)
    if a.freeze_encoder:
        for q in model.encoder_parameters():
            q.requires_grad = False
    criterion = nn.CrossEntropyLoss(weight=class_weights(train, a.data).to(device))
    optimizer = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = a.name or f"siamese_{a.diff}_seed{a.seed}"
    best, wait, history = float("inf"), 0, []
    for epoch in range(1, a.epochs + 1):
        tr = run_epoch(model, train_loader, criterion, device, optimizer, a.freeze_encoder)
        va = run_epoch(model, val_loader, criterion, device)
        scheduler.step(va)
        history.append({"epoch": epoch, "train_loss": tr, "val_loss": va})
        print(f"{name} epoch {epoch:2d}  train {tr:.4f}  val {va:.4f}", flush=True)
        if va < best:
            best, wait = va, 0
            torch.save(model.state_dict(), out / f"{name}.pth")
        else:
            wait += 1
            if wait >= a.patience:
                print("Early stopping.")
                break
    pd.DataFrame(history).to_csv(out / f"{name}_history.csv", index=False)


if __name__ == "__main__":
    main()
