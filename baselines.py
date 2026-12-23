"""The two baselines: Otsu thresholding and a frozen DINOv2 linear probe.

Example: python baselines.py --data DATA_DIR --split validation
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from torchvision import transforms

import metrics as M
from data import LABEL_TO_ID, load_pair, load_split
from model import IMAGE_SIZE

ROOT = Path(__file__).resolve().parent
DINO_SIZE, GRID = 224, 16  # 224 / 14-pixel patches = 16 x 16 patches


def otsu(before, after):
    """Threshold |after - before|. Brighter in After -> Added, darker -> Removed."""
    signed = (cv2.cvtColor(after, cv2.COLOR_RGB2GRAY).astype(np.int16)
              - cv2.cvtColor(before, cv2.COLOR_RGB2GRAY).astype(np.int16))
    _, changed = cv2.threshold(np.abs(signed).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return np.where(changed == 0, 0, np.where(signed >= 0, 1, 2)).astype(np.uint8)


class DinoProbe:
    def __init__(self, device):
        self.device = device
        self.net = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval()
        self.tf = transforms.Compose([
            transforms.Resize((DINO_SIZE, DINO_SIZE)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self.probe = LogisticRegression(max_iter=500, class_weight="balanced")

    @torch.inference_mode()
    def features(self, folder):
        f = [self.net.forward_features(self.tf(Image.open(folder / n).convert("RGB")).unsqueeze(0).to(self.device))
             ["x_norm_patchtokens"][0] for n in ("before.jpg", "after_aligned.jpg")]
        return torch.abs(f[1] - f[0]).cpu().numpy()  # 256 patches x 384 features

    def fit(self, frame, data_dir):
        X, y = [], []
        for _, r in frame.iterrows():
            folder = Path(data_dir) / r["pair_id"]
            mask = Image.open(folder / "mask.png").convert("L").resize((GRID, GRID), Image.Resampling.NEAREST)
            X.append(self.features(folder))
            y.append(np.where(np.asarray(mask) > 0, LABEL_TO_ID[r["label"]], 0).ravel())
        self.probe.fit(np.concatenate(X), np.concatenate(y))

    def predict(self, folder):
        grid = self.probe.predict(self.features(folder)).reshape(GRID, GRID).astype(np.uint8)
        return cv2.resize(grid, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--splits", default=ROOT / "data_splits.csv")
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--skip-dino", action="store_true")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    frame, cms = load_split(a.splits, a.split), {"otsu": np.zeros((3, 3))}
    dino = None
    if not a.skip_dino:
        dino = DinoProbe("cuda" if torch.cuda.is_available() else "cpu")
        dino.fit(load_split(a.splits, "train"), a.data)
        cms["dinov2_probe"] = np.zeros((3, 3))
    for _, r in frame.iterrows():
        before, after, target = load_pair(a.data, r["pair_id"], r["label"])
        cms["otsu"] += M.confusion(target, otsu(before, after))
        if dino:
            cms["dinov2_probe"] += M.confusion(target, dino.predict(Path(a.data) / r["pair_id"]))
    table = pd.DataFrame([{"method": k, "split": a.split, **M.summarize(v)} for k, v in cms.items()])
    print(table.round(4).to_string(index=False))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
