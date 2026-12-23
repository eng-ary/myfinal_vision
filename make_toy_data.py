"""Make a toy dataset to test direction learning without any private photos.

Each pair is a blurred random background with one red disc that is Added or
Removed, using the same pair ids, labels and splits as the real dataset.
Example: python make_toy_data.py --out toy_data
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="toy_data")
    out = Path(p.parse_args().out)
    rng = np.random.default_rng(0)
    for _, row in pd.read_csv(ROOT / "data_splits.csv").iterrows():
        folder = out / row["pair_id"]
        folder.mkdir(parents=True, exist_ok=True)
        empty = cv2.resize(rng.integers(60, 200, (24, 32, 3), np.uint8), (640, 480), interpolation=cv2.INTER_CUBIC)
        with_disc, mask = empty.copy(), np.zeros((480, 640), np.uint8)
        if row["label"] != "No Change":
            centre = (int(rng.integers(120, 520)), int(rng.integers(120, 360)))
            radius = int(rng.integers(40, 90))
            cv2.circle(with_disc, centre, radius, (20, 20, 255), -1)
            cv2.circle(mask, centre, radius, 255, -1)
        before, after = (with_disc, empty) if row["label"] == "Removed" else (empty, with_disc)
        for name, image in (("before.jpg", before), ("after_aligned.jpg", after), ("mask.png", mask)):
            cv2.imwrite(str(folder / name), image)
    print("Saved toy pairs in", out)
