"""Evaluate one or more checkpoints on one split.

Example:
  python evaluate.py --data DATA_DIR --split validation --weights weights/*.pth
Every checkpoint gets a row per setting: raw, +area, +direction, +both.
With --errors DIR it also saves one picture and one CSV row per region error.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

import metrics as M
from data import load_pair, load_split, to_tensor
from model import CLASS_NAMES, load_model
from postprocess import fix_direction, remove_small

ROOT = Path(__file__).resolve().parent
COLORS = np.array([[0, 0, 0], [50, 120, 255], [255, 60, 60]], np.uint8)  # black, blue, red


@torch.inference_mode()
def predict(model, before, after, device="cpu"):
    b = to_tensor(before.copy()).unsqueeze(0).to(device)
    a = to_tensor(after.copy()).unsqueeze(0).to(device)
    return model(b, a).argmax(1)[0].cpu().numpy().astype(np.uint8)


def variants(pred, before, after, min_area):
    small = remove_small(pred, min_area)
    return {"raw": pred, "+area": small, "+direction": fix_direction(pred, before, after),
            "+both": fix_direction(small, before, after)}


def list_errors(target, pred, min_area=3):
    """Name every wrong region. Each error region gets exactly one category."""
    gt, pr, rows = M.regions(target, False, min_area), M.regions(pred, False, min_area), []
    for _, p in pr:
        overlap = p & (target > 0)
        if not overlap.any():
            rows.append(("false alarm on background", p))
            continue
        true_class = np.bincount(target[overlap], minlength=3).argmax()
        pred_class = np.bincount(pred[overlap], minlength=3).argmax()
        g = max((g for _, g in gt), key=lambda g: (g & p).sum())
        if true_class != pred_class:
            rows.append(("wrong direction", p))
        elif (g & p).sum() / (g | p).sum() < 0.5:
            rows.append(("right place, poor outline (IoU < 0.5)", p))
    rows += [("missed object", g) for _, g in gt if not (g & (pred > 0)).any()]
    return rows


def save_error(path, before, after, target, pred, region, text):
    ys, xs = np.where(region)
    tiles = [before, after, COLORS[target], COLORS[pred]]
    sheet = Image.new("RGB", (4 * 262, 280), "white")
    draw = ImageDraw.Draw(sheet)
    for i, t in enumerate(tiles):
        im = Image.fromarray(np.ascontiguousarray(t).astype(np.uint8))
        ImageDraw.Draw(im).rectangle([xs.min(), ys.min(), xs.max(), ys.max()], outline=(255, 220, 0), width=2)
        sheet.paste(im, (i * 262, 20))
    draw.text((4, 4), text + "   |   before, after, truth, prediction", fill="black")
    sheet.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--splits", default=ROOT / "data_splits.csv")
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--weights", nargs="+", required=True)
    p.add_argument("--diff", choices=["abs", "signed"], default="abs")
    p.add_argument("--min-area", type=int, default=100, help="smallest region kept, in 256x256 pixels")
    p.add_argument("--errors", default=None, help="folder for the error review (raw predictions)")
    p.add_argument("--out", default=None, help="CSV file for the table")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    frame, table = load_split(a.splits, a.split), []
    for w in a.weights:
        model, cms, inst, inst_any, swaps, errors = load_model(w, device, a.diff), {}, {}, {}, [], []
        for _, row in frame.iterrows():
            before, after, target = load_pair(a.data, row["pair_id"], row["label"])
            pred = predict(model, before, after, device)
            swapped = predict(model, after, before, device)
            swaps.append(float((pred == swapped).mean()))
            for name, q in variants(pred, before, after, a.min_area).items():
                cms.setdefault(name, []).append(M.confusion(target, q))
                inst.setdefault(name, []).append(M.match_instances(target, q, True))
                inst_any.setdefault(name, []).append(M.match_instances(target, q, False))
            errors += [(row["pair_id"], c, r, before, after, target, pred) for c, r in list_errors(target, pred)]
        for name in cms:
            lo, hi = M.bootstrap_ci(cms[name])
            table.append({"weights": Path(w).stem, "split": a.split, "setting": name,
                          **M.summarize(np.sum(cms[name], 0)), "ci_low": lo, "ci_high": hi,
                          "instance_f1": M.f1(np.sum(inst[name], 0)),
                          "instance_f1_any_class": M.f1(np.sum(inst_any[name], 0)),
                          "same_output_if_swapped": float(np.mean(swaps))})
        if a.errors:
            folder = Path(a.errors) / Path(w).stem
            folder.mkdir(parents=True, exist_ok=True)
            errors.sort(key=lambda e: -e[2].sum())
            rows = []
            for i, (pair, cat, region, b, af, t, pr) in enumerate(errors, 1):
                save_error(folder / f"{i:03d}_{pair}.png", b, af, t, pr, region, f"{i}. {pair}: {cat}")
                rows.append({"n": i, "pair_id": pair, "category": cat, "area_px": int(region.sum()),
                             "our_note": ""})
            review = pd.DataFrame(rows, columns=["n", "pair_id", "category", "area_px", "our_note"])
            review.to_csv(folder / "errors.csv", index=False)
            print(f"\n{Path(w).stem}: {len(review)} region errors\n", review["category"].value_counts().to_string())

    table = pd.DataFrame(table)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(a.out, index=False)
    show = ["weights", "setting", "added_iou", "removed_iou", "change_miou", "ci_low", "ci_high",
            "any_change_iou", "direction_accuracy", "instance_f1", "same_output_if_swapped"]
    print("\nClasses:", CLASS_NAMES, "\n", table[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
