"""5-fold cross-validation: every pair is tested once by a model that never saw it.

For fold k: test = fold k, validation = fold k+1 (used only to pick the epoch),
training = the other three folds. The five confusion matrices are added together.
Example: python cross_validate.py --data DATA_DIR --out cv_abs
Finished folds are kept, so the command can be run again after an interruption.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

import metrics as M
from data import load_pair
from evaluate import predict
from model import load_model

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="cv_abs")
    p.add_argument("--diff", choices=["abs", "signed"], default="abs")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--seed", type=int, default=22)
    p.add_argument("--no-pretrained", action="store_true", help="for quick tests only")
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(HERE / "data_splits.csv")[["pair_id", "label"]]
    pairs = pairs.sort_values("pair_id").reset_index(drop=True)
    folds = np.zeros(len(pairs), dtype=int)
    splitter = StratifiedKFold(a.folds, shuffle=True, random_state=42)
    for k, (_, test) in enumerate(splitter.split(pairs, pairs["label"])):
        folds[test] = k

    device, cms = "cuda" if torch.cuda.is_available() else "cpu", []
    for k in range(a.folds):
        split = np.where(folds == k, "test", np.where(folds == (k + 1) % a.folds, "validation", "train"))
        frame = pairs.assign(split=split)
        frame.to_csv(out / f"fold{k}.csv", index=False)
        if not (out / f"fold{k}_history.csv").exists():  # written only when training has finished
            command = [sys.executable, str(HERE / "train.py"), "--data", a.data, "--splits", str(out / f"fold{k}.csv"),
                       "--out", str(out), "--name", f"fold{k}", "--seed", str(a.seed), "--epochs", str(a.epochs),
                       "--diff", a.diff]
            command += ["--swap"] if a.diff == "signed" else []
            command += ["--no-pretrained"] if a.no_pretrained else []
            subprocess.run(command, check=True)
        model = load_model(out / f"fold{k}.pth", device, a.diff)
        for _, row in frame[frame["split"] == "test"].iterrows():
            before, after, target = load_pair(a.data, row["pair_id"], row["label"])
            cms.append(M.confusion(target, predict(model, before, after, device)))

    total = np.sum(cms, 0)
    low, high = M.bootstrap_ci(cms)
    result = {"pairs_tested": len(cms), "diff": a.diff, **M.summarize(total), "ci_low": low, "ci_high": high,
              "confusion_matrix": total.tolist()}
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
