"""Metrics. All pixel numbers are POOLED: one confusion matrix over all pairs."""
import cv2
import numpy as np


def confusion(target, pred):
    return np.bincount(3 * target.ravel().astype(int) + pred.ravel().astype(int),
                       minlength=9).reshape(3, 3)


def summarize(cm):
    """cm[i, j] = pixels of true class i predicted as class j."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)
    div = lambda a, b: float(a / b) if b else 0.0
    iou = [div(tp[i], cm[i].sum() + cm[:, i].sum() - tp[i]) for i in range(3)]
    found = cm[1:, 1:].sum()  # changed pixels that were marked as changed (any class)
    return {
        "added_iou": iou[1], "removed_iou": iou[2], "change_miou": (iou[1] + iou[2]) / 2,
        "added_precision": div(tp[1], cm[:, 1].sum()), "added_recall": div(tp[1], cm[1].sum()),
        "removed_precision": div(tp[2], cm[:, 2].sum()), "removed_recall": div(tp[2], cm[2].sum()),
        "any_change_iou": div(found, cm.sum() - cm[0, 0]),   # location only, class ignored
        "direction_accuracy": div(tp[1] + tp[2], found),     # right class, given it was found
    }


def regions(mask, class_aware, min_area=3):
    """List of (class, boolean region). class = 0 when classes are merged."""
    out = []
    for c in ((1, 2) if class_aware else (0,)):
        binary = (mask == c) if class_aware else (mask > 0)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
        out += [(c, labels == i) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    return out


def match_instances(target, pred, class_aware=True, iou_threshold=0.5, min_area=3):
    """Greedy one-to-one matching, best IoU first. Returns TP, FP, FN."""
    gt, pr = regions(target, class_aware, min_area), regions(pred, class_aware, min_area)
    scores = []
    for i, (cg, g) in enumerate(gt):
        for j, (cp, p) in enumerate(pr):
            if cg == cp:
                iou = (g & p).sum() / (g | p).sum()
                if iou >= iou_threshold:
                    scores.append((iou, i, j))
    used_g, used_p = set(), set()
    for _, i, j in sorted(scores, reverse=True):
        if i not in used_g and j not in used_p:
            used_g.add(i); used_p.add(j)
    tp = len(used_g)
    return np.array([tp, len(pr) - tp, len(gt) - tp])


def f1(counts):
    tp, fp, fn = counts
    return 2 * tp / max(2 * tp + fp + fn, 1)


def bootstrap_ci(per_pair_cms, key="change_miou", n=2000, seed=0):
    """95% interval: resample the PAIRS with replacement and recompute the metric."""
    rng, cms = np.random.default_rng(seed), np.asarray(per_pair_cms)
    vals = [summarize(cms[rng.integers(0, len(cms), len(cms))].sum(0))[key] for _ in range(n)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
