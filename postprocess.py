"""Two simple fixes applied after the network. Both are OFF in the reported results.

1. remove_small: delete regions smaller than a minimum area (false alarms).
2. fix_direction: decide Added / Removed again for every region.
   Why: the network uses |before - after|, which is the same if the photos are
   swapped, so it has no information about the direction of a change.
   Idea: where the object is missing, the region looks like its surroundings.
   We compare the colours inside the region with a ring around it, in each
   photo. The photo where they differ MORE is the one that contains the object.
"""
import cv2
import numpy as np


def _components(binary):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        yield labels == i, stats[i]


def remove_small(pred, min_area):
    out = pred.copy()
    for region, stats in _components(pred > 0):
        if stats[cv2.CC_STAT_AREA] < min_area:
            out[region] = 0
    return out


def _contrast(lab, inside, ring):
    """Hellinger distance between colour histograms (0 = same colours, 1 = different)."""
    total = 0.0
    for c in range(3):
        p, _ = np.histogram(lab[..., c][inside], bins=16, range=(0, 256))
        q, _ = np.histogram(lab[..., c][ring], bins=16, range=(0, 256))
        p, q = p / max(p.sum(), 1), q / max(q.sum(), 1)
        total += np.sqrt(max(0.0, 1 - np.sqrt(p * q).sum()))
    return total / 3


def fix_direction(pred, before, after, ring=9):
    """pred: HxW labels 0/1/2. before, after: aligned RGB images of the same size."""
    lab_b = cv2.cvtColor(before, cv2.COLOR_RGB2LAB)
    lab_a = cv2.cvtColor(after, cv2.COLOR_RGB2LAB)
    out, kernel = pred.copy(), np.ones((2 * ring + 1, 2 * ring + 1), np.uint8)
    for region, _ in _components(pred > 0):
        around = (cv2.dilate(region.astype(np.uint8), kernel) > 0) & (pred == 0)
        if not around.any():
            continue
        in_after = _contrast(lab_a, region, around)
        in_before = _contrast(lab_b, region, around)
        out[region] = 1 if in_after >= in_before else 2
    return out
