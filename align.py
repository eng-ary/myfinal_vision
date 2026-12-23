"""SIFT + RANSAC alignment used in the demo (warps After into the Before frame).

Note: this is the demo aligner. In the training data, 27 pairs reused a saved
homography and the remaining pairs were aligned with ORB + RANSAC (notebook 01).
"""
import cv2
import numpy as np

MAX_SIDE = 1600
MIN_INLIERS, MIN_INLIER_RATIO, MIN_VALID = 30, 0.20, 0.50


class AlignmentError(ValueError):
    pass


def limit_size(rgb, max_side=MAX_SIDE):
    h, w = rgb.shape[:2]
    s = max_side / max(h, w)
    return rgb if s >= 1 else cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def align(before, after):
    """Return (aligned_after, valid_mask, info). Raise AlignmentError if unreliable."""
    h, w = before.shape[:2]
    sift = cv2.SIFT_create(nfeatures=4000)
    kb, db = sift.detectAndCompute(cv2.cvtColor(before, cv2.COLOR_RGB2GRAY), None)
    ka, da = sift.detectAndCompute(cv2.cvtColor(after, cv2.COLOR_RGB2GRAY), None)
    if db is None or da is None or len(db) < 2:
        raise AlignmentError("Not enough visual features to align the photos.")

    # Lowe ratio test: keep a match only if it is clearly better than the second best.
    pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < MIN_INLIERS:
        raise AlignmentError(f"Only {len(good)} good matches (need {MIN_INLIERS}).")

    pa = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pb = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inlier_mask = cv2.findHomography(pa, pb, cv2.RANSAC, 4.0)
    if H is None or not np.isfinite(H).all():
        raise AlignmentError("RANSAC could not estimate a homography.")
    inliers = int(inlier_mask.sum())
    ratio = inliers / len(good)
    if inliers < MIN_INLIERS or ratio < MIN_INLIER_RATIO:
        raise AlignmentError(f"Alignment rejected: {inliers} inliers ({ratio:.0%}).")

    aligned = cv2.warpPerspective(after, H, (w, h))
    valid = cv2.warpPerspective(np.ones(after.shape[:2], np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
    valid = cv2.erode(valid, np.ones((7, 7), np.uint8))  # drop the black warp border
    if valid.mean() < MIN_VALID:
        raise AlignmentError(f"Only {valid.mean():.0%} of the scene overlaps.")
    return aligned, valid, {"matches": len(good), "inliers": inliers, "ratio": ratio,
                            "valid": float(valid.mean())}
