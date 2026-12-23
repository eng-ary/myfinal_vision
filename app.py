"""Live demo.  Run: python app.py --weights weights/siamese_main_seed22.pth [--share]"""
import argparse
import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from PIL import ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align import AlignmentError, align, limit_size  # noqa: E402
from evaluate import COLORS, predict  # noqa: E402
from model import IMAGE_SIZE, load_model  # noqa: E402
from postprocess import fix_direction, remove_small  # noqa: E402

try:  # lets iPhone HEIC photos open
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

AUTO, ALREADY = "Align automatically (SIFT + RANSAC)", "Photos are already aligned"


def analyse(model, before, after, mode, direction_fix, min_area_percent):
    if before is None or after is None:
        raise gr.Error("Upload both photos first.")
    # Respect the phone's rotation tag and limit the size so SIFT stays fast.
    before = limit_size(np.asarray(ImageOps.exif_transpose(before).convert("RGB")))
    after = limit_size(np.asarray(ImageOps.exif_transpose(after).convert("RGB")))
    h, w = before.shape[:2]
    if mode == AUTO:
        try:
            after, valid, info = align(before, after)
        except AlignmentError as e:
            raise gr.Error(f"{e} Try two photos taken from the same spot.")
        note = (f"{info['inliers']} of {info['matches']} matches are inliers ({info['ratio']:.0%}), "
                f"{info['valid']:.0%} of the scene overlaps")
    else:
        if after.shape != before.shape:
            raise gr.Error("Aligned photos must have the same size. Use automatic alignment.")
        valid, note = np.ones((h, w), np.uint8), "skipped"

    size = (IMAGE_SIZE, IMAGE_SIZE)
    b256 = cv2.resize(before, size, interpolation=cv2.INTER_AREA)
    a256 = cv2.resize(after, size, interpolation=cv2.INTER_AREA)
    pred = predict(model, b256, a256)
    pred[cv2.resize(valid, size, interpolation=cv2.INTER_NEAREST) == 0] = 0
    pred = remove_small(pred, min_area_percent / 100 * IMAGE_SIZE ** 2)
    if direction_fix:
        pred = fix_direction(pred, b256, a256)

    full = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
    colored, overlay = COLORS[full], after.copy()
    changed = full > 0
    overlay[changed] = (0.5 * after[changed] + 0.5 * colored[changed]).astype(np.uint8)
    counts, thick = {1: 0, 2: 0}, max(2, max(h, w) // 300)
    for c, name in ((1, "Added"), (2, "Removed")):
        n, _, stats, _ = cv2.connectedComponentsWithStats((full == c).astype(np.uint8), connectivity=8)
        for x, y, bw, bh, area in stats[1:n]:
            if area < 0.0005 * h * w:
                continue
            counts[c] += 1
            color = tuple(int(v) for v in COLORS[c])
            cv2.rectangle(overlay, (x, y), (x + bw, y + bh), color, thick)
            cv2.putText(overlay, name, (x, max(30, y - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                        max(h, w) / 1100, color, thick, cv2.LINE_AA)
    text = (f"**Added regions:** {counts[1]}   |   **Removed regions:** {counts[2]}\n\n"
            f"Alignment: {note}\n\nBlue = Added, red = Removed. Regions are connected areas, "
            "not exact object counts. A person should check the result.")
    return after, overlay, colored, text


def build(model):
    with gr.Blocks(title="What Changed?") as demo:
        gr.Markdown("# What Changed?\nUpload two photos of the same place, taken from about the same spot.")
        with gr.Row():
            before = gr.Image(label="Before", type="pil", height=320)
            after = gr.Image(label="After", type="pil", height=320)
        mode = gr.Radio([AUTO, ALREADY], value=AUTO, label="Alignment")
        with gr.Accordion("Options", open=False):
            direction = gr.Checkbox(False, label="Re-check Added / Removed from the colours around each region (experimental)")
            area = gr.Slider(0, 2, value=0.1, step=0.05, label="Ignore regions smaller than (% of the image)")
        button = gr.Button("Find changes", variant="primary")
        text = gr.Markdown()
        with gr.Row():
            overlay = gr.Image(label="Result", height=380)
            mask = gr.Image(label="Predicted mask", height=380)
        aligned = gr.Image(label="After photo, aligned to Before", height=300)
        button.click(lambda *x: analyse(model, *x), [before, after, mode, direction, area],
                     [aligned, overlay, mask, text])
    return demo


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", default="weights/siamese_main_seed22.pth")
    p.add_argument("--diff", choices=["abs", "signed"], default="abs")
    p.add_argument("--share", action="store_true", help="create a temporary public link (needed in Colab)")
    a = p.parse_args()
    build(load_model(a.weights, diff=a.diff)).launch(share=a.share)
