"""Save close-ups of small moving targets the detector missed.

A miss here has no detection at IoU 0.3 above --conf, so these are genuinely
missed vehicles and not just loosely placed boxes. Each image shows the plain
crop beside the annotated one: red = missed target, green = other labelled
two-wheelers, yellow = detections with their confidence.

Usage: python scripts/show_misses.py [--weights FILE] [--mode MODE] [--conf 0.1]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from common import ROOT, load_config, load_ground_truth
from eval_detector import cache_path, match
from svt.detector import MODES
from svt.render import draw_text
from svt.video_io import read_frames

PER_CLIP, HALF_W, HALF_H, ZOOM = 3, 80, 60, 4
RED, GREEN, YELLOW = (60, 60, 255), (0, 220, 0), (0, 230, 255)


def close_up(frame, target, others, detections):
    """Plain and annotated crop around one target, side by side."""
    cx = int(np.clip(target[2] + target[4] / 2, HALF_W, frame.shape[1] - HALF_W))
    cy = int(np.clip(target[3] + target[5] / 2, HALF_H, frame.shape[0] - HALF_H))
    x0, y0 = cx - HALF_W, cy - HALF_H
    plain = cv2.resize(frame[y0:y0 + 2 * HALF_H, x0:x0 + 2 * HALF_W], None, fx=ZOOM, fy=ZOOM,
                       interpolation=cv2.INTER_CUBIC)
    marked = plain.copy()

    def box(xywh, colour, text=""):
        x, y = ((xywh[:2] - (x0, y0)) * ZOOM).round().astype(int)
        w, h = (xywh[2:4] * ZOOM).round().astype(int)
        if x + w < 0 or y + h < 0 or x > marked.shape[1] or y > marked.shape[0]:
            return
        cv2.rectangle(marked, (x, y), (x + w, y + h), colour, 2)
        if text:
            draw_text(marked, text, max(x, 0), y - 2, colour, 0.5)

    for other in others:
        box(other[2:6], GREEN)
    for det in detections:
        box(det[1:5], YELLOW, f"{det[5]:.2f}")
    box(target[2:6], RED, f"missed {target[4]:.0f}x{target[5]:.0f} px")
    return np.hstack([plain, np.full((plain.shape[0], 6, 3), 255, np.uint8), marked])


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default=cfg["detector"]["weights"])
    parser.add_argument("--mode", choices=MODES, default=cfg["detector"]["mode"])
    parser.add_argument("--conf", type=float, default=0.1)
    args = parser.parse_args()

    out = ROOT / "outputs" / "missed" / Path(args.weights).stem
    out.mkdir(parents=True, exist_ok=True)
    rng, sheet = np.random.default_rng(0), []
    for clip in cfg["data"]["clips"]:
        gt = load_ground_truth(clip, cfg["definitions"]["small_px"])
        dets = np.load(cache_path(args.weights, clip, args.mode))["detections"]
        dets = dets[dets[:, 5] >= args.conf]
        found, _, _ = match(gt, dets, 0.3, cfg["evaluation"]["ignore_overlap"])
        missed = gt.rows[gt.moving & gt.small & (found == 0)]
        # Random vehicles, one frame each: a fair sample, not the worst cases.
        ids = rng.choice(np.unique(missed[:, 1]), PER_CLIP, replace=False)
        picks = {int(row[0]): row for row in
                 (rng.choice(missed[missed[:, 1] == i]) for i in ids)}
        for number, frame in enumerate(read_frames(ROOT / "data" / f"{clip}.mp4"), start=1):
            if number in picks:
                target = picks[number]
                others = gt.rows[(gt.rows[:, 0] == number) & (gt.rows[:, 1] != target[1])]
                image = close_up(frame, target, others, dets[dets[:, 0] == number])
                draw_text(image, f"{clip} clip, frame {number}, ID {int(target[1])}", 4, 22,
                          (255, 255, 255), 0.5)
                cv2.imwrite(str(out / f"{clip}_{number:04d}_id{int(target[1])}.png"), image)
                sheet.append(image)
    sheet = [cv2.resize(i, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA) for i in sheet]
    gap = np.full((8, sheet[0].shape[1], 3), 255, np.uint8)
    columns = [np.vstack([x for i in sheet[c::2] for x in (i, gap)][:-1]) for c in (0, 1)]
    divider = np.full((columns[0].shape[0], 8, 3), 255, np.uint8)
    joined = np.hstack([columns[0], divider, columns[1]])
    cv2.imwrite(str(ROOT / "results" / f"missed_{Path(args.weights).stem}.jpg"), joined,
                [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
