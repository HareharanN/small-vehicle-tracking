"""Contact sheet of the output tracks behind the false positives, to judge by eye.

A track is shown if most of its boxes are false positives at IoU 0.5, or if at
least 10 of them are away from any label. Each one gets four crops, spread over
its unlabelled boxes, or over its false ones if it has fewer than four: yellow = our box, green = labelled
two-wheelers, blue = labelled people. The verdicts go in results/hand_check.csv.

Usage: python scripts/show_false_tracks.py [--clip test]
"""
import argparse

import cv2
import numpy as np

from common import ROOT, in_ignore_area, load_config, load_ground_truth, load_steps
from eval_detector import cache_path
from evaluate import track, unlabelled
from scoring import best_pairs
from svt.render import draw_text
from svt.tracker import moving_rows
from svt.video_io import read_frames

CROPS, HALF, ZOOM, PER_ROW, MIN_UNLABELLED = 4, 36, 4, 3, 10
YELLOW, GREEN, BLUE, WHITE = (0, 230, 255), (0, 220, 0), (255, 140, 60), (255, 255, 255)


def false_positives(gt, output, min_iou, ignore_overlap):
    """True for the output rows that the strict score counts as false positives."""
    result = np.zeros(len(output), bool)
    for frame in np.unique(output[:, 0]):
        now = output[:, 0] == frame
        truth = gt.rows[(gt.rows[:, 0] == frame) & gt.moving, 2:6]
        ignored = in_ignore_area(output[now, 2:6], gt.ignore[gt.ignore[:, 0] == frame, 2:6],
                                 ignore_overlap)
        result[now] = (best_pairs(output[now, 2:6], truth, min_iou) < 0) & ~ignored
    return result


def crop(frame, row, gt):
    """Enlarged surroundings of one output box with every relevant label drawn."""
    cx = int(np.clip(row[2] + row[4] / 2, HALF, frame.shape[1] - HALF))
    cy = int(np.clip(row[3] + row[5] / 2, HALF, frame.shape[0] - HALF))
    image = cv2.resize(frame[cy - HALF:cy + HALF, cx - HALF:cx + HALF], None, fx=ZOOM, fy=ZOOM,
                       interpolation=cv2.INTER_CUBIC)
    for rows, colour in ((gt.people, BLUE), (gt.rows, GREEN), (row[None], YELLOW)):
        for box in rows[rows[:, 0] == row[0], 2:6]:
            x, y = ((box[:2] - (cx - HALF, cy - HALF)) * ZOOM).round().astype(int)
            w, h = (box[2:] * ZOOM).round().astype(int)
            cv2.rectangle(image, (x, y), (x + w, y + h), colour, 1)
    draw_text(image, f"frame {int(row[0])}", 2, 2 * HALF * ZOOM - 2, WHITE)
    return image


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip", default="test", choices=cfg["data"]["clips"])
    clip = parser.parse_args().clip
    gt, steps = load_ground_truth(clip, cfg["definitions"]["small_px"]), load_steps(clip)
    detections = np.load(cache_path(cfg["detector"]["weights"], clip,
                                    cfg["detector"]["mode"]))["detections"]
    output = moving_rows(track(detections, steps, cfg), steps, cfg["moving"])
    ignore_overlap = cfg["evaluation"]["ignore_overlap"]
    wrong = false_positives(gt, output, 0.5, ignore_overlap)
    alone = unlabelled(gt, output, ignore_overlap)

    frames, cells, shown = list(read_frames(ROOT / "data" / f"{clip}.mp4")), [], 0
    for track_id in np.unique(output[:, 1]):
        mine = output[:, 1] == track_id
        if wrong[mine].mean() <= 0.5 and alone[mine].sum() < MIN_UNLABELLED:
            continue
        rows, shown = output[mine], shown + wrong[mine].sum()
        of_interest = rows[alone[mine] if alone[mine].sum() >= CROPS else wrong[mine]]
        picks = of_interest[np.linspace(0, len(of_interest) - 1, CROPS).round().astype(int)]
        cell = np.hstack([crop(frames[int(row[0]) - 1], row, gt) for row in picks])
        draw_text(cell, f"track {int(track_id)}: {len(rows)} boxes, {wrong[mine].sum()} false, "
                        f"{alone[mine].sum()} unlabelled", 2, 18, WHITE, 0.5)
        cells.append(cv2.copyMakeBorder(cell, 0, 6, 0, 6, cv2.BORDER_CONSTANT, value=WHITE))
        print(f"track {int(track_id):>3}: frames {int(rows[0, 0])}-{int(rows[-1, 0])}, "
              f"{len(rows)} boxes, {wrong[mine].sum()} false, {alone[mine].sum()} unlabelled")
    cells += [np.full_like(cells[0], 255)] * (-len(cells) % PER_ROW)
    sheet = np.vstack([np.hstack(cells[i:i + PER_ROW]) for i in range(0, len(cells), PER_ROW)])
    cv2.imwrite(str(ROOT / "results" / f"false_tracks_{clip}.jpg"), sheet,
                [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(f"{shown} of {wrong.sum()} false boxes are on these tracks")


if __name__ == "__main__":
    main()
