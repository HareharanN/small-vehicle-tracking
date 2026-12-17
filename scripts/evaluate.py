"""Score the tracker on the test clip and explain where its misses come from.

Uses the cached detections, so it gives the same boxes as run.py. Three scores:
  strict        untouched labels
  adjusted      output on labelled riders whose bike is unlabelled is dropped
  hand-checked  strict, minus output on tracks judged by eye to be real moving
                bikes without a label (results/hand_check.csv)

Writes results/metrics_<clip>.txt. Run scripts/eval_detector.py first.

Usage: python scripts/evaluate.py [--clip test]
"""
import argparse
import csv

import numpy as np

from common import ROOT, in_ignore_area, iou_matrix, load_config, load_ground_truth, load_steps
from eval_detector import cache_path
from scoring import best_pairs, score
from svt.tracker import Tracker, moving_rows
from svt.video_io import read_frames

HAND_CHECK = ROOT / "results" / "hand_check.csv"
NOWHERE_NEAR = 0.1  # IoU below which a box is not on a labelled vehicle at all
REASONS = [
    ("detector", "nothing detected near the bike"),
    ("detector", "detected, but the box is too loose to count"),
    ("too weak", "detected, but below the confidence that continues a track"),
    ("tracker", "birth: before the vehicle's first track, or it never got one"),
    ("tracker", "track ended: after or between its tracks"),
    ("tracker", "moving filter: tracked, but judged parked or unknown"),
    ("tracker", "other: output there was given to a neighbouring vehicle"),
]


def track(detections, steps, cfg):
    """Return every confirmed track for (frame, x, y, w, h, conf) rows."""
    tracker = Tracker(cfg["tracker"])
    for frame in range(1, len(steps)):
        tracker.update(detections[detections[:, 0] == frame, 1:6], steps[frame])
    return tracker.finish()


def unlabelled(gt, output, ignore_overlap):
    """True for output rows away from every labelled two-wheeler and ignore area."""
    result = np.zeros(len(output), bool)
    for frame in np.unique(output[:, 0]):
        now = output[:, 0] == frame
        boxes = output[now, 2:6]
        overlap = iou_matrix(boxes, gt.rows[gt.rows[:, 0] == frame, 2:6]).max(axis=1, initial=0)
        ignored = in_ignore_area(boxes, gt.ignore[gt.ignore[:, 0] == frame, 2:6], ignore_overlap)
        result[now] = (overlap < NOWHERE_NEAR) & ~ignored
    return result


def hand_checked(gt, output, ignore_overlap):
    """Drop unlabelled output on tracks that were judged to be real moving bikes."""
    excused = np.zeros(len(output), bool)
    with open(HAND_CHECK, encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            mine = output[:, 1] == int(row["track"])
            # The verdicts belong to one exact run; other settings renumber the tracks.
            if mine.sum() != int(row["boxes"]):
                raise ValueError("the tracks changed: redo results/hand_check.csv with "
                                 "scripts/show_false_tracks.py")
            if row["verdict"] == "moving bike":
                excused |= (mine & (output[:, 0] >= int(row["first_frame"]))
                            & (output[:, 0] <= int(row["last_frame"])))
    return output[~(unlabelled(gt, output, ignore_overlap) & excused)]


def explain_misses(gt, detections, tracks, output, min_iou, continue_confidence):
    """Count missed moving boxes by cause: an index into REASONS per miss.

    The first matching cause wins, from the detector onwards, so each miss is
    charged to the earliest stage that failed.
    """
    claimed = np.array([[f, *box] for t in tracks for f, box in zip(t.frames, t.boxes)])
    misses, tracked_at = [], {}
    for frame in np.unique(gt.rows[:, 0]):
        truth = gt.rows[(gt.rows[:, 0] == frame) & gt.moving]
        ious = [iou_matrix(truth[:, 2:6], rows[rows[:, 0] == frame][:, columns]) for rows, columns
                in ((detections, slice(1, 5)), (output, slice(2, 6)), (claimed, slice(1, 5)))]
        strong = detections[detections[:, 0] == frame, 5] >= continue_confidence
        found = best_pairs(truth[:, 2:6], output[output[:, 0] == frame, 2:6], min_iou) >= 0
        for i, row in enumerate(truth):
            near, good = ious[0][i].max(initial=0), ious[0][i] >= min_iou
            on_track = ious[2][i].max(initial=0) >= min_iou
            if on_track:
                tracked_at.setdefault(row[1], []).append(frame)
            if found[i]:
                continue
            if not good.any():
                reason = 0 if near < NOWHERE_NEAR else 1
            elif not (good & strong).any():
                reason = 2
            elif not on_track:
                reason = 3  # or 4, once every frame of the vehicle is known
            else:
                reason = 6 if ious[1][i].max(initial=0) >= min_iou else 5
            misses.append((frame, row[1], reason))
    return np.array([4 if reason == 3 and frame > min(tracked_at.get(vehicle, [np.inf]))
                     else reason for frame, vehicle, reason in misses], int)


def recall_by_condition(gt, output, clip, min_iou):
    """Report lines: share of moving boxes found by size, brightness and time."""
    truth, found, light = gt.rows[gt.moving], [], []
    for number, frame in enumerate(read_frames(ROOT / "data" / f"{clip}.mp4"), start=1):
        grey = frame.mean(axis=2)
        now = truth[truth[:, 0] == number]  # rows are in frame order, so lists line up
        found += list(best_pairs(now[:, 2:6], output[output[:, 0] == number, 2:6], min_iou) >= 0)
        for x, y, w, h in now[:, 2:6]:  # the box and half its size around it
            area = grey[int(max(y - h / 2, 0)):int(y + 1.5 * h) + 1,
                        int(max(x - w / 2, 0)):int(x + 1.5 * w) + 1]
            light.append(area.mean())
    found = np.array(found)
    lines = ["", f"Share of moving boxes found, IoU {min_iou}"]
    for name, values, edges in (
            ("box size, px", np.sqrt(truth[:, 4] * truth[:, 5]), (0, 15, 25, 40, 1000)),
            ("brightness, 0-255", np.array(light), (0, 50, 80, 160, 256)),
            ("time, s", truth[:, 0] / 10, (0, 5.45, 10.85, 16.25, 21.65, 27.05, 33))):
        for low, high in zip(edges, edges[1:]):
            inside = (values >= low) & (values < high)
            if inside.any():
                lines.append(f"  {name:<20}{low:>6} to {high:<6}{found[inside].mean():>6.0%}"
                             f"  of {inside.sum()}")
    return lines


def main():
    cfg = load_config()
    ev, small_px = cfg["evaluation"], cfg["definitions"]["small_px"]
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip", default="test", choices=cfg["data"]["clips"])
    clip = parser.parse_args().clip

    gt, steps = load_ground_truth(clip, small_px), load_steps(clip)
    detections = np.load(cache_path(cfg["detector"]["weights"], clip,
                                    cfg["detector"]["mode"]))["detections"]
    tracks = track(detections, steps, cfg)
    output = moving_rows(tracks, steps, cfg["moving"])

    versions = [("strict", output, False), ("adjusted for riders", output, True)]
    if clip == "test" and HAND_CHECK.exists():
        versions.append(("hand-checked", hand_checked(gt, output, ev["ignore_overlap"]), False))
    lines = [f"{clip} clip: {len(np.unique(output[:, 1]))} output tracks, {len(output)} boxes",
             f"{'':<42}{'IDF1':>7}{'switches':>10}{'MOTA':>8}{'false pos.':>12}{'on parked':>11}"
             f"{'misses':>8}{'of boxes':>10}{'vehicles':>10}"]
    for group, limit in (("all moving", None), ("small moving", small_px)):
        counted = gt.moving & gt.small if limit else gt.moving
        for iou in ev["iou"]:
            for name, rows, adjusted in versions:
                r = score(gt, rows, iou, ev["ignore_overlap"], adjusted, limit)
                lines.append(
                    f"{f'{group}, IoU {iou}, {name}':<42}{r['idf1']:>7.1%}{r['num_switches']:>10.0f}"
                    f"{r['mota']:>8.1%}{r['num_false_positives']:>12.0f}{r['on_parked']:>11}"
                    f"{r['num_misses']:>8.0f}{counted.sum():>10}{r['num_unique_objects']:>10.0f}")

    for iou in ev["iou"]:
        reasons = explain_misses(gt, detections, tracks, output, iou,
                                 cfg["tracker"]["continue_confidence"])
        counts = np.bincount(reasons, minlength=len(REASONS))
        lines += ["", f"Why {len(reasons)} of {gt.moving.sum()} moving boxes were missed, IoU {iou}"]
        lines += [f"  {stage:<10}{text:<62}{n:>6}{n / max(len(reasons), 1):>6.0%}"
                  for (stage, text), n in zip(REASONS, counts)]
    lines += recall_by_condition(gt, output, clip, 0.3)
    text = "\n".join(lines)
    (ROOT / "results" / f"metrics_{clip}.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
