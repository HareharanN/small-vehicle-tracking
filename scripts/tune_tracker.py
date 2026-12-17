"""Check the tracker's ceiling and sweep its confidence thresholds.

Ceiling: the tracker gets the ground-truth boxes of every bike, parked or not,
without their IDs. Whatever it loses then is the tracker's fault, not the
detector's. Sweep: real cached detections, tuning clip only.

Writes results/tracker_tuning.txt. Run scripts/eval_detector.py first.

Usage: python scripts/tune_tracker.py
"""
import numpy as np

from common import ROOT, load_config, load_ground_truth, load_steps, read_mot
from eval_detector import cache_path
from scoring import score
from svt.tracker import Tracker, moving_rows

BIRTH, CONTINUE = (0.3, 0.35, 0.4, 0.45, 0.5), (0.05, 0.1, 0.15, 0.2, 0.25, 0.3)


def track_clip(detections, steps, cfg, **overrides):
    """Track (frame, x, y, w, h, conf) rows. Returns the moving output as MOT rows."""
    tracker = Tracker({**cfg["tracker"], **overrides})
    for frame in range(1, len(steps)):
        tracker.update(detections[detections[:, 0] == frame, 1:6], steps[frame])
    return moving_rows(tracker.finish(), steps, cfg["moving"])


def main():
    cfg = load_config()
    ev = cfg["evaluation"]
    small_px = cfg["definitions"]["small_px"]
    head = (f"{'':<34}{'MOTA':>7}{'IDF1':>7}{'switches':>10}{'false pos.':>12}{'on parked':>11}"
            f"{'misses':>8}")

    def line(name, r):
        return (f"{name:<34}{r['mota']:>7.1%}{r['idf1']:>7.1%}{r['num_switches']:>10.0f}"
                f"{r['num_false_positives']:>12.0f}{r['on_parked']:>11}{r['num_misses']:>8.0f}")

    lines = ["== Ceiling: ground-truth boxes as detections, IoU 0.5 ==", head]
    for clip in ("tune", "test"):
        boxes = read_mot(ROOT / "data" / f"{clip}_gt.txt")
        perfect = np.column_stack([boxes[:, 0], boxes[:, 2:6], np.ones(len(boxes))])
        output = track_clip(perfect, load_steps(clip), cfg)
        lines.append(line(f"{clip} clip", score(load_ground_truth(clip, small_px), output, 0.5,
                                                ev["ignore_overlap"])))

    gt, steps = load_ground_truth("tune", small_px), load_steps("tune")
    detections = np.load(cache_path(cfg["detector"]["weights"], "tune",
                                    cfg["detector"]["mode"]))["detections"]
    chosen = track_clip(detections, steps, cfg)
    lines += ["", "== Tuning clip, real detections, settings from config.yaml ==", head]
    for iou in ev["iou"]:
        for adjusted in (False, True):
            name = f"IoU {iou}, " + ("adjusted for riders" if adjusted else "untouched labels")
            lines.append(line(name, score(gt, chosen, iou, ev["ignore_overlap"], adjusted)))

    for column, title in (("idf1", "IDF1"), ("mota", "MOTA")):
        lines += ["", f"== Tuning clip, {title} adjusted for riders, IoU 0.5: birth confidence "
                      "(rows) x continue confidence ==",
                  " " * 6 + "".join(f"{c:>8}" for c in CONTINUE)]
        for birth in BIRTH:
            cells = [score(gt, track_clip(detections, steps, cfg, birth_confidence=birth,
                                          continue_confidence=c), 0.5, ev["ignore_overlap"],
                           True)[column] for c in CONTINUE]
            lines.append(f"{birth:<6}" + "".join(f"{v:>8.1%}" for v in cells))
    text = "\n".join(lines)
    (ROOT / "results" / "tracker_tuning.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
