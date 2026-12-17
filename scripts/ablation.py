"""Which tracker choices matter? IoU or distance cost, with or without camera motion.

All four trackers get identical cached detections, and only association changes:
the moving filter always uses camera motion, otherwise every parked bike would
be output and drown the comparison. The IoU tracker gets its best threshold on
the tuning clip, as the distance gate did, so neither side is handicapped.

Writes results/ablation.txt. Run scripts/eval_detector.py first.

Usage: python scripts/ablation.py
"""
import numpy as np

from common import ROOT, iou_matrix, load_config, load_ground_truth, load_steps
from eval_detector import cache_path
from scoring import score
from svt.tracker import Tracker, moving_rows

IOU_THRESHOLDS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4)


class IouTracker(Tracker):
    """The same tracker, matching on 1 - IoU with a fixed lowest overlap."""

    def _cost(self, detections):
        return 1 - iou_matrix(np.array([t.filter.box for t in self._active]), detections)

    def _gates(self):
        return np.full(len(self._active), 1 - self._cfg["min_iou"])


def run(kind, clip, cfg, compensate, min_iou=None):
    """Return (moving output, number of confirmed tracks) for one clip."""
    steps = load_steps(clip)
    detections = np.load(cache_path(cfg["detector"]["weights"], clip,
                                    cfg["detector"]["mode"]))["detections"]
    tracker = kind({**cfg["tracker"], "min_iou": min_iou})
    for frame in range(1, len(steps)):
        tracker.update(detections[detections[:, 0] == frame, 1:6],
                       steps[frame] if compensate else None)
    tracks = tracker.finish()
    return moving_rows(tracks, steps, cfg["moving"]), len(tracks)


def main():
    cfg = load_config()
    ev, small_px = cfg["evaluation"], cfg["definitions"]["small_px"]

    def evaluate(clip, kind, compensate, min_iou=None, min_match=0.5):
        output, tracks = run(kind, clip, cfg, compensate, min_iou)
        return score(load_ground_truth(clip, small_px), output, min_match,
                     ev["ignore_overlap"]), tracks

    lines, best = ["IoU threshold on the tuning clip (strict IDF1 at IoU 0.5)"], {}
    for compensate in (True, False):
        idf1 = {t: evaluate("tune", IouTracker, compensate, t)[0]["idf1"] for t in IOU_THRESHOLDS}
        best[compensate] = max(idf1, key=idf1.get)
        lines.append(f"  camera motion {'on ' if compensate else 'off'}: "
                     + ", ".join(f"{t}: {v:.1%}" for t, v in idf1.items())
                     + f" -> {best[compensate]}")
    for clip in ("test", "tune"):
        lines += ["", f"== {clip} clip, strict ==",
                  f"{'cost':<10}{'camera motion':<15}{'IDF1 @0.5':>10}{'IDF1 @0.3':>10}"
                  f"{'switches @0.5':>15}{'@0.3':>6}{'MOTA @0.5':>11}{'misses':>8}"
                  f"{'false pos.':>12}{'tracks':>8}"]
        for name, kind in (("distance", Tracker), ("IoU", IouTracker)):
            for compensate in (True, False):
                threshold = best[compensate] if kind is IouTracker else None
                (a, tracks), (b, _) = (evaluate(clip, kind, compensate, threshold, m)
                                       for m in (0.5, 0.3))
                lines.append(f"{name:<10}{'on' if compensate else 'off':<15}{a['idf1']:>10.1%}"
                             f"{b['idf1']:>10.1%}{a['num_switches']:>15.0f}"
                             f"{b['num_switches']:>6.0f}{a['mota']:>11.1%}{a['num_misses']:>8.0f}"
                             f"{a['num_false_positives']:>12.0f}{tracks:>8}")
    text = "\n".join(lines)
    (ROOT / "results" / "ablation.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
