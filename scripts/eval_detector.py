"""Run the detector in each mode, cache its output and measure recall and precision.

Detections are cached in outputs/detections/<model>_<clip>_<mode>.npz so the
tracker and the ablation work from identical boxes without rerunning the GPU.

Usage: python scripts/eval_detector.py [--weights FILE] [--device auto] [--fresh]
"""
import argparse
import time
from pathlib import Path

import numpy as np

from common import ROOT, in_ignore_area, iou_matrix, load_config, load_ground_truth
from svt.detector import MODES, Detector
from svt.device import pick_device, synchronize
from svt.video_io import read_frames

WARM_UP_FRAMES = 20  # the first passes compile kernels and would inflate the time


def cache_path(weights, clip, mode):
    return ROOT / "outputs" / "detections" / f"{Path(weights).stem}_{clip}_{mode}.npz"


def load_detections(cfg, clip):
    """Cached boxes of the configured detector: frame, x, y, w, h, confidence."""
    return np.load(cache_path(cfg["detector"]["weights"], clip,
                              cfg["detector"]["mode"]))["detections"]


def run_detector(detector, clip, device):
    """Detect on every frame. Returns (rows of frame, x, y, w, h, conf; ms per frame)."""
    frames = list(read_frames(ROOT / "data" / f"{clip}.mp4"))  # decoding is not timed here
    for frame in frames[:WARM_UP_FRAMES]:
        detector(frame)
    rows, seconds = [], []
    for number, frame in enumerate(frames, start=1):
        synchronize(device)
        start = time.perf_counter()
        found = detector(frame)
        synchronize(device)
        seconds.append(time.perf_counter() - start)
        rows.append(np.column_stack([np.full(len(found), number), found]))
    return np.concatenate(rows), 1000 * np.mean(seconds)


def match(gt, detections, min_iou, ignore_overlap):
    """Pair detections with ground truth once, for every confidence threshold.

    Detections are taken from most to least confident and each claims its best
    free box. Raising the threshold only removes detections from the end, so
    the pairs above it stay valid.

    Returns (confidence of the detection that found each ground-truth row, 0 if
    missed; confidences of true positives; confidences of false positives).
    """
    found = np.zeros(len(gt.rows))
    true_conf, false_conf = [], []
    for frame in np.unique(np.concatenate([gt.rows[:, 0], detections[:, 0]])):
        truth = np.flatnonzero(gt.rows[:, 0] == frame)
        dets = detections[detections[:, 0] == frame]
        dets = dets[np.argsort(-dets[:, 5])]
        ious = iou_matrix(dets[:, 1:5], gt.rows[truth, 2:6])
        ignored = in_ignore_area(dets[:, 1:5], gt.ignore[gt.ignore[:, 0] == frame, 2:6],
                                 ignore_overlap)
        for det, row, skip in zip(dets, ious, ignored):
            best = row.argmax() if len(row) else -1
            if best >= 0 and row[best] >= min_iou:
                found[truth[best]] = det[5]
                ious[:, best] = 0
                true_conf.append(det[5])
            elif not skip:
                false_conf.append(det[5])
    return found, np.array(true_conf), np.array(false_conf)


class Scores:
    """Recall per target group, and precision, at any confidence."""

    def __init__(self, gt, detections, min_iou, ignore_overlap):
        self.found, self._tp, self._fp = match(gt, detections, min_iou, ignore_overlap)
        self._groups = {"all": np.ones(len(gt.rows), bool), "moving": gt.moving,
                        "small moving": gt.moving & gt.small}

    def recall(self, group, conf):
        return (self.found[self._groups[group]] >= conf).mean()

    def precision(self, conf):
        tp, fp = (self._tp >= conf).sum(), (self._fp >= conf).sum()
        return tp / (tp + fp) if tp + fp else 1.0

    def gate_confidence(self, min_precision):
        """Lowest confidence from which precision stays at or above the minimum."""
        grid = np.round(np.arange(0.01, 1, 0.01), 2)
        bad = [c for c in grid if self.precision(c) < min_precision]
        return round(max(bad, default=0.0) + 0.01, 2)


def main():
    cfg = load_config()
    ev = cfg["evaluation"]
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default=cfg["detector"]["weights"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--fresh", action="store_true", help="ignore cached detections")
    args = parser.parse_args()
    device = pick_device(args.device)
    name = Path(args.weights).stem

    lines = [f"model {name}, device {device}. Precision counts every two-wheeler, parked or not."]
    for clip in ("tune", "test"):
        gt = load_ground_truth(clip, cfg["definitions"]["small_px"])
        lines += ["", f"== {clip} clip: {len(gt.rows)} boxes, {gt.moving.sum()} moving, "
                      f"{(gt.moving & gt.small).sum()} small and moving =="]
        head = f"{'mode':<12}{'ms/frame':>9}{'conf':>7}"
        for iou in ev["iou"]:
            head += f" | IoU {iou}: {'all':>5}{'moving':>8}{'small mov.':>12}{'precision':>11}"
        lines.append(head)
        for mode in MODES:
            path = cache_path(args.weights, clip, mode)
            if args.fresh or not path.exists():
                detections, ms = run_detector(
                    Detector(cfg["detector"], device, mode, args.weights), clip, device)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, detections=detections, ms=ms, device=device)
            cached = np.load(path)
            scores = [Scores(gt, cached["detections"], iou, ev["ignore_overlap"])
                      for iou in ev["iou"]]
            gate = scores[0].gate_confidence(ev["gate_precision"])
            for conf in sorted({0.01, 0.05, 0.1, 0.2, 0.3, 0.5, gate}):
                line = f"{mode:<12}{float(cached['ms']):>9.1f}{conf:>7.2f}"
                for s in scores:
                    line += (f" |          {s.recall('all', conf):>5.0%}"
                             f"{s.recall('moving', conf):>8.0%}"
                             f"{s.recall('small moving', conf):>12.0%}{s.precision(conf):>11.0%}")
                lines.append(line + ("  <- gate" if conf == gate else ""))
    text = "\n".join(lines)
    (ROOT / "results" / f"detector_{name}.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
