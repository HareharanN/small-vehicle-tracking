"""Shared by the scripts: repo paths, config, and the two annotation formats."""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # lets `python scripts/x.py` import svt

from svt.boxes import intersections, iou_matrix  # noqa: E402, F401

# VisDrone columns: frame, id, x, y, w, h, score, category, truncation, occlusion
FRAME, ID, X, Y, W, H, SCORE, CATEGORY, TRUNCATION, OCCLUSION = range(10)
IGNORED_REGION, PEOPLE, BICYCLE, TRICYCLE, AWNING_TRICYCLE, MOTOR = 0, 2, 3, 7, 8, 10
TWO_WHEELERS = (BICYCLE, MOTOR)


def load_config():
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def read_visdrone(path):
    """Load a VisDrone annotation file as an (N, 10) integer array."""
    return np.loadtxt(path, delimiter=",", dtype=int, usecols=range(10), ndmin=2)


def read_mot(path):
    """Load a MOT file: frame, id, x, y, w, h, conf, class, visibility."""
    if Path(path).stat().st_size == 0:
        return np.empty((0, 9))
    return np.loadtxt(path, delimiter=",", ndmin=2)


def load_steps(clip):
    """Camera map per frame from scripts/label_moving.py, None where unknown."""
    steps = np.load(ROOT / "data" / f"{clip}_steps.npy")
    return [None if np.isnan(step).any() else step for step in steps]


def run_tracker(tracker, detections, steps):
    """Feed (frame, x, y, w, h, conf) rows to a tracker. Returns its confirmed tracks."""
    for frame in range(1, len(steps)):
        tracker.update(detections[detections[:, 0] == frame, 1:6], steps[frame])
    return tracker.finish()


@dataclass
class GroundTruth:
    """What every evaluation scores against, so they all follow the same rules."""
    rows: np.ndarray     # two-wheelers that count, as MOT rows
    moving: np.ndarray   # bool per row
    small: np.ndarray    # bool per row
    ignore: np.ndarray   # MOT rows: neither a hit nor a miss nor a false positive
    people: np.ndarray   # MOT rows of riders and seated people, for the adjusted score


def load_ground_truth(clip, small_px):
    """Load one clip's labels.

    A bike whose motion is unknown (visible for under half a second) joins the
    ignore areas: we cannot say whether the tracker should have output it.
    """
    gt = read_mot(ROOT / "data" / f"{clip}_gt.txt")
    motion = np.loadtxt(ROOT / "data" / f"{clip}_moving.txt", delimiter=",")
    if not np.array_equal(gt[:, :2], motion[:, :2]):
        raise ValueError(f"{clip}: labels are out of date, rerun scripts/label_moving.py")
    unknown = motion[:, 2] == -1
    ignore = np.vstack([read_mot(ROOT / "data" / f"{clip}_ignore.txt"), gt[unknown]])
    rows = gt[~unknown]
    return GroundTruth(rows, motion[~unknown, 2] == 1, is_small(rows[:, 4:6], small_px), ignore,
                       read_mot(ROOT / "data" / f"{clip}_people.txt"))


def in_ignore_area(boxes, ignore, min_share):
    """True for boxes with at least min_share of their area inside one ignore box."""
    if not len(ignore) or not len(boxes):
        return np.zeros(len(boxes), bool)
    return (intersections(boxes, ignore) / boxes[:, 2:4].prod(1)[:, None]).max(1) >= min_share


def is_small(boxes_wh, small_px):
    """Both sides under the limit, so a long thin bike does not count as small."""
    return (boxes_wh < small_px).all(axis=1)
