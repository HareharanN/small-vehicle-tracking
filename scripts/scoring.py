"""Tracking scores for moving two-wheelers. The metrics come from motmetrics."""
import motmetrics as mm
import numpy as np
from scipy.optimize import linear_sum_assignment

from common import in_ignore_area, intersections, iou_matrix, is_small

METRICS = ["mota", "idf1", "num_switches", "num_false_positives", "num_misses",
           "num_unique_objects", "mostly_tracked"]


def best_pairs(a, b, min_iou):
    """One-to-one pairing of two box lists. Returns the matched row per box in a, or -1."""
    ious = iou_matrix(a, b)
    partner = np.full(len(a), -1)
    for i, j in zip(*linear_sum_assignment(-ious)):
        if ious[i, j] >= min_iou:
            partner[i] = j
    return partner


def is_rider(boxes, people, two_wheelers, min_share):
    """True for boxes on a labelled person with no labelled two-wheeler there.

    VisDrone often labels the rider as "people" and leaves the bike out. The
    share is of the person, because our box also covers the bike below them.
    Boxes on a *labelled* bike never qualify: following a parked bike with
    someone sitting on it is still a mistake.
    """
    if not len(people) or not len(boxes):
        return np.zeros(len(boxes), bool)
    covered = intersections(boxes, people) / people[:, 2:4].prod(1)[None]
    on_bike = (iou_matrix(boxes, two_wheelers) >= 0.1).any(axis=1)
    return (covered.max(axis=1) >= min_share) & ~on_bike


def score(gt, output, min_iou, ignore_overlap, skip_riders=False, small_px=None):
    """Score MOT rows against the moving vehicles of one clip.

    Output that matches no moving vehicle is a false positive, parked bikes
    included, unless it lies in an ignore area. skip_riders gives the adjusted
    score: output on a rider whose bike is unlabelled is dropped as well.
    small_px scores small vehicles only. Output on a larger moving vehicle, or
    unmatched output that is itself larger, then counts neither way.
    """
    acc, on_parked = mm.MOTAccumulator(auto_id=True), 0
    moving, parked = gt.rows[gt.moving], gt.rows[~gt.moving]
    for frame in np.unique(np.concatenate([gt.rows[:, 0], output[:, 0]])):
        def now(rows):
            return rows[rows[:, 0] == frame]
        truth, out = now(moving), now(output)
        boxes = out[:, 2:6]
        drop = in_ignore_area(boxes, now(gt.ignore)[:, 2:6], ignore_overlap)
        if skip_riders:
            drop |= is_rider(boxes, now(gt.people)[:, 2:6], now(gt.rows)[:, 2:6], ignore_overlap)
        partner = best_pairs(boxes, truth[:, 2:6], min_iou)
        unmatched = partner < 0
        keep = ~(drop & unmatched)
        if small_px:
            small_truth = is_small(truth[:, 4:6], small_px)
            keep &= np.where(unmatched, is_small(boxes[:, 2:4], small_px),
                             small_truth[partner] if len(truth) else False)
            truth = truth[small_truth]
        on_parked += (best_pairs(boxes[keep & unmatched], now(parked)[:, 2:6], min_iou) >= 0).sum()
        out = out[keep]
        distance = 1 - iou_matrix(truth[:, 2:6], out[:, 2:6])
        distance[distance > 1 - min_iou] = np.nan  # too far apart to be a match
        acc.update(truth[:, 1], out[:, 1], distance)
    result = mm.metrics.create().compute(acc, metrics=METRICS).iloc[0].to_dict()
    return {**result, "on_parked": on_parked}
