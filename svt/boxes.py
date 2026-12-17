"""Box overlap, for x, y, w, h boxes."""
import numpy as np


def intersections(a, b):
    """Pairwise overlap areas of (N, 4) and (M, 4) x, y, w, h boxes."""
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, :2] + a[:, None, 2:4], b[None, :, :2] + b[None, :, 2:4])
    return np.clip(high - low, 0, None).prod(axis=2)


def iou_matrix(a, b):
    """Pairwise IoU; only the first four columns are read."""
    inter = intersections(a, b)
    return inter / (a[:, 2:4].prod(1)[:, None] + b[:, 2:4].prod(1)[None] - inter)
