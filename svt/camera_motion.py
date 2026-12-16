"""Estimate how the camera moved between two frames.

The drone pans, climbs and turns, so a parked bike moves across the image. The
tracker and the moving/parked test both need that motion removed first.

This follows background corners, not vehicles: it is not an object tracker.
"""
import cv2
import numpy as np


def match_corners(prev_gray, gray, cfg):
    """Follow corners from prev_gray to gray. Returns two (N, 2) point arrays."""
    empty = np.empty((0, 2), np.float32)
    start = cv2.goodFeaturesToTrack(prev_gray, cfg["max_corners"],
                                    cfg["corner_quality"], cfg["corner_spacing_px"])
    if start is None:
        return empty, empty
    flow = dict(winSize=(cfg["flow_window_px"],) * 2, maxLevel=cfg["flow_levels"])
    end, found, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, start, None, **flow)
    # Follow each corner back again: one that does not return home was mismatched.
    back, found_back, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, end, None, **flow)
    start, end, back = (p.reshape(-1, 2) for p in (start, end, back))
    good = (found.ravel() == 1) & (found_back.ravel() == 1)
    good &= np.linalg.norm(start - back, axis=1) < cfg["round_trip_px"]
    return start[good], end[good]


def fit_homography(start, end, cfg):
    """Fit the 3x3 map start -> end, or None if the match is not trustworthy.

    A homography is used because the road is close to a plane seen at an angle,
    so near and far parts shift by different amounts. RANSAC discards corners
    that sit on moving vehicles.
    """
    if len(start) < cfg["min_inliers"]:
        return None
    matrix, inliers = cv2.findHomography(start, end, cv2.RANSAC, cfg["ransac_px"])
    if matrix is None or inliers.sum() < cfg["min_inliers"]:
        return None
    return matrix


class CameraMotion:
    """Feed frames in order; each call returns the map from the previous frame."""

    def __init__(self, cfg):
        self._cfg = cfg
        self._prev = None

    def update(self, frame):
        """Return the 3x3 map previous -> current, or None if it is unknown.

        None (first frame, whip-pan, blur) is deliberate: pretending the camera
        stood still would make every parked bike look like it moved.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        prev, self._prev = self._prev, gray
        if prev is None:
            return None
        return fit_homography(*match_corners(prev, gray, self._cfg), self._cfg)


def warp_points(matrix, points):
    """Apply a 3x3 homography to (N, 2) points."""
    points = np.asarray(points, float).reshape(-1, 2)
    mapped = np.column_stack([points, np.ones(len(points))]) @ matrix.T
    return mapped[:, :2] / mapped[:, 2:]
