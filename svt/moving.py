"""The one definition of "moving", used for ground truth and tracker output alike.

Sharing it matters: if the two sides used different rules, parked bikes would be
scored as misses, or correct silence as errors.
"""
import numpy as np
from scipy import ndimage

from svt.camera_motion import warp_points

PARKED, MOVING, UNKNOWN = 0, 1, -1


def speeds(frames, boxes, steps, cfg):
    """Speed of one track at each of its frames, in box widths per second.

    frames: increasing frame numbers; gaps are allowed.
    boxes:  (N, 4) x, y, w, h.
    steps:  steps[t] is the camera map from frame t-1 to t, or None if unknown.

    Speed is the camera-compensated displacement across a one-second window
    centred on the frame. The window slides inwards at the ends of a track, so
    the first and last half second are judged on real motion too. NaN = unknown.
    """
    frames = np.asarray(frames)
    boxes = np.asarray(boxes, float)
    centres = boxes[:, :2] + boxes[:, 2:] / 2
    window = cfg["window_frames"]
    result = np.full(len(frames), np.nan)
    for i, frame in enumerate(frames):
        first = np.clip(frame - window // 2, frames[0], max(frames[0], frames[-1] - window))
        # Where the track has a gap, use the observations nearest the window ends.
        a, b = (np.abs(frames - end).argmin() for end in (first, first + window))
        span = frames[b] - frames[a]
        if span < cfg["min_span_frames"]:
            continue
        chain = steps[frames[a] + 1:frames[b] + 1]
        if any(step is None for step in chain):
            continue
        # Carry the old position forward to where a parked object would be now.
        expected = centres[a]
        for step in chain:
            expected = warp_points(step, expected)[0]
        travelled = np.linalg.norm(centres[b] - expected)
        result[i] = travelled / np.median(boxes[a:b + 1, 2]) * window / span
    return result


def label_motion(speed, cfg):
    """Turn speeds into MOVING / PARKED / UNKNOWN per frame.

    Two thresholds stop the label flickering: a stretch counts as moving if it
    stays above the low one and reaches the high one somewhere. That also
    includes the moments of pulling away and slowing down.

    A box that jumps once (label drift, detector jitter) raises the speed in
    every window containing the jump, which is at most window_frames frames. So
    a stretch no longer than that, with parked frames on both sides, is ignored.
    """
    known = ~np.isnan(speed)
    rolling = known & (np.nan_to_num(speed) > cfg["stop_speed"])
    stretches, _ = ndimage.label(rolling)
    labels = np.where(known, PARKED, UNKNOWN)
    for (stretch,) in ndimage.find_objects(stretches):
        isolated = stretch.start > 0 and stretch.stop < len(speed)
        one_jump = isolated and stretch.stop - stretch.start <= cfg["window_frames"]
        if speed[stretch].max() > cfg["start_speed"] and not one_jump:
            labels[stretch] = MOVING
    return labels
