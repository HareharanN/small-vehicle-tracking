"""Multi-object tracker: which detection belongs to which vehicle.

Each frame: predict every track, match tracks to detections by distance, update
the matched ones, count a miss for the rest, and start tracks from leftovers.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from svt.boxes import iou_matrix
from svt.kalman import KalmanBox
from svt.moving import MOVING, label_motion, speeds


class Track:
    """One vehicle: its filter, its life so far, and every detection it claimed."""

    def __init__(self, frame, detection, cfg):
        self.id = None  # given on confirmation, so false starts do not use up IDs
        self.filter = KalmanBox(detection[:4], cfg["noise"])
        self.misses = 0        # in a row, since the last detection
        self.total_misses = 0  # since birth
        self.frames, self.boxes, self.confidences = [], [], []
        self._record(frame, detection)

    def _record(self, frame, detection):
        self.frames.append(frame)
        self.boxes.append(detection[:4])
        self.confidences.append(detection[4])

    def hit(self, frame, detection):
        self.misses = 0
        self.filter.update(detection[:4])
        self._record(frame, detection)

    def miss(self):
        self.misses += 1
        self.total_misses += 1


def distance_cost(tracks, boxes):
    """Centre distance from prediction to detection, in box sizes.

    Unlike IoU, it still ranks candidates that no longer overlap the prediction.
    scripts/ablation.py compares the two: on our clips they score about the same.
    """
    predicted = np.array([t.filter.centre for t in tracks])
    centres = boxes[:, :2] + boxes[:, 2:4] / 2
    sizes = np.array([t.filter.size for t in tracks])
    return np.linalg.norm(predicted[:, None] - centres[None], axis=2) / sizes[:, None]


class Tracker:
    """Call update() once per frame, then finish() for all confirmed tracks."""

    def __init__(self, cfg):
        self._cfg = cfg
        self._frame = 0
        self._next_id = 1
        self._active, self._finished = [], []

    def _gates(self):
        """Furthest acceptable match per track, in box sizes.

        Widens with every missed frame, because the prediction gets worse, up to
        a cap that stops a long-lost track from grabbing a stranger.
        """
        misses = np.array([t.misses for t in self._active])
        return np.minimum(self._cfg["gate"] + self._cfg["gate_growth"] * misses,
                          self._cfg["gate_cap"])

    def _cost(self, detections):
        return distance_cost(self._active, detections)

    def _match(self, detections):
        """Return (track index, detection index) pairs."""
        if not self._active or not len(detections):
            return []
        cost, gates = self._cost(detections), self._gates()[:, None]
        ratio = (np.sqrt(detections[:, 2] * detections[:, 3])[None]
                 / np.array([t.filter.size for t in self._active])[:, None])
        allowed = cost < gates
        allowed &= np.maximum(ratio, 1 / ratio) < self._cfg["max_size_ratio"]
        # A forbidden pair costs the same as the gate, so leaving a track
        # unmatched is cheaper than taking two poor matches to avoid it.
        rows, columns = linear_sum_assignment(np.where(allowed, cost, gates))
        return [(r, c) for r, c in zip(rows, columns) if allowed[r, c]]

    def update(self, detections, camera=None):
        """Advance one frame.

        detections: (N, 5) x, y, w, h, confidence.
        camera: 3x3 map from the previous frame, or None if unknown.
        """
        self._frame += 1
        detections = np.asarray(detections, float).reshape(-1, 5)
        detections = detections[detections[:, 4] >= self._cfg["continue_confidence"]]
        for track in self._active:
            track.filter.predict(camera)

        pairs = self._match(detections)
        matched = dict(pairs)
        for index, track in enumerate(self._active):
            if index in matched:
                track.hit(self._frame, detections[matched[index]])
            else:
                track.miss()
        self._retire_and_confirm()
        self._start_tracks(detections, [d for _, d in pairs])

    def _start_tracks(self, detections, claimed):
        """Start a track from each strong leftover that is not a second box on a
        vehicle already claimed in this frame.

        The detector sometimes boxes one bike twice, with and without its rider.
        Two tracks would then take turns on it and swap IDs back and forth.
        """
        claimed = list(claimed)
        for i in np.argsort(-detections[:, 4]):
            if i in claimed or detections[i, 4] < self._cfg["birth_confidence"]:
                continue
            if iou_matrix(detections[[i]], detections[claimed]).max(initial=0) \
                    <= self._cfg["birth_max_iou"]:
                self._active.append(Track(self._frame, detections[i], self._cfg))
                claimed.append(i)

    def _retire_and_confirm(self):
        needed, window = self._cfg["confirm_hits"], self._cfg["confirm_window"]
        alive = []
        for track in self._active:
            if track.id is None and len(track.frames) >= needed:
                track.id, self._next_id = self._next_id, self._next_id + 1
            if track.id is None:
                # Too many misses to still reach the hits inside the window.
                if track.total_misses <= window - needed:
                    alive.append(track)
            elif track.misses <= self._cfg["max_misses"]:
                alive.append(track)
            else:
                self._finished.append(track)
        self._active = alive

    def finish(self):
        """Return every confirmed track, alive or ended, in ID order."""
        tracks = self._finished + [t for t in self._active if t.id is not None]
        return sorted(tracks, key=lambda t: t.id)


def moving_rows(tracks, steps, cfg):
    """MOT rows (frame, id, x, y, w, h, confidence) of the moving parts of tracks.

    A track is judged on its whole history, so the output also covers the moments
    before it was confirmed and before it was known to move. That needs about
    one second of look-ahead, fine for a recorded video. Parked vehicles stay
    tracked and simply never appear here.
    """
    rows = [np.empty((0, 7))]
    for track in tracks:
        frames, boxes = np.array(track.frames), np.array(track.boxes)
        moving = label_motion(speeds(frames, boxes, steps, cfg), cfg) == MOVING
        rows.append(np.column_stack([frames, np.full(len(frames), track.id), boxes,
                                     track.confidences])[moving])
    rows = np.concatenate(rows)
    return rows[np.lexsort((rows[:, 1], rows[:, 0]))]
