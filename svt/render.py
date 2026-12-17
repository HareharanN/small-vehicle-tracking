"""Drawing helpers for the annotated videos."""
import colorsys

import cv2
import numpy as np

from svt.camera_motion import warp_points


def draw_text(frame, text, x, y, colour, scale=0.4):
    """Write text on a dark plate with its bottom-left corner at (x, y).

    A plate rather than an outline: footage swings between sunlit road and deep
    shade, and OpenCV spaces thick and thin letters differently, so they blur.
    """
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    y = max(y, h + base)  # keep labels of boxes at the top edge on screen
    cv2.rectangle(frame, (x, y - h - base), (x + w + 2, y), (25, 25, 25), -1)
    cv2.putText(frame, text, (x + 1, y - base // 2 - 1), cv2.FONT_HERSHEY_SIMPLEX, scale,
                colour, 1, cv2.LINE_AA)


def id_colour(track_id):
    """Bright BGR colour. Golden-ratio steps keep neighbouring IDs apart in hue."""
    r, g, b = colorsys.hsv_to_rgb(track_id * 0.618 % 1, 0.75, 1)
    return int(255 * b), int(255 * g), int(255 * r)


class Trails:
    """Recent positions per ID, moved along with the ground as the camera moves."""

    def __init__(self, length):
        self._length, self._points = length, {}

    def update(self, rows, camera):
        """Add this frame's positions. Returns {id: (N, 2) points, oldest first}."""
        if camera is None:
            self._points = {}
        shown = {}
        for row in rows:
            point = [[row[2] + row[4] / 2, row[3] + row[5] / 2]]
            old = self._points.get(row[1])
            shown[row[1]] = point if old is None else np.vstack([warp_points(camera, old), point])
            shown[row[1]] = np.asarray(shown[row[1]])[-self._length:]
        self._points = shown
        return shown


def draw_tracks(frame, rows, trails):
    """Draw box, ID and trail for each MOT row, in place."""
    for row in rows:
        colour = id_colour(row[1])
        x, y, w, h = row[2:6].round().astype(int)
        cv2.polylines(frame, [trails[row[1]].round().astype(np.int32)], False, colour, 1,
                      cv2.LINE_AA)
        cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 1, cv2.LINE_AA)
        draw_text(frame, str(int(row[1])), x, y - 1, colour)
