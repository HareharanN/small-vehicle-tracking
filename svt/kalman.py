"""Constant-velocity Kalman filter for one box.

State: centre x, centre y, width, height, velocity x, velocity y (px, px/frame).
Width and height have no velocity: at 20 px their apparent growth is mostly
detector jitter, and extrapolating it would inflate or collapse the box while
the vehicle is hidden.
"""
import numpy as np

from svt.camera_motion import warp_points

ADVANCE = np.eye(6)
ADVANCE[0, 4] = ADVANCE[1, 5] = 1  # centre += velocity, one frame at a time
OBSERVE = np.eye(4, 6)  # the detector sees centre and size, never velocity


def to_centre(box):
    """x, y, w, h -> centre x, centre y, w, h."""
    return np.array([box[0] + box[2] / 2, box[1] + box[3] / 2, box[2], box[3]], float)


class KalmanBox:
    """All noise is a share of box size, so near and far bikes behave alike."""

    def __init__(self, box, cfg):
        self._cfg = cfg
        self.mean = np.concatenate([to_centre(box), [0, 0]])
        self.cov = self._noise(cfg["measured_centre"], cfg["measured_size"],
                               cfg["initial_velocity"])

    @property
    def centre(self):
        return self.mean[:2]

    @property
    def velocity(self):
        return self.mean[4:]

    @property
    def size(self):
        """Square root of the area: one length that describes the box."""
        return np.sqrt(self.mean[2] * self.mean[3])

    @property
    def box(self):
        return np.concatenate([self.centre - self.mean[2:4] / 2, self.mean[2:4]])

    def _noise(self, centre, size, velocity):
        """Diagonal covariance from standard deviations given in box sizes."""
        return np.diag((np.repeat([centre, size, velocity], 2) * self.size) ** 2)

    def predict(self, camera=None):
        """Advance one frame, then apply the 3x3 camera map if it is known.

        The map moves the centre and turns the velocity. The covariance is left
        alone: between two frames the camera barely rotates or zooms, so the
        shape of the uncertainty hardly changes.
        """
        self.mean = ADVANCE @ self.mean
        self.cov = ADVANCE @ self.cov @ ADVANCE.T + self._noise(
            self._cfg["centre_drift"], self._cfg["size_drift"], self._cfg["velocity_drift"])
        if camera is not None:
            here, ahead = warp_points(camera, [self.centre, self.centre + self.velocity])
            self.mean[:2], self.mean[4:] = here, ahead - here

    def update(self, box):
        """Blend in a detection, weighted by how certain each side is."""
        noise = self._noise(self._cfg["measured_centre"], self._cfg["measured_size"], 0)[:4, :4]
        gain = np.linalg.solve(OBSERVE @ self.cov @ OBSERVE.T + noise, OBSERVE @ self.cov).T
        self.mean = self.mean + gain @ (to_centre(box) - OBSERVE @ self.mean)
        self.cov = (np.eye(6) - gain @ OBSERVE) @ self.cov
        self.mean[2:4] = np.maximum(self.mean[2:4], 1)  # a box never vanishes
