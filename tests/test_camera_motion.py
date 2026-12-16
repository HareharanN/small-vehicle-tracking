import cv2
import numpy as np
import pytest
import yaml
from pathlib import Path

from svt.camera_motion import CameraMotion, warp_points

CFG = yaml.safe_load((Path(__file__).parent.parent / "config.yaml").read_text(
    encoding="utf-8"))["camera_motion"]


@pytest.fixture
def scene():
    noise = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)
    return cv2.GaussianBlur(noise, (0, 0), 3) * 3


def test_recovers_a_known_pan_zoom_and_rotation(scene):
    true = np.vstack([cv2.getRotationMatrix2D((640, 360), 2, 1.02), [0, 0, 1]])
    true[:2, 2] += 25, -10
    moved = cv2.warpPerspective(scene, true, (1280, 720))
    camera = CameraMotion(CFG)
    assert camera.update(scene) is None  # nothing to compare the first frame with
    estimate = camera.update(moved)
    points = np.array([[200, 150], [1000, 150], [640, 360], [200, 600], [1000, 600]])
    error = np.linalg.norm(warp_points(estimate, points) - warp_points(true, points), axis=1)
    assert error.max() < 0.5


def test_returns_none_instead_of_guessing(scene):
    camera = CameraMotion(CFG)
    camera.update(scene)
    assert camera.update(np.zeros_like(scene)) is None
