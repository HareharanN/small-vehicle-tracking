import numpy as np

from svt.moving import MOVING, PARKED, UNKNOWN, label_motion, speeds

CFG = dict(window_frames=10, min_span_frames=5, start_speed=1.0, stop_speed=0.5)
STILL = [np.eye(3)] * 100
PAN = [np.array([[1, 0, 8.0], [0, 1, 0], [0, 0, 1]])] * 100  # 8 px right per frame


def track(x, width=20):
    """Boxes of one width whose left edge follows x."""
    x = np.asarray(x, float)
    return np.column_stack([x, np.full(len(x), 100.0), np.full(len(x), width), np.full(len(x), 30)])


def labels(frames, x, steps):
    return label_motion(speeds(frames, track(x), steps, CFG), CFG)


def test_speed_is_in_widths_per_second():
    frames = np.arange(1, 31)
    assert np.allclose(speeds(frames, track(4.0 * frames), STILL, CFG), 2.0)  # 40 px/s, 20 px wide


def test_parked_bike_under_a_panning_camera_is_parked():
    frames = np.arange(1, 31)
    assert (labels(frames, 8.0 * frames, PAN) == PARKED).all()


def test_bike_that_keeps_pace_with_the_camera_is_moving():
    frames = np.arange(1, 31)
    assert (labels(frames, np.zeros(30), PAN) == MOVING).all()


def test_stop_and_go():
    x = np.concatenate([4.0 * np.arange(30), np.full(30, 116.0), 116 + 4.0 * np.arange(30)])
    result = labels(np.arange(1, 91), x, STILL)
    assert (result[:25] == MOVING).all() and (result[37:53] == PARKED).all()
    assert (result[65:] == MOVING).all()


def test_missing_frames_do_not_change_the_speed():
    frames = np.array([1, 2, 3, 7, 8, 12, 13, 14, 20, 21])
    assert np.allclose(speeds(frames, track(4.0 * frames), STILL, CFG), 2.0)


def test_unknown_when_too_short_or_camera_motion_is_unknown():
    assert (labels(np.arange(1, 5), np.zeros(4), STILL) == UNKNOWN).all()
    broken = list(STILL)
    broken[15] = None
    result = labels(np.arange(1, 31), np.zeros(30), broken)
    assert result[14] == UNKNOWN and result[0] == PARKED and result[-1] == PARKED


def test_one_box_jump_does_not_make_a_parked_bike_move():
    x = np.zeros(60)
    x[30:] = 30  # the box shifts by 1.5 widths once, as drifting labels do
    assert speeds(np.arange(1, 61), track(x), STILL, CFG).max() > CFG["start_speed"]
    assert (labels(np.arange(1, 61), x, STILL) == PARKED).all()
