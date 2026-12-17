"""Synthetic scenes, run with the real thresholds from config.yaml."""
import numpy as np
import pytest

from common import load_config
from svt.kalman import KalmanBox
from svt.tracker import Tracker, moving_rows

CFG = load_config()
STILL, PAN = np.eye(3), np.array([[1, 0, 8.0], [0, 1, 3.0], [0, 0, 1]])


def bike(x, y, conf=0.9, w=20, h=24):
    """A detection centred on x, y."""
    return [x - w / 2, y - h / 2, w, h, conf]


def run(scene, camera=STILL):
    """scene: one list of detections per frame. Returns (tracks, moving output)."""
    tracker = Tracker(CFG["tracker"])
    for detections in scene:
        tracker.update(detections, camera)
    tracks = tracker.finish()
    return tracks, moving_rows(tracks, [None] + [camera] * len(scene), CFG["moving"])


def ids_near(output, frame, x):
    """IDs whose box centre is within 10 px of x at one frame."""
    now = output[output[:, 0] == frame]
    return set(now[np.abs(now[:, 2] + now[:, 4] / 2 - x) < 10, 1])


@pytest.mark.parametrize("lane_gap", [0, 6])
def test_crossing_bikes_keep_their_ids(lane_gap):
    """Head-on at 6 px per frame each; at the crossing one hides the other."""
    scene = []
    for t in range(41):
        a, b = bike(100 + 6 * t, 200), bike(340 - 6 * t, 200 + lane_gap)
        scene.append([a] if 18 <= t <= 22 else [a, b])
    tracks, output = run(scene)
    assert len(tracks) == 2
    assert ids_near(output, 5, 124) == ids_near(output, 37, 316)
    assert ids_near(output, 5, 316) == ids_near(output, 37, 124)


@pytest.mark.parametrize("hidden, expected_tracks", [(5, 1), (10, 1), (11, 2)])
def test_occlusion(hidden, expected_tracks):
    """A short gap keeps the ID, a gap longer than max_misses does not."""
    scene = [[] if 15 <= t < 15 + hidden else [bike(100 + 5 * t, 200)] for t in range(45)]
    assert len(run(scene)[0]) == expected_tracks


def test_parked_bike_under_a_panning_camera_gives_no_output():
    scene = [[bike(100 + 8 * t, 200 + 3 * t)] for t in range(60)]
    tracks, output = run(scene, PAN)
    assert len(tracks) == 1 and len(output) == 0  # tracked, but not reported


def test_sudden_camera_jerks_do_not_break_a_track():
    """40 px back and forth, two bike lengths. A steady pan would not test this,
    because the filter simply learns it as velocity."""
    jerks = [40 * (-1) ** t if t > 10 else 0 for t in range(40)]
    tracker, x = Tracker(CFG["tracker"]), 600
    for jerk in jerks:
        x += jerk
        tracker.update([bike(x, 300)], np.array([[1, 0, jerk], [0, 1, 0], [0, 0, 1]]))
    assert [len(t.frames) for t in tracker.finish()] == [40]


def test_camera_rotation_turns_the_predicted_velocity():
    box = KalmanBox(bike(50, 0)[:4], CFG["tracker"]["noise"])
    box.mean[4:] = 10, 0
    box.predict(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]))  # quarter turn
    assert np.allclose(box.centre, [0, 60]) and np.allclose(box.velocity, [0, 10])


def test_moving_bike_under_a_panning_camera_is_output_with_one_id():
    scene = [[bike(100 + 13 * t, 200 + 3 * t)] for t in range(60)]
    tracks, output = run(scene, PAN)
    assert len(tracks) == 1 and len(output) == 60  # including before confirmation


def test_bike_that_stops_keeps_its_id():
    x = np.concatenate([5.0 * np.arange(30), np.full(40, 145.0), 145 + 5.0 * np.arange(1, 31)])
    tracks, output = run([[bike(100 + v, 200)] for v in x])
    assert len(tracks) == 1
    assert 50 not in output[:, 0] and {10, 90} <= set(output[:, 0])


def test_single_false_detection_is_never_confirmed():
    assert run([[]] * 5 + [[bike(300, 300)]] + [[]] * 20)[0] == []


def test_weak_detections_continue_a_track_but_never_start_one():
    low = (CFG["tracker"]["continue_confidence"] + CFG["tracker"]["birth_confidence"]) / 2
    weak = [[bike(100 + 5 * t, 200, conf=low)] for t in range(30)]
    assert run(weak)[0] == []
    strong_start = [[bike(100 + 5 * t, 200, conf=0.9 if t == 0 else low)] for t in range(30)]
    assert [len(t.frames) for t in run(strong_start)[0]] == [30]


def test_jittery_detections_stay_one_track():
    """Realistic noise: 10% of box size on position and size, 20% of frames missed."""
    rng = np.random.default_rng(0)
    scene = [[] if t > 3 and rng.random() < 0.2 else
             [bike(100 + 6 * t + rng.normal(0, 2), 200 + rng.normal(0, 2),
                   w=20 + rng.normal(0, 2), h=24 + rng.normal(0, 2))] for t in range(80)]
    assert len(run(scene)[0]) == 1


def test_two_boxes_on_one_bike_make_one_track():
    """The detector alternates between a box with the rider and one without."""
    def boxes(t):
        x = 100 + 5 * t
        whole, bike_only = bike(x, 200, 0.6, 20, 36), bike(x, 209, 0.5, 20, 18)
        return [[whole, bike_only], [whole], [bike_only]][t % 3]
    tracks, _ = run([boxes(t) for t in range(40)])
    assert len(tracks) == 1
