import numpy as np

from common import GroundTruth
from eval_detector import Scores
from svt.detector import cut_by_tile, make_tiles, nms


def test_tiles_cover_the_frame_and_overlap_enough():
    tiles = make_tiles(1280, 720, 3, 2, 0.2)
    covered = np.zeros((720, 1280), int)
    for x0, y0, x1, y1 in tiles:
        covered[y0:y1, x0:x1] += 1
    assert len(tiles) == 6 and covered.min() == 1
    # A 78 px target is whole in some tile, wherever it is.
    for x in range(0, 1280 - 78, 7):
        for y in range(0, 720 - 78, 7):
            assert any(x0 <= x and y0 <= y and x + 78 <= x1 and y + 78 <= y1
                       for x0, y0, x1, y1 in tiles)


def test_only_interior_tile_edges_drop_boxes():
    left_tile, box_left, box_right = (0, 0, 492, 400), [0, 50, 20, 80], [470, 50, 492, 80]
    cut = cut_by_tile(np.array([box_left, box_right], float), left_tile, 1280, 720)
    assert cut.tolist() == [False, True]


def test_nms_keeps_the_best_of_a_pair_and_separate_neighbours():
    boxes = np.array([[0, 0, 20, 20], [2, 0, 20, 20], [25, 0, 20, 20]], float)
    assert sorted(nms(boxes, np.array([0.6, 0.9, 0.5]), 0.5).tolist()) == [1, 2]


def _gt():
    rows = np.array([[1, 1, 10, 10, 20, 20, 1, 10, 1], [1, 2, 100, 10, 20, 20, 1, 10, 1],
                     [2, 1, 15, 10, 20, 20, 1, 10, 1]], float)
    ignore = np.array([[1, 0, 300, 300, 100, 100, 1, 0, 1]], float)
    return GroundTruth(rows, np.array([True, False, True]), np.ones(3, bool), ignore,
                       np.empty((0, 9)))


def test_ground_truth_scored_against_itself_is_perfect():
    gt = _gt()
    perfect = np.column_stack([gt.rows[:, 0], gt.rows[:, 2:6], np.ones(3)])
    scores = Scores(gt, perfect, 0.5, 0.5)
    assert scores.recall("all", 0.5) == scores.precision(0.5) == 1


def test_misses_duplicates_and_ignore_areas():
    detections = np.array([[1, 10, 10, 20, 20, 0.9],    # finds ID 1
                           [1, 11, 10, 20, 20, 0.8],    # duplicate: false positive
                           [1, 320, 320, 20, 20, 0.7],  # inside an ignore area: dropped
                           [2, 15, 10, 20, 20, 0.2]])   # found only at low confidence
    scores = Scores(_gt(), detections, 0.5, 0.5)
    assert scores.recall("moving", 0.1) == 1 and scores.recall("moving", 0.5) == 0.5
    assert scores.recall("all", 0.5) == 1 / 3
    assert scores.precision(0.5) == 0.5
