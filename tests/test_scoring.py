import numpy as np

from common import GroundTruth
from scoring import score


def rows(*items):
    """(frame, id, x, y) -> MOT rows with 20x20 boxes."""
    return np.array([[f, i, x, y, 20, 20, 1] for f, i, x, y in items], float).reshape(-1, 7)


def truth(moving, parked=rows(), ignore=rows(), people=rows()):
    flags = np.r_[np.ones(len(moving), bool), np.zeros(len(parked), bool)]
    return GroundTruth(np.vstack([moving, parked]), flags, flags, ignore, people)


TWO_BIKES = rows(*[(t, i, 100 * i + 10 * t, 50) for t in range(1, 6) for i in (1, 2)])


def test_truth_against_itself_is_perfect():
    result = score(truth(TWO_BIKES), TWO_BIKES, 0.5, 0.5)
    assert result["mota"] == result["idf1"] == 1 and result["num_switches"] == 0


def test_five_frames_worked_out_by_hand():
    """10 true boxes. Bike 1 changes ID at frame 4, bike 2 is missed at frame 5,
    and one box is invented: 1 switch + 1 miss + 1 false positive, MOTA = 0.7.
    IDF1: 3 + 4 boxes keep the right identity, 2 * 7 / (10 + 10) = 0.7."""
    out = np.array([r for r in TWO_BIKES if not (r[0] == 5 and r[1] == 2)])
    out[(out[:, 0] >= 4) & (out[:, 1] == 1), 1] = 7
    out = np.vstack([out, rows((3, 9, 600, 600))])
    result = score(truth(TWO_BIKES), out, 0.5, 0.5)
    assert (result["num_switches"], result["num_misses"], result["num_false_positives"]) == (1, 1, 1)
    assert np.isclose(result["mota"], 0.7) and np.isclose(result["idf1"], 0.7)


def test_parked_bikes_count_against_us_and_ignored_areas_do_not():
    extra = rows((1, 8, 400, 400))
    out = np.vstack([TWO_BIKES, extra])
    parked = score(truth(TWO_BIKES, parked=extra), out, 0.5, 0.5)
    assert parked["num_false_positives"] == parked["on_parked"] == 1
    assert score(truth(TWO_BIKES, ignore=extra), out, 0.5, 0.5)["num_false_positives"] == 0


def test_riders_are_skipped_only_in_the_adjusted_score_and_only_without_a_bike():
    extra = rows((1, 8, 400, 400))
    out = np.vstack([TWO_BIKES, extra])
    rider = truth(TWO_BIKES, people=extra)
    assert score(rider, out, 0.5, 0.5)["num_false_positives"] == 1
    assert score(rider, out, 0.5, 0.5, skip_riders=True)["num_false_positives"] == 0
    on_parked_bike = truth(TWO_BIKES, parked=extra, people=extra)
    assert score(on_parked_bike, out, 0.5, 0.5, skip_riders=True)["num_false_positives"] == 1


def test_small_only_ignores_larger_vehicles_on_both_sides():
    big = rows((1, 5, 400, 400))
    big[:, 4:6] = 60
    gt = truth(np.vstack([TWO_BIKES, big]))
    everything = score(gt, np.vstack([TWO_BIKES, big]), 0.5, 0.5, small_px=40)
    assert everything["mota"] == 1 and everything["num_unique_objects"] == 2
    missed_big = score(gt, TWO_BIKES, 0.5, 0.5, small_px=40)
    assert missed_big["num_misses"] == 0
