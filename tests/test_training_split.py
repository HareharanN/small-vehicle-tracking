import numpy as np

from common import load_config
from train_detector import GREY, flight, prepare_frame, split_sequences


def test_no_flight_is_shared_with_the_clips_or_held_out_sequences():
    cfg = load_config()
    protected = [c["sequence"] for c in cfg["data"]["clips"].values()] + cfg["training"]["held_out"]
    names = protected + ["uav0000288_09999_v", "uav0000360_00777_v", "uav0000308_01380_v",
                         "uav0000150_02310_v"]
    train, _ = split_sequences(names, cfg)
    assert train == ["uav0000150_02310_v"]
    assert not {flight(s) for s in train} & {flight(s) for s in protected}


def test_ignored_regions_are_grey_but_labelled_bikes_stay():
    image = np.full((756, 1344, 3), 200, np.uint8)
    ann = np.array([[1, 0, 0, 0, 420, 420, 0, 0, 0, 0],       # ignored region
                    [1, 1, 399, 399, 42, 42, 1, 10, 0, 0],    # motor on its corner
                    [1, 2, 900, 100, 21, 42, 1, 3, 0, 0],     # bicycle elsewhere
                    [1, 3, 900, 300, 50, 50, 1, 4, 0, 0]])    # car: not a label
    out, labels = prepare_frame(image, ann, (1280, 720))
    assert out.shape == (720, 1280, 3)
    assert (out[100, 100] == GREY).all() and (out[395, 395] == 200).all()
    assert len(labels) == 2
    assert np.allclose(labels[1] * [1280, 720, 1280, 720], [867.14, 115.24, 20, 40], atol=0.01)
