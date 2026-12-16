"""Shared by the scripts: repo paths, config, and the two annotation formats."""
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # lets `python scripts/x.py` import svt

# VisDrone columns: frame, id, x, y, w, h, score, category, truncation, occlusion
FRAME, ID, X, Y, W, H, SCORE, CATEGORY, TRUNCATION, OCCLUSION = range(10)
IGNORED_REGION, BICYCLE, TRICYCLE, AWNING_TRICYCLE, MOTOR = 0, 3, 7, 8, 10
TWO_WHEELERS = (BICYCLE, MOTOR)


def load_config():
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def read_visdrone(path):
    """Load a VisDrone annotation file as an (N, 10) integer array."""
    return np.loadtxt(path, delimiter=",", dtype=int, usecols=range(10), ndmin=2)


def read_mot(path):
    """Load a MOT file: frame, id, x, y, w, h, conf, class, visibility."""
    if Path(path).stat().st_size == 0:
        return np.empty((0, 9))
    return np.loadtxt(path, delimiter=",", ndmin=2)


def is_small(boxes_wh, small_px):
    """Both sides under the limit, so a long thin bike does not count as small."""
    return (boxes_wh < small_px).all(axis=1)
