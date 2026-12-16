"""List every VisDrone MOT sequence and flag the ones long enough to use.

Usage: python scripts/inspect_dataset.py [--source DIR]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from common import (BICYCLE, CATEGORY, H, ID, MOTOR, TWO_WHEELERS, W, is_small,
                    load_config, read_visdrone)

MIN_SECONDS = 30  # assignment minimum


def main():
    cfg = load_config()
    data = cfg["data"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=data["source"])
    source = Path(parser.parse_args().source).expanduser()

    rows = []
    for folder in sorted((source / "sequences").iterdir()):
        frames = sorted(folder.glob("*.jpg"))
        height, width = cv2.imread(str(frames[0])).shape[:2]
        ann = read_visdrone(source / "annotations" / f"{folder.name}.txt")
        bikes = ann[np.isin(ann[:, CATEGORY], TWO_WHEELERS)]
        scale = data["width"] / width
        small = is_small(bikes[:, [W, H]] * scale, cfg["definitions"]["small_px"])
        rows.append((len(frames), folder.name, f"{width}x{height}",
                     (ann[:, CATEGORY] == BICYCLE).sum(), (ann[:, CATEGORY] == MOTOR).sum(),
                     len(np.unique(bikes[:, ID])), small.mean() if len(bikes) else 0))

    print(f"{'sequence':<22}{'frames':>7}{'sec':>6}{'size':>11}{'bicycle':>9}"
          f"{'motor':>7}{'ids':>5}{'small':>7}")
    for n, name, size, bicycles, motors, ids, small in sorted(rows, reverse=True):
        seconds = n / data["source_fps"]
        flag = "  <- qualifies" if seconds >= MIN_SECONDS and ids else ""
        print(f"{name:<22}{n:>7}{seconds:>6.1f}{size:>11}{bicycles:>9}{motors:>7}"
              f"{ids:>5}{small:>7.0%}{flag}")


if __name__ == "__main__":
    main()
