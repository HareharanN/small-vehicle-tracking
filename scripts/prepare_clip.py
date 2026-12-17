"""Turn the chosen VisDrone sequences into 1280x720, 10 FPS clips with ground truth.

Writes, for each clip in config.yaml:
  data/raw/...            untouched copy of the sequence and its annotation
  data/<clip>.mp4         the pipeline's input video
  data/<clip>_gt.txt      two-wheelers, MOT format, class 3 = bicycle, 10 = motor
  data/<clip>_ignore.txt  areas that must not count for or against us
  data/<clip>_people.txt  VisDrone's "people" boxes: riders and seated people

Usage: python scripts/prepare_clip.py [--clip test|tune] [--source DIR]
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

from common import (AWNING_TRICYCLE, CATEGORY, FRAME, IGNORED_REGION, OCCLUSION, PEOPLE,
                    ROOT, SCORE, TRICYCLE, TWO_WHEELERS, X, H, load_config, read_visdrone)
from svt.video_io import VideoWriter

# VisDrone gives occlusion as a level (0 %, 1-50 %, 50-100 %); MOT wants the
# visible fraction, so each level becomes the middle of its range.
VISIBILITY = np.array([1.0, 0.75, 0.25])


def copy_raw(source, name):
    """Copy one sequence into data/raw so nothing later depends on Downloads."""
    raw = ROOT / "data" / "raw"
    annotation = raw / "annotations" / f"{name}.txt"
    annotation.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source / "sequences" / name, raw / "sequences" / name, dirs_exist_ok=True)
    shutil.copy2(source / "annotations" / f"{name}.txt", annotation)
    return raw / "sequences" / name, annotation


def write_video(frame_dir, frame_ids, path, size, fps, crf):
    """Resize the kept frames and encode them. Returns the source (width, height)."""
    with VideoWriter(path, size, fps, crf) as writer:
        for frame_id in frame_ids:
            image = cv2.imread(str(frame_dir / f"{frame_id:07d}.jpg"))
            source_size = image.shape[1], image.shape[0]
            # INTER_AREA averages pixels, which avoids aliasing on tiny targets.
            writer.write(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
    return source_size


def convert_annotations(ann, frame_ids, scale):
    """Apply the video's frame subsampling and scaling to the boxes.

    Returns (ground truth, ignore, people) as MOT rows, clip frames numbered from 1.
    """
    ann = ann[np.isin(ann[:, FRAME], frame_ids)]
    out = np.zeros((len(ann), 9))
    out[:, 0] = np.searchsorted(frame_ids, ann[:, FRAME]) + 1
    out[:, 1] = ann[:, 1]
    out[:, 2:6] = ann[:, X:H + 1] * np.tile(scale, 2)
    out[:, 6] = 1
    out[:, 7] = ann[:, CATEGORY]
    out[:, 8] = VISIBILITY[ann[:, OCCLUSION]]

    # Score 0 is VisDrone's own "do not evaluate" mark. Tricycles are ignored
    # because they are small vehicles but not the two-wheelers we are asked for.
    ignore = (ann[:, SCORE] == 0) | np.isin(
        ann[:, CATEGORY], (IGNORED_REGION, TRICYCLE, AWNING_TRICYCLE))
    bikes = np.isin(ann[:, CATEGORY], TWO_WHEELERS) & ~ignore
    people = (ann[:, CATEGORY] == PEOPLE) & ~ignore
    by_frame = lambda rows: rows[np.lexsort((rows[:, 1], rows[:, 0]))]
    return by_frame(out[bikes]), by_frame(out[ignore]), by_frame(out[people])


def main():
    cfg = load_config()
    data = cfg["data"]
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip", choices=data["clips"], help="default: all clips")
    parser.add_argument("--source", default=data["source"])
    args = parser.parse_args()
    source = Path(args.source).expanduser()

    stride, remainder = divmod(data["source_fps"], data["target_fps"])
    if remainder:
        raise ValueError("source_fps must be a multiple of target_fps")
    size = data["width"], data["height"]

    for clip in [args.clip] if args.clip else data["clips"]:
        spec = data["clips"][clip]
        frame_dir, annotation = copy_raw(source, spec["sequence"])
        frame_ids = np.arange(spec["start"], spec["end"] + 1, stride)
        source_size = write_video(frame_dir, frame_ids, ROOT / "data" / f"{clip}.mp4",
                                  size, data["target_fps"], cfg["video"]["crf"])
        scale = np.array(size) / source_size
        if abs(scale[0] - scale[1]) > 0.001:
            raise ValueError(f"{clip}: source is not 16:9, resizing would distort it")
        gt, ignore, people = convert_annotations(read_visdrone(annotation), frame_ids, scale)
        for name, rows in (("gt", gt), ("ignore", ignore), ("people", people)):
            np.savetxt(ROOT / "data" / f"{clip}_{name}.txt", rows, delimiter=",",
                       fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%d", "%d", "%.2f"])
        print(f"{clip}: {spec['sequence']} {source_size[0]}x{source_size[1]} -> "
              f"{len(frame_ids)} frames, {len(gt)} two-wheeler boxes, {len(ignore)} ignore boxes")


if __name__ == "__main__":
    main()
