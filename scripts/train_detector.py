"""Fine-tune the detector on VisDrone MOT-train, keeping our clips' scenes out.

Builds data/yolo/ (1280x720 frames, one "two-wheeler" class) and trains from
COCO weights. Ultralytics keeps the epoch that scores best on the held-out
sequences. The finished model is copied to weights/<name>.pt.

Usage: python scripts/train_detector.py [--weights FILE] [--device auto]
                                        [--epochs N] [--name NAME] [--source DIR]
       python scripts/train_detector.py --resume   # continue after an interruption
"""
import argparse
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from common import (CATEGORY, FRAME, IGNORED_REGION, ROOT, SCORE, TWO_WHEELERS, X, H,
                    load_config, read_visdrone)
from svt.device import pick_device

DATASET = ROOT / "data" / "yolo"
GREY = 114  # the padding colour YOLO already treats as "nothing here"


def flight(sequence):
    """uav0000288_00001_v -> 0000288."""
    return sequence.split("_")[0].removeprefix("uav")


def split_sequences(names, cfg):
    """Return (training, held-out) sequence names with every leak removed."""
    held_out = cfg["training"]["held_out"]
    clips = [clip["sequence"] for clip in cfg["data"]["clips"].values()]
    blocked = {flight(s) for s in held_out + clips} | set(cfg["training"]["excluded_flights"])
    train = [name for name in names if flight(name) not in blocked]
    assert not set(held_out) & set(clips)
    return train, held_out


def prepare_frame(image, ann, size):
    """Resize a frame, grey out its ignored regions and return (image, YOLO labels).

    Ignored regions contain unlabelled vehicles. Left visible, they would teach
    the detector that real two-wheelers are background.
    """
    height, width = image.shape[:2]
    boxes = ann[:, X:H + 1] * np.tile(np.array(size) / (width, height), 2)
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    bikes = boxes[np.isin(ann[:, CATEGORY], TWO_WHEELERS) & (ann[:, SCORE] == 1)]

    def pixels(box):
        x, y, w, h = box.round().astype(int)
        return slice(max(y, 0), y + h), slice(max(x, 0), x + w)

    original = image.copy()
    for box in boxes[ann[:, CATEGORY] == IGNORED_REGION]:
        image[pixels(box)] = GREY
    for box in bikes:  # a labelled bike at the edge of a region stays visible
        image[pixels(box)] = original[pixels(box)]
    centres = bikes[:, :2] + bikes[:, 2:] / 2
    return image, np.column_stack([centres, bikes[:, 2:]]) / np.tile(size, 2)


def build_dataset(source, cfg):
    """Write images, labels and data.yaml. Returns report lines."""
    shutil.rmtree(DATASET, ignore_errors=True)
    size = cfg["data"]["width"], cfg["data"]["height"]
    names = sorted(p.name for p in (source / "sequences").iterdir())
    lines = []
    for split, sequences in zip(("train", "val"), split_sequences(names, cfg)):
        images, labels = DATASET / "images" / split, DATASET / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        frames = boxes = 0
        for name in sequences:
            ann = read_visdrone(source / "annotations" / f"{name}.txt")
            for path in sorted((source / "sequences" / name).glob("*.jpg")
                               )[::cfg["training"]["frame_step"]]:
                image, rows = prepare_frame(cv2.imread(str(path)),
                                            ann[ann[:, FRAME] == int(path.stem)], size)
                stem = f"{name}_{path.stem}"
                cv2.imwrite(str(images / f"{stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                np.savetxt(labels / f"{stem}.txt", np.column_stack([np.zeros(len(rows)), rows]),
                           fmt=["%d"] + ["%.6f"] * 4)
                frames, boxes = frames + 1, boxes + len(rows)
        lines.append(f"{split}: {len(sequences)} sequences, {frames} frames, {boxes} boxes")
        lines += [f"  {name}" for name in sequences]
    (DATASET / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(DATASET), "train": "images/train", "val": "images/val",
         "names": {0: "two-wheeler"}}), encoding="utf-8")
    return lines


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default=cfg["training"]["start_weights"])
    parser.add_argument("--epochs", type=int, default=cfg["training"]["epochs"])
    parser.add_argument("--name", help="default: <weights>_visdrone")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--source", default=cfg["data"]["source"])
    parser.add_argument("--resume", action="store_true",
                        help="continue from the last finished epoch")
    args = parser.parse_args()
    name = args.name or f"{Path(args.weights).stem}_visdrone"
    start = time.perf_counter()
    if args.resume:
        # The checkpoint holds the optimiser state and every training setting.
        model = YOLO(ROOT / "outputs" / "train" / name / "weights" / "last.pt")
        model.train(resume=True)
    else:
        model = train_from_scratch(args, name, cfg)
    print(f"training took {(time.perf_counter() - start) / 60:.1f} min")
    shutil.copy2(model.trainer.best, ROOT / "weights" / f"{name}.pt")


def train_from_scratch(args, name, cfg):
    """Build the dataset and fine-tune from args.weights. Returns the model."""
    train = cfg["training"]
    lines = build_dataset(Path(args.source).expanduser(), cfg)
    (ROOT / "results" / "training_split.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(line for line in lines if not line.startswith(" ")))

    model = YOLO(args.weights)
    model.train(data=str(DATASET / "data.yaml"), imgsz=train["image_size"], batch=train["batch"],
                epochs=args.epochs, patience=train["patience"], seed=train["seed"],
                device=pick_device(args.device), workers=4, project=str(ROOT / "outputs" / "train"),
                name=name, exist_ok=True)
    return model


if __name__ == "__main__":
    main()
