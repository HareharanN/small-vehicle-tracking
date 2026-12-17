"""YOLO two-wheeler detector, on the full frame or on enlarged tiles."""
import cv2
import numpy as np

_cv_threads = cv2.getNumThreads()
from ultralytics import YOLO  # noqa: E402

# Importing Ultralytics turns OpenCV's multithreading off for the whole program,
# which makes the camera-motion step about four times slower. Turn it back on.
cv2.setNumThreads(_cv_threads)

MODES = ("full", "tiles", "tiles+full")


def make_tiles(width, height, columns, rows, overlap):
    """Split a frame into equal overlapping tiles, as (x0, y0, x1, y1) ints."""
    def cuts(length, count):
        size = length / (count - (count - 1) * overlap)
        starts = np.arange(count) * size * (1 - overlap)
        return [(round(s), min(round(s + size), length)) for s in starts]
    return [(x0, y0, x1, y1) for y0, y1 in cuts(height, rows) for x0, x1 in cuts(width, columns)]


def cut_by_tile(xyxy, tile, width, height, margin=2):
    """True for boxes touching a tile edge that is not also a frame edge.

    Such a box is probably half a vehicle. The neighbouring tile sees it whole
    as long as it is smaller than the overlap, so the partial box is dropped.
    """
    x0, y0, x1, y1 = tile
    return (((xyxy[:, 0] < margin) & (x0 > 0)) | ((xyxy[:, 1] < margin) & (y0 > 0)) |
            ((xyxy[:, 2] > x1 - x0 - margin) & (x1 < width)) |
            ((xyxy[:, 3] > y1 - y0 - margin) & (y1 < height)))


def nms(boxes, scores, threshold):
    """Greedy non-maximum suppression on (x, y, w, h) boxes. Returns kept indices."""
    order, keep = np.argsort(-scores), []
    area = boxes[:, 2] * boxes[:, 3]
    while len(order):
        best, rest = order[0], order[1:]
        keep.append(best)
        low = np.maximum(boxes[best, :2], boxes[rest, :2])
        high = np.minimum(boxes[best, :2] + boxes[best, 2:], boxes[rest, :2] + boxes[rest, 2:])
        overlap = np.clip(high - low, 0, None).prod(axis=1)
        order = rest[overlap / (area[best] + area[rest] - overlap) <= threshold]
    return np.array(keep, int)


class Detector:
    """Call with a BGR frame; returns (N, 5) x, y, w, h, confidence."""

    def __init__(self, cfg, device, mode=None, weights=None):
        self._cfg, self._device = cfg, device
        self.mode = mode or cfg["mode"]
        if self.mode not in MODES:
            raise ValueError(f"unknown detector mode: {self.mode}")
        self._model = YOLO(weights or cfg["weights"])
        # Bicycle and motorcycle become one class: at 20 px nobody can reliably
        # tell them apart, and a class flip must never break a track.
        names = set(cfg["class_names"])
        self._classes = [i for i, name in self._model.names.items() if name in names]
        if not self._classes:
            raise ValueError(f"model has none of the classes {sorted(names)}")

    def _predict(self, images, image_size):
        results = self._model.predict(
            images, imgsz=image_size, conf=self._cfg["min_confidence"], classes=self._classes,
            device=self._device, verbose=False,
            quantize=16 if self._device.startswith("cuda") else None)  # half precision
        return [(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()) for r in results]

    def __call__(self, frame):
        height, width = frame.shape[:2]
        boxes, scores = [np.empty((0, 4))], [np.empty(0)]
        if "full" in self.mode:
            xyxy, conf = self._predict([frame], self._cfg["full_size"])[0]
            boxes.append(xyxy)
            scores.append(conf)
        if "tiles" in self.mode:
            tiles = make_tiles(width, height, *self._cfg["tile_grid"], self._cfg["tile_overlap"])
            crops = [frame[y0:y1, x0:x1] for x0, y0, x1, y1 in tiles]
            for tile, (xyxy, conf) in zip(tiles, self._predict(crops, self._cfg["tile_size"])):
                whole = ~cut_by_tile(xyxy, tile, width, height)
                boxes.append(xyxy[whole] + np.tile(tile[:2], 2))
                scores.append(conf[whole])
        boxes, scores = np.concatenate(boxes), np.concatenate(scores)
        boxes[:, 2:] -= boxes[:, :2]  # corners -> x, y, w, h
        keep = nms(boxes, scores, self._cfg["nms_iou"])
        return np.column_stack([boxes[keep], scores[keep]])
