"""Detect and track moving two-wheelers in a video.

Writes outputs/<video>_tracks.mp4 (boxes, IDs, trails) and
outputs/<video>_tracks.txt (MOT format: frame, id, x, y, w, h, conf, -1, -1, -1).

Usage: python run.py [--video data/test.mp4] [--device auto] [--out outputs]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import yaml

from svt.camera_motion import CameraMotion
from svt.detector import Detector
from svt.device import pick_device
from svt.render import Trails, draw_tracks
from svt.tracker import Tracker, moving_rows
from svt.video_io import VideoWriter, read_frames, video_info
from svt.weights import ensure_weights

ROOT = Path(__file__).resolve().parent


def load_detector(cfg, device):
    weights = ensure_weights(ROOT / cfg["detector"]["weights"], cfg["detector"]["weights_url"])
    return Detector(cfg["detector"], device, weights=weights)


def track_video(frames, cfg, detector):
    """Run the pipeline. Returns (MOT rows, camera map per frame from frame 1)."""
    camera, tracker = CameraMotion(cfg["camera_motion"]), Tracker(cfg["tracker"])
    steps = [None]  # unused entry, because frames are numbered from 1
    for frame in frames:
        steps.append(camera.update(frame))
        tracker.update(detector(frame), steps[-1])
    return moving_rows(tracker.finish(), steps, cfg["moving"]), steps


def write_video(video, path, rows, steps, cfg):
    """Second pass over the video: whether a bike moves is only known afterwards."""
    width, height, fps, _ = video_info(video)
    trails = Trails(cfg["video"]["trail_frames"])
    with VideoWriter(path, (width, height), fps, cfg["video"]["crf"]) as writer:
        for number, frame in enumerate(read_frames(video), start=1):
            now = rows[rows[:, 0] == number]
            draw_tracks(frame, now, trails.update(now, steps[number]))
            writer.write(frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, default=ROOT / "data" / "test.mp4")
    parser.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))

    device, start = pick_device(args.device), time.perf_counter()
    rows, steps = track_video(read_frames(args.video), cfg, load_detector(cfg, device))
    args.out.mkdir(parents=True, exist_ok=True)
    name = args.out / f"{args.video.stem}_tracks"
    np.savetxt(f"{name}.txt", np.column_stack([rows, np.full((len(rows), 3), -1)]), delimiter=",",
               fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%.3f", "%d", "%d", "%d"])
    write_video(args.video, f"{name}.mp4", rows, steps, cfg)
    print(f"{len(np.unique(rows[:, 1]))} moving vehicles in {len(steps) - 1} frames, "
          f"{time.perf_counter() - start:.0f} s on {device}, results in {name}.mp4 and .txt")


if __name__ == "__main__":
    main()
