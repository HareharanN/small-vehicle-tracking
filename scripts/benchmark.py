"""Throughput of each stage and of the whole pipeline.

Stages are timed one frame at a time, waiting for the GPU after each, because
queued GPU work would otherwise be charged to the next stage. The end-to-end
figures come from separate, uninterrupted passes. Model loading is left out: it
happens once, whatever the length of the video.

Writes results/throughput_<device>.txt.

Usage: python scripts/benchmark.py [--device auto] [--frames N]
"""
import argparse
import itertools
import platform
import time

import numpy as np
import torch

from common import ROOT, load_config
from run import load_detector, track_video, write_video
from svt.camera_motion import CameraMotion
from svt.device import pick_device, synchronize
from svt.tracker import Tracker, moving_rows
from svt.video_io import read_frames

WARM_UP = 20


def time_stages(video, frames, cfg, detector, device):
    """Return {stage: ms per frame as an array}."""
    camera, tracker = CameraMotion(cfg["camera_motion"]), Tracker(cfg["tracker"])
    reader, steps = read_frames(video), [None]
    stages = {name: [] for name in ("decode", "camera motion", "detect", "track")}

    def timed(name, call):
        start = time.perf_counter()
        result = call()
        synchronize(device)
        stages[name].append(1000 * (time.perf_counter() - start))
        return result

    for _ in range(frames):
        frame = timed("decode", lambda: next(reader))
        steps.append(timed("camera motion", lambda: camera.update(frame)))
        found = timed("detect", lambda: detector(frame))
        timed("track", lambda: tracker.update(found, steps[-1]))
    start = time.perf_counter()
    moving_rows(tracker.finish(), steps, cfg["moving"])
    stages["moving filter"] = [1000 * (time.perf_counter() - start) / frames]
    return {name: np.array(values) for name, values in stages.items()}


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--frames", type=int, default=324, help="324 is the whole test clip")
    args = parser.parse_args()
    device, video = pick_device(args.device), ROOT / "data" / "test.mp4"

    detector = load_detector(cfg, device)
    for frame in itertools.islice(read_frames(video), WARM_UP):
        detector(frame)
        synchronize(device)
    stages = time_stages(video, args.frames, cfg, detector, device)

    start = time.perf_counter()
    rows, steps = track_video(itertools.islice(read_frames(video), args.frames), cfg, detector)
    tracking = time.perf_counter() - start
    lines = [f"device: {torch.cuda.get_device_name() if device.startswith('cuda') else device}, "
             f"CPU: {platform.processor()}, {torch.get_num_threads()} torch threads, "
             f"{args.frames} frames", f"{'stage':<32}{'ms/frame':>10}{'p95':>8}"]
    lines += [f"{name:<32}{ms.mean():>10.1f}" + (f"{np.percentile(ms, 95):>8.1f}" if len(ms) > 1
                                               else "") for name, ms in stages.items()]
    lines += [f"{'sum of stages':<32}{sum(ms.mean() for ms in stages.values()):>10.1f}",
              f"end to end, video to MOT file:   {args.frames / tracking:.1f} FPS"]
    if args.frames == len(steps) - 1 == 324:
        (ROOT / "outputs").mkdir(exist_ok=True)
        start = time.perf_counter()
        write_video(video, ROOT / "outputs" / "benchmark.mp4", rows, steps, cfg)
        total = tracking + time.perf_counter() - start
        lines.append(f"end to end, with annotated MP4:  {args.frames / total:.1f} FPS")
    text = "\n".join(lines)
    (ROOT / "results" / f"throughput_{device}.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
