"""Measure camera compensation and split ground truth into moving and parked.

Ground truth boxes are not changed; the labels go in their own file.

Writes, for each clip:
  data/<clip>_steps.npy      camera map per frame, NaN where unknown
  data/<clip>_moving.txt     frame, id, label (1 moving, 0 parked, -1 unknown), speed
  outputs/<clip>_moving.mp4  ground truth coloured by label, to check by eye
and results/camera_motion.txt with the alignment errors and counts.

Usage: python scripts/label_moving.py
"""
import cv2
import numpy as np

from common import ROOT, load_config, read_mot
from svt.camera_motion import CameraMotion, fit_homography, match_corners, warp_points
from svt.moving import MOVING, PARKED, UNKNOWN, label_motion, speeds
from svt.render import draw_text
from svt.video_io import VideoWriter, read_frames

NAMES = {MOVING: "moving", PARKED: "parked", UNKNOWN: "unknown"}
COLOURS = {MOVING: (0, 230, 0), PARKED: (40, 40, 255), UNKNOWN: (0, 220, 255)}


def alignment_errors(prev, frame, cfg, rng):
    """Alignment error of one frame pair before and after compensation.

    Corners: median distance in px on corners held out of the fit, so the fit
    cannot flatter itself. Pixels: mean grey-level difference, which does not
    depend on corners at all.
    """
    a, b = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (prev, frame))
    start, end = match_corners(a, b, cfg)
    held_out = rng.random(len(start)) < 0.5
    matrix = fit_homography(start[~held_out], end[~held_out], cfg)
    if matrix is None:
        return [np.nan] * 4
    start, end = start[held_out], end[held_out]
    corners = [np.median(np.linalg.norm(end - guess, axis=1))
               for guess in (start, warp_points(matrix, start))]

    size = a.shape[::-1]
    covered = cv2.warpPerspective(np.full_like(a, 255), matrix, size) == 255
    pixels = [cv2.absdiff(b, guess)[covered].mean()
              for guess in (a, cv2.warpPerspective(a, matrix, size))]
    return corners + pixels


def draw(frame, rows, labels, speed):
    """Colour each box by label and print its speed in box widths per second."""
    for row, label, value in zip(rows, labels, speed):
        x, y, w, h = row[2:6].round().astype(int)
        cv2.rectangle(frame, (x, y), (x + w, y + h), COLOURS[label], 2)
        text = f"{int(row[1])}" + ("" if np.isnan(value) else f" {value:.1f}")
        draw_text(frame, text, x, y - 1, COLOURS[label])
    for i, (label, name) in enumerate(NAMES.items()):
        draw_text(frame, f"{name}: {(labels == label).sum()}", 10, 28 + 24 * i,
                  COLOURS[label], scale=0.6)
    return frame


def process(clip, cfg):
    """Run everything for one clip and return its report lines."""
    data, rng = ROOT / "data", np.random.default_rng(0)
    video = data / f"{clip}.mp4"
    camera, prev = CameraMotion(cfg["camera_motion"]), None
    steps, errors = [None], []  # steps[0] is unused: frames are numbered from 1
    for frame in read_frames(video):
        steps.append(camera.update(frame))
        if prev is not None:
            errors.append(alignment_errors(prev, frame, cfg["camera_motion"], rng))
        prev = frame
    np.save(data / f"{clip}_steps.npy",
            np.array([np.full((3, 3), np.nan) if s is None else s for s in steps]))

    gt = read_mot(data / f"{clip}_gt.txt")
    labels, speed = np.zeros(len(gt), int), np.zeros(len(gt))
    for track_id in np.unique(gt[:, 1]):
        mine = np.flatnonzero(gt[:, 1] == track_id)  # already in frame order
        speed[mine] = speeds(gt[mine, 0].astype(int), gt[mine, 2:6], steps, cfg["moving"])
        labels[mine] = label_motion(speed[mine], cfg["moving"])
    np.savetxt(data / f"{clip}_moving.txt", np.column_stack([gt[:, :2], labels, speed]),
               delimiter=",", fmt=["%d", "%d", "%d", "%.3f"])

    out = ROOT / "outputs" / f"{clip}_moving.mp4"
    out.parent.mkdir(exist_ok=True)
    size, fps = (cfg["data"]["width"], cfg["data"]["height"]), cfg["data"]["target_fps"]
    with VideoWriter(out, size, fps, cfg["video"]["crf"]) as writer:
        for number, frame in enumerate(read_frames(video), start=1):
            now = gt[:, 0] == number
            writer.write(draw(frame, gt[now], labels[now], speed[now]))
    return report(clip, np.array(errors), gt, labels, cfg)


def report(clip, errors, gt, labels, cfg):
    small = (gt[:, 4:6] < cfg["definitions"]["small_px"]).all(axis=1)
    per_id = [set(labels[gt[:, 1] == i]) for i in np.unique(gt[:, 1])]
    lines = [f"== {clip} clip ==",
             f"frame pairs: {len(errors)}, camera motion unknown: {np.isnan(errors[:, 0]).sum()}",
             f"{'alignment error':<32}{'before':>18}{'after':>18}",
             f"{'':<32}{'median / p95':>18}{'median / p95':>18}"]
    for name, col in (("held-out corners (px)", 0), ("grey-level difference (0-255)", 2)):
        cells = [f"{np.nanmedian(errors[:, c]):.2f} / {np.nanpercentile(errors[:, c], 95):.2f}"
                 for c in (col, col + 1)]
        lines.append(f"{name:<32}{cells[0]:>18}{cells[1]:>18}")
    lines.append(f"{'label':<12}{'boxes':>8}{'share':>8}{'small boxes':>13}{'IDs only this':>15}")
    for label, name in NAMES.items():
        hit = labels == label
        lines.append(f"{name:<12}{hit.sum():>8}{hit.mean():>8.0%}{(hit & small).sum():>13}"
                     f"{sum(s == {label} for s in per_id):>15}")
    lines.append(f"IDs that change label: {sum(len(s) > 1 for s in per_id)} of {len(per_id)}")
    return lines


def main():
    cfg = load_config()
    text = "\n\n".join("\n".join(process(clip, cfg)) for clip in cfg["data"]["clips"])
    (ROOT / "results" / "camera_motion.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
