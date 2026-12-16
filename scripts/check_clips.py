"""Verify the prepared clips: video properties, box alignment and box sizes.

Writes overlays to outputs/check/ and the size histogram to results/box_sizes.png.

Usage: python scripts/check_clips.py
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np

from common import BICYCLE, ROOT, is_small, load_config, read_mot
from svt.video_io import read_frames, video_info

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
BICYCLE_BGR, MOTOR_BGR, IGNORE_BGR = (0, 220, 0), (0, 140, 255), (160, 160, 160)


def draw_overlays(clip, gt, ignore, count, samples=6):
    """Save a few frames with their ground truth, spread across the clip."""
    out = ROOT / "outputs" / "check"
    out.mkdir(parents=True, exist_ok=True)
    wanted = set(np.linspace(1, count, samples, dtype=int).tolist())
    for number, frame in enumerate(read_frames(ROOT / "data" / f"{clip}.mp4"), start=1):
        if number not in wanted:
            continue
        for rows, fixed in ((ignore, IGNORE_BGR), (gt, None)):
            for row in rows[rows[:, 0] == number]:
                x, y, w, h = row[2:6].round().astype(int)
                colour = fixed or (BICYCLE_BGR if row[7] == BICYCLE else MOTOR_BGR)
                cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 1)
        cv2.imwrite(str(out / f"{clip}_{number:04d}.png"), frame)


def plot_sizes(sizes, small_px):
    """Histogram of the larger box side: left of the line means 'small'."""
    fig, axes = plt.subplots(1, len(sizes), figsize=(10, 3.6), sharey=True, layout="constrained")
    largest = max(wh.max() for wh in sizes.values())
    bins = np.arange(0, largest + 5, 5)
    for ax, (clip, wh) in zip(axes, sizes.items()):
        share = is_small(wh, small_px).mean()
        side = wh.max(axis=1)
        ax.hist(side, bins, weights=np.full(len(side), 100 / len(side)), color=BLUE,
                edgecolor="white", linewidth=1.5, zorder=2)
        ax.axvline(small_px, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=3)
        ax.text(small_px + 2, 0.94, f"{small_px} px limit", color=MUTED,
                transform=ax.get_xaxis_transform())
        ax.set_title(f"{clip} clip: {share:.0%} of {len(wh):,} boxes are small",
                     loc="left", color=INK, fontsize=11)
        ax.set_xlabel("Larger box side at 1280×720 (px)", color=MUTED)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(colors=MUTED, length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].set_ylabel("Share of boxes (%)", color=MUTED)
    fig.savefig(ROOT / "results" / "box_sizes.png", dpi=150)


def main():
    cfg = load_config()
    data, small_px = cfg["data"], cfg["definitions"]["small_px"]
    sizes = {}
    for clip, spec in data["clips"].items():
        gt = read_mot(ROOT / "data" / f"{clip}_gt.txt")
        ignore = read_mot(ROOT / "data" / f"{clip}_ignore.txt")
        width, height, fps, count = video_info(ROOT / "data" / f"{clip}.mp4")
        # Count by decoding: header frame counts can be wrong.
        decoded = sum(1 for _ in read_frames(ROOT / "data" / f"{clip}.mp4"))
        expected = len(range(spec["start"], spec["end"] + 1,
                             data["source_fps"] // data["target_fps"]))
        assert (width, height) == (data["width"], data["height"])
        assert abs(fps - data["target_fps"]) < 1e-6
        assert count == decoded == expected, (count, decoded, expected)
        assert decoded / fps >= 30, "assignment needs at least 30 s"
        assert gt[:, 0].min() >= 1 and gt[:, 0].max() <= decoded
        assert len(np.unique(gt[:, :2], axis=0)) == len(gt), "an ID appears twice in a frame"

        wh = gt[:, 4:6]
        sizes[clip] = wh
        print(f"{clip}: {width}x{height} @ {fps:g} FPS, {decoded} frames ({decoded / fps:.1f} s), "
              f"{len(gt)} boxes, {len(np.unique(gt[:, 1]))} IDs, "
              f"{is_small(wh, small_px).mean():.0%} small, "
              f"median {np.median(wh[:, 0]):.0f}x{np.median(wh[:, 1]):.0f} px")
        draw_overlays(clip, gt, ignore, decoded)
    plot_sizes(sizes, small_px)
    print("all checks passed; look at outputs/check/ and results/box_sizes.png")


if __name__ == "__main__":
    main()
