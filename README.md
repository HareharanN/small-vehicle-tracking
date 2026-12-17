# Small vehicle detection and tracking

Detects and tracks small **moving** two-wheelers in 720p, 10 FPS drone video. The tracker is written from scratch with numpy and scipy.

**It runs at 23 FPS on a laptop GPU, faster than the 10 FPS source, so it keeps up in real time.**

**Videos:** [input clip](TODO-LINK) · [annotated result](TODO-LINK)

## Results

Test clip: 32.4 s, 54 moving two-wheelers, matches at IoU 0.5.

| Score | IDF1 | ID switches | MOTA |
|---|---|---|---|
| **Strict: untouched labels** | **50.2%** | **7** | 23.3% |
| Adjusted: unlabelled bikes under a labelled rider ignored | 50.5% | 7 | 24.2% |
| Hand-checked: real but unlabelled bikes ignored | 53.1% | 7 | 32.4% |

MOTA can go negative here, because tracking a real bike that has no label counts as a false positive. Hand-check verdicts were checked by hand by the author.

Thresholds were chosen on a separate tuning clip. The birth-overlap rule was loosened after seeing the test clip's ground-truth ceiling score, not its real-detection score.

## Quick start

Windows with an NVIDIA GPU ([other platforms, weights and input clip](docs/setup.md)):

```
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python run.py --video data/test.mp4
```

## Assumptions

- **Clip:** VisDrone `uav0000288_00001_v`, frames 1–972, assumed 30 FPS and cut to 10. It has crossings, occlusion, parked bikes and a moving drone.
- **Small:** width and height under 40 px.
- **Moving:** over one box width per second after removing camera motion. Parked bikes are tracked but not output.
- The moving test looks about one second ahead.

## Detection

YOLO26m fits an 8 GB GPU at 1280 px. Fine-tuning on VisDrone, without our clips' locations, raised small-target recall from 30% to 52% (confidence 0.1). Enlarged tiles then added nothing on the tuning clip and took five times as long.

## Tracker

- **Motion:** constant-velocity Kalman filter, moved by the camera's homography. The covariance is not transformed, because the camera barely rotates or zooms between frames.
- **Cost:** centre distance in box sizes, solved by one Hungarian pass.
- **Birth:** 0.4 confidence, then 3 hits in 4 frames. A wrong start makes a false track.
- **Death:** over 10 missed frames. Until then, 0.2 confidence is enough to continue.

| IDF1, test clip | Camera compensation | None |
|---|---|---|
| Distance | 50.2% | 33.9% |
| IoU | 49.2% | 36.3% |

Camera compensation is what matters. We chose distance because its gate widens with missed frames and needs no overlap, but that [brought no measurable gain here](docs/details.md#distance-or-iou).

## Throughput

RTX 4060 Laptop, i7-13620H. Milliseconds per frame:

| | Detect | Camera | Track | End to end |
|---|---|---|---|---|
| GPU | 19 | 22 | 1 | **23 FPS** (19 with video output) |
| CPU | 460 | 24 | 2 | 2 FPS |

## Where it fails

1. **Shade and tiny bikes:** recall is 19% in the darkest areas and 3% under 15 px. The last 5 seconds are the worst.
2. **Visible riders missed:** one in pink at 0:14 gets no detection.
3. **ID jumps:** at 0:21, ID 68 jumps to the cyclist beside it.
4. **Drift onto pedestrians:** tracks 2, 6, 7 and 15 jump from a parked bike to a person and are output as moving. The cost has no appearance term.
5. **False tracks cluster at 0:00–0:04:** six of the seven mistaken tracks. The drone is above [the most crowded parked rows](docs/details.md#why-mistakes-cluster-at-the-start). Five jump to a neighbour and end soon after, too early for the one-jump filter to reject them.

## With another week

Of the missed boxes, 49% have no usable detection, 40% are detected too weakly and 10% are lost by the tracker.

1. **Detector:** more training on shade and tiny bikes.
2. **Continue threshold:** lower it, tuned on held-out data. On our tuning clip, lower values scored worse.
3. **Appearance check** when a track resumes after missed frames, to stop jumps to pedestrians.

More: [details](docs/details.md) · [scores](results/metrics_test.txt)
