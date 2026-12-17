# Small vehicle detection and tracking

Detects and tracks small moving two-wheelers in 720p, 10 FPS drone video. The tracker is written from scratch with numpy and scipy. It runs at 23 FPS on a laptop GPU, so it keeps up with the 10 FPS source in real time.

Videos: [input clip](https://github.com/HareharanN/small-vehicle-tracking/releases/download/v1.0/test.mp4), [annotated result](https://github.com/HareharanN/small-vehicle-tracking/releases/download/v1.0/test_tracks.mp4)

## Results

The test clip is 32.4 s long with 54 moving two-wheelers, scored at IoU 0.5.

| Score | IDF1 | ID switches | MOTA |
|---|---|---|---|
| **Strict: untouched labels** | **50.2%** | **7** | 23.3% |
| Adjusted: unlabelled bikes under a labelled rider ignored | 50.5% | 7 | 24.2% |
| Hand-checked: real but unlabelled bikes ignored | 53.1% | 7 | 32.4% |

MOTA can go negative here, because tracking a real bike that has no label counts as a false positive. The author checked the hand-check verdicts by eye.

Thresholds were chosen on a separate tuning clip. The birth-overlap rule was loosened after seeing the test clip's ground-truth ceiling score, not its real-detection score.

## Quick start

On Windows with an NVIDIA GPU ([other platforms, weights and input clip](docs/setup.md)):

```
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python run.py --video data/test.mp4
```

## Assumptions

- The clip is VisDrone `uav0000288_00001_v`, frames 1 to 972. We assume 30 FPS and cut it to 10. It has crossings, occlusion, parked bikes and a moving drone.
- "Small" means width and height are both under 40 px.
- "Moving" means over one box width per second after removing camera motion. The test looks about one second ahead. Parked bikes are tracked but not output.

## Detection

We use YOLO26m because it trains at 1280 px on an 8 GB GPU. Fine-tuning on VisDrone, without our clips' locations, raised small-target recall from 30% to 52% at confidence 0.1. Enlarged tiles then added nothing on the tuning clip and took five times as long, so we use the full frame.

## Tracker

- A constant-velocity Kalman filter predicts each bike, and the camera's homography moves the prediction. The covariance is not transformed, because the camera barely rotates or zooms between frames.
- The matching cost is centre distance in box sizes, solved in one Hungarian pass.
- A track starts at 0.4 confidence and is confirmed after 3 hits in 4 frames, since a wrong start makes a false track.
- A detection of 0.2 can continue a track, which ends after more than 10 missed frames.

| IDF1, test clip | Camera compensation | None |
|---|---|---|
| Distance | 50.2% | 33.9% |
| IoU | 49.2% | 36.3% |

Camera compensation makes most of the difference. We chose distance because its gate widens with missed frames and needs no overlap, but that [brought no measurable gain here](docs/details.md#distance-or-iou).

## Throughput

Milliseconds per frame on an RTX 4060 Laptop and i7-13620H:

| | Detect | Camera | Track | End to end |
|---|---|---|---|---|
| GPU | 19 | 22 | 1 | **23 FPS** (19 with video output) |
| CPU | 460 | 24 | 2 | 2 FPS |

CPU results may differ slightly from GPU (57 vehicles instead of 55) because of floating-point differences: the GPU runs the detector in half precision.

## Where it fails

1. Recall drops to 19% in the darkest areas and 3% for bikes under 15 px. The last 5 seconds are the worst.
2. Almost no boxes appear [from 0:13 to 0:15](docs/details.md#failures-in-detail), although riders are visible, such as one in pink at 0:14. The detector misses them or is too unsure to start a track, even though they are in normal or bright light.
3. At 0:21, ID 68 jumps to the cyclist beside it.
4. Tracks 2, 6, 7 and 15 drift from a parked bike onto a person and are output as moving. The cost has no appearance term.
5. Six of the seven mistaken tracks fall between 0:00 and 0:04, when the drone is above [the most crowded parked rows](docs/details.md#why-mistakes-cluster-at-the-start). Five jump to a neighbour and end soon after, too early for the one-jump filter to reject them.

## With another week

Of the missed boxes, 49% have no usable detection, 40% are detected too weakly and 10% are lost by the tracker.

1. Train the detector further on shade, bright sunlight and tiny bikes.
2. Lower the continue threshold, tuned on held-out data. On our tuning clip, lower values scored worse.
3. Check appearance when a track resumes after missed frames, to stop jumps to pedestrians.

More: [details](docs/details.md), [scores](results/metrics_test.txt)
