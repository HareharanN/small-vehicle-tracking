# Small vehicle detection and tracking

Detects and tracks small **moving** two-wheelers in 1280×720, 10 FPS drone video. Parked ones are followed internally but not reported. The tracker is written from scratch with numpy and scipy.

**Videos:** [input clip](TODO-LINK) · [annotated result](TODO-LINK)

## Results

Test clip: 32.4 s, 54 moving two-wheelers, 69% of their boxes under 40×40 px. No threshold was tuned on it.

| All moving vehicles | IDF1 | ID switches | MOTA | IDF1 at IoU 0.3 |
|---|---|---|---|---|
| **Strict: untouched labels** | **50.2%** | **7** | 23.3% | 55.6% |
| Adjusted: riders whose bike is unlabelled are ignored | 50.5% | 7 | 24.2% | 55.9% |
| Hand-checked: real but unlabelled bikes are ignored | 53.1% | 7 | 32.4% | 58.8% |

Matches need IoU 0.5 unless stated. For small moving vehicles only, strict IDF1 is 43.6% with 4 switches. Only 25 output boxes sit on a labelled parked bike.

**Why MOTA can go negative:** it subtracts false positives from the score, and many real bikes here have no label, so tracking them correctly costs points (−30.5% on the tuning clip).

## Setup and run

Python 3.12, from the repository root:

| Windows (PowerShell) | macOS / Linux |
|---|---|
| `py -3.12 -m venv .venv` | `python3.12 -m venv .venv` |
| `.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |
| `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130` (NVIDIA GPU only) | (skip this step) |
| `pip install -r requirements.txt` | `pip install -r requirements.txt` |

```
python run.py --video data/test.mp4      # --device auto | cuda | mps | cpu
```

This writes `outputs/test_tracks.mp4` and `outputs/test_tracks.txt` (MOT format). Missing detector weights are downloaded from `detector.weights_url` in `config.yaml` *(placeholder until the release is published)*. Every threshold is in `config.yaml` with its reason.

## Data and assumptions

- **Clip:** VisDrone2019-MOT-train `uav0000288_00001_v`, frames 1–972: a busy junction with crossing paths, occlusion, parked bikes and a moving drone. Thresholds were tuned on another sequence, `uav0000278_00001_v`.
- **Frame rate:** VisDrone does not document it. We assume 30 FPS and keep every third frame.
- **Small:** width and height both under 40 px.
- **Moving:** more than one box width per second after removing camera motion, until it drops below half a width. A rider waiting at the lights is not reported, but keeps the same ID if the track survives the wait.
- **Offline:** a track is judged on its whole history, with about one second of look-ahead.
- **Labels are imperfect:** some drift off the bike and many visible bikes have none. We did not edit them.

## Detection

YOLO26m, a current detector that trains at 1280 px on an 8 GB GPU, fine-tuned on VisDrone with one "two-wheeler" class. COCO weights found only 30% of small moving targets at confidence 0.1; fine-tuning raised that to 52%. Every sequence showing the same places as our clips was kept out of training.

For small objects we also tried 3×2 enlarged tiles. After fine-tuning they found no more on the tuning clip than the full frame and took five times as long, so we use the full frame.

## Tracker

- **Motion:** constant-velocity Kalman filter on the box, with noise in box sizes. The camera's homography, from background optical flow, moves each prediction's centre and velocity. Its covariance is left alone, because the camera barely rotates or zooms between frames.
- **Cost:** centre distance divided by box size, within a gate that widens with missed frames, solved by one Hungarian pass.
- **Birth:** needs a detection of at least 0.4 confidence that does not overlap a claimed vehicle, then 3 hits in 4 frames. A wrong start creates a false track, so it must be strict.
- **Continuing and death:** 0.2 confidence is enough to continue, because the prediction already says where to look. A track ends after more than 10 missed frames (1 s).

**What mattered** (IDF1 on the test clip, identical detections):

| Cost | With camera compensation | Without |
|---|---|---|
| Distance | 50.2% | 33.9% |
| IoU | 49.2% | 36.3% |

Camera compensation is the important choice. Distance and IoU are tied: we chose distance because IoU is zero for any near miss, but once the camera is compensated, boxes in this clip usually still overlap. Given perfect detections the tracker reaches 96.4% IDF1, so most of the loss comes before it.

## Throughput

RTX 4060 Laptop (8 GB), i7-13620H, Windows 11, whole test clip:

| ms per frame | Decode | Detect | Camera motion | Track + moving filter | End to end |
|---|---|---|---|---|---|
| GPU | 2 | 19 | 22 | 1 | **23 FPS** (19 FPS with the annotated video) |
| CPU only | 2 | 460 | 24 | 2 | 2 FPS |

## Where it fails

Times refer to the annotated video.

1. **Deep shade and distance.** In the darkest areas it finds 19% of moving bikes, against about 60% in normal light. Under 15 px it finds 3%. The last 5 seconds, where the street is in shadow, are the worst part.
2. **Weak detections on visible riders.** One rider on the crossing is found in only 9% of frames from 0:00 to 0:10, and a rider in pink is missed at 0:14.
3. **ID jumps between close riders.** At 0:21 ID 68 jumps from a bike carrying two people to the cyclist beside it.
4. **Crowded parked rows.** In the first 4 seconds a few tracks hop along the parked bikes at the bottom right. The hops look like movement, so they are reported.

We cut the clip before the drone whip-pans at source frame 975, so fast pans are untested.

## With another week

Where the 1,145 missed boxes go, out of 2,077:

| Cause | Share |
|---|---|
| Nothing detected, or a box too loose to count | 49% |
| Detected, but too weak to continue a track (under 0.2) | 40% |
| Lost by the tracker: birth 5%, moving filter 3%, ended track 2% | 10% |

1. **The detector first.** Add VisDrone-DET images and stronger brightness changes in training, aimed at shade and tiny bikes.
2. **Then the weak detections.** Accept them only very close to a confident prediction. Simply lowering the threshold made the tuning clip worse.
3. **Review the labels of both clips**, so that scores reflect the tracker.

More: [details and measurements](docs/details.md) · [scores](results/metrics_test.txt) · [ablation](results/ablation.txt) · [hand-checked tracks](results/false_tracks_test.jpg)
