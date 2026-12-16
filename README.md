# Small vehicle detection and tracking

Detects and tracks small moving two-wheelers in 1280×720, 10 FPS drone video, with a tracker written from scratch.

**Status: in progress.** Data preparation, camera-motion compensation and the moving/parked rule are done, and the pretrained detector has been measured; fine-tuning, tracking and results will be added as they are built.

## Setup

Python 3.12. From the repository root:

| Windows (PowerShell) | macOS / Linux |
|---|---|
| `py -3.12 -m venv .venv` | `python3.12 -m venv .venv` |
| `.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |
| `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130` | (skip this step) |
| `pip install -r requirements.txt` | `pip install -r requirements.txt` |

The extra Windows step is for NVIDIA GPUs: the default Windows build of PyTorch is CPU-only. The code picks CUDA, then Apple MPS, then CPU; every script that runs the detector accepts `--device` to override this.

## Data

Both clips come from [VisDrone2019-MOT-train](https://github.com/VisDrone/VisDrone-Dataset).

| Clip | Sequence | Source frames | Used for |
|---|---|---|---|
| `test` | `uav0000288_00001_v` | 1–972 (32.4 s) | Reported results only |
| `tune` | `uav0000278_00001_v` | 1–962 (32.1 s) | Choosing thresholds |

The test clip stops at frame 972 because the drone whip-pans straight afterwards, moving the picture over 100 px per source frame.

To rebuild the clips, extract the dataset, set `data.source` in `config.yaml`, and run:

```
python scripts/prepare_clip.py
python scripts/check_clips.py
python scripts/label_moving.py
```

### Data caveats

- **Frame rate is assumed.** VisDrone ships JPEG frames without a documented rate. We treat them as 30 FPS and keep every third frame.
- **Some labels drift off the bike.** In the example below the box is right at frame 560, well off at 580 and right again at 600. These are the original labels on the original frames.
- **Rider boxes are inconsistent.** Some include the rider and others cover only the bike.
- **Many mopeds are labelled "bicycle"**, so we treat bicycle and motor as one "two-wheeler" class.
- **Some labels cover hidden bikes, and some visible bikes have none.**

We did not edit any ground truth. Because a correct detection can miss IoU 0.5 through label error alone, results at IoU 0.5 are the headline and IoU 0.3 is reported alongside.

The moving/parked labels inherit this drift. On the test clip, two parked bikes (IDs 30 and 31) are still labelled moving for 11 frames each because their boxes slide off and back.

![The same ground-truth track on three source frames; the middle box is off the bike](results/label_drift.jpg)

## Assumptions

- **Small:** width and height both under 40 px at 1280×720. That is 67% of two-wheeler boxes in the test clip.
- **Moving:** the bike travels more than one box width in a second, after removing camera motion. It stays "moving" until it drops below half a width per second.
- A stretch of movement no longer than one second, with parked frames either side, is ignored, because a single jump of the box can produce it.
- **Temporarily stopped vehicles**, such as a rider waiting at the lights, are not output while they stand still. The tracker keeps following them internally, so they reappear with the same ID when they move again.
- **Bikes visible for under half a second** are too brief to call moving or parked. They are ignored in scoring: neither a miss nor a false positive.
- Ground truth and tracker output are judged by the same code, [`svt/moving.py`](svt/moving.py).

## Camera motion

The drone pans and climbs throughout, so parked bikes slide across the picture. For each frame we follow background corners with sparse optical flow and fit a homography with RANSAC. This estimates the camera only and tracks no vehicles.

| Median alignment error between frames | Before | After |
|---|---|---|
| Test clip, held-out corners | 3.22 px | 0.26 px |
| Tuning clip, held-out corners | 3.63 px | 0.61 px |

Full numbers, including the moving/parked counts, are in [`results/camera_motion.txt`](results/camera_motion.txt).

## Detection

We start from YOLO26m with COCO weights and merge its bicycle and motorcycle classes. Three modes were compared: the full frame at 1280 px, 3×2 overlapping tiles enlarged about 2×, and both merged with our own NMS.

Small moving targets on the test clip, at confidence 0.1:

| Mode | ms/frame (RTX 4060 Laptop) | Recall, IoU 0.5 | Recall, IoU 0.3 | Precision, IoU 0.5 |
|---|---|---|---|---|
| Full frame | 17 | 30% | 38% | 59% |
| Tiles | 92 | 32% | 46% | 50% |
| Tiles + full | 112 | 38% | 52% | 49% |

Pretrained weights are not good enough here: COCO has few small vehicles seen from above. The full confidence sweep for both clips is in [`results/detector_yolo26m.txt`](results/detector_yolo26m.txt), and randomly chosen misses are in [`results/missed_yolo26m.jpg`](results/missed_yolo26m.jpg).

```
python scripts/eval_detector.py   # caches detections for the tracker
python scripts/show_misses.py
```
