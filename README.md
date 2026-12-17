# Small vehicle detection and tracking

Detects and tracks small moving two-wheelers in 1280×720, 10 FPS drone video, with a tracker written from scratch.

**Status: in progress.** Data preparation, camera-motion compensation, the moving/parked rule and the fine-tuned detector are done; tracking and results will be added as they are built.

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
- **Some labels cover hidden bikes, and many visible bikes have none.** At confidence 0.2, 52% of detections on the tuning clip and 26% on the test clip are away from any labelled two-wheeler. We looked at 30 random ones per clip: about three quarters were real two-wheelers. Often only the rider is labelled, as "people" (category 2), so measured precision is lower than the real one.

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

We use YOLO26m with bicycle and motorcycle merged into one class. COCO weights miss most targets here, because COCO has few small vehicles seen from above, so we fine-tuned on the rest of VisDrone2019-MOT-train.

Recall on small moving targets, COCO weights → fine-tuned:

| Clip, mode | ms/frame (RTX 4060 Laptop) | Confidence | Recall, IoU 0.5 | Recall, IoU 0.3 | Precision, IoU 0.5 |
|---|---|---|---|---|---|
| Tuning, full frame | 22 | 0.01 | 26 → 75% | 44 → 95% | 14 → 10% |
| | | 0.10 | 19 → 68% | 33 → 89% | 29 → 25% |
| Tuning, tiles | 98 | 0.10 | 20 → 61% | 45 → 80% | 20 → 27% |
| Tuning, tiles + full | 121 | 0.10 | 24 → 68% | 49 → 88% | 20 → 21% |
| Test, full frame | 22 | 0.01 | 40 → 68% | 55 → 84% | 30 → 22% |
| | | 0.10 | 30 → 52% | 38 → 64% | 59 → 45% |
| Test, tiles | 98 | 0.10 | 32 → 43% | 46 → 50% | 50 → 41% |
| Test, tiles + full | 122 | 0.10 | 38 → 56% | 52 → 69% | 49 → 39% |

- **Small objects.** We tried enlarging the picture: 3×2 overlapping tiles at about 2×, alone and merged with the full frame. It helped the COCO weights. After fine-tuning at 1280 px, the full frame alone does as well on the tuning clip and is over five times faster, so that is what we use.
- **The target we set was missed.** We wanted 80% recall at 50% precision. At that precision the fine-tuned model reaches 5% on the tuning clip and 50% on the test clip. Unlabelled bikes hold precision down (see data caveats), but real misses remain too.
- **The tracker gets weak detections as well.** Most moving bikes are found at low confidence, so a weak detection may continue a track but not start one.

Full confidence sweeps: [COCO weights](results/detector_yolo26m.txt), [fine-tuned](results/detector_yolo26m_visdrone.txt). Random misses: [COCO weights](results/missed_yolo26m.jpg), [fine-tuned](results/missed_yolo26m_visdrone.jpg).

```
python scripts/eval_detector.py   # caches detections for the tracker
python scripts/show_misses.py
```

### Fine-tuning

```
python scripts/train_detector.py            # add --resume after an interruption
```

- **Data:** every 10th frame of 43 sequences (1,739 frames), resized to 1280×720, with ignored regions greyed out. The list is in [`results/training_split.txt`](results/training_split.txt).
- **No leakage:** we left out both clips, every flight they belong to, and six more flights. Five of those show the same places as our clips, and one may share a neighbourhood with a held-out sequence. We found them by feature matching and by looking at every sequence.
- **Choosing the model:** the best epoch was picked on three held-out sequences, never on our clips. Training stopped itself after 30 epochs and kept epoch 18 (held-out mAP50 0.51). It took 1.7 hours.
