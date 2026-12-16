# Small vehicle detection and tracking

Detects and tracks small moving two-wheelers in 1280×720, 10 FPS drone video, with a tracker written from scratch.

**Status: in progress.** The data preparation is done; detection, tracking and results will be added as they are built.

## Setup

Python 3.12. From the repository root:

| Windows (PowerShell) | macOS / Linux |
|---|---|
| `py -3.12 -m venv .venv` | `python3.12 -m venv .venv` |
| `.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |
| `pip install -r requirements.txt` | `pip install -r requirements.txt` |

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
```

### Data caveats

- **Frame rate is assumed.** VisDrone ships JPEG frames without a documented rate. We treat them as 30 FPS and keep every third frame.
- **Some labels drift off the bike.** In the example below the box is right at frame 560, well off at 580 and right again at 600. These are the original labels on the original frames.
- **Rider boxes are inconsistent.** Some include the rider and others cover only the bike.
- **Many mopeds are labelled "bicycle"**, so we treat bicycle and motor as one "two-wheeler" class.
- **Some labels cover hidden bikes, and some visible bikes have none.**

We did not edit any ground truth. Because a correct detection can miss IoU 0.5 through label error alone, results at IoU 0.5 are the headline and IoU 0.3 is reported alongside.

![The same ground-truth track on three source frames; the middle box is off the bike](results/label_drift.jpg)
