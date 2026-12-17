# Setup by platform

Use Python 3.12 and run these from the repository root:

| Windows (PowerShell) | macOS / Linux |
|---|---|
| `py -3.12 -m venv .venv` | `python3.12 -m venv .venv` |
| `.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |
| `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130` | (skip this step) |
| `pip install -r requirements.txt` | `pip install -r requirements.txt` |

The extra Windows step is only for NVIDIA GPUs, because the default Windows build of PyTorch is CPU-only.

`run.py` picks CUDA, then Apple MPS, then CPU. To choose yourself, pass `--device cuda`, `mps` or `cpu`.

## Input clip

Save [the clip](https://github.com/HareharanN/small-vehicle-tracking/releases/download/v1.0/test.mp4) as `data/test.mp4`, or pass any other video with `--video`. The thresholds assume about 10 FPS.

## Detector weights

The weights (44 MB) are not in the repository. If `weights/yolo26m_visdrone.pt` is missing, `run.py` downloads it from `detector.weights_url` in `config.yaml`. To train them yourself, see [details](details.md#fine-tuning).

## Tested versions

Python 3.12, torch 2.14.1, ultralytics 8.4.240, opencv-python 5.1.0, numpy 2.5.5, scipy 1.18.1 and motmetrics 1.4.0 on Windows 11. We have not tested macOS or Linux.
