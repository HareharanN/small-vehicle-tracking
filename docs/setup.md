# Setup by platform

Python 3.12, from the repository root:

| Windows (PowerShell) | macOS / Linux |
|---|---|
| `py -3.12 -m venv .venv` | `python3.12 -m venv .venv` |
| `.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |
| `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130` | (skip this step) |
| `pip install -r requirements.txt` | `pip install -r requirements.txt` |

The extra Windows step is for NVIDIA GPUs: the default Windows build of PyTorch is CPU-only. Without an NVIDIA GPU, skip it.

`run.py` picks CUDA, then Apple MPS, then CPU. Use `--device cuda`, `mps` or `cpu` to choose yourself.

**Input clip:** save it as `data/test.mp4`, or pass any other video with `--video`. The thresholds assume about 10 FPS.

**Detector weights** (44 MB) are not in the repository. If `weights/yolo26m_visdrone.pt` is missing, `run.py` downloads it from `detector.weights_url` in `config.yaml`. *That URL is a placeholder until the weights are published.* Until then, train them as described in [details](details.md#fine-tuning).

Tested with Python 3.12, torch 2.14.1, ultralytics 8.4.240, opencv-python 5.1.0, numpy 2.5.5, scipy 1.18.1 and motmetrics 1.4.0 on Windows 11. macOS and Linux have not been tested.
