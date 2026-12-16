"""Device choice and timing that works on CUDA, Apple MPS and CPU."""
import torch


def pick_device(name="auto"):
    """Resolve "auto" to the best available device, or use the one asked for."""
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def synchronize(device):
    """Wait for queued GPU work. Without this, timings only measure queuing."""
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()
