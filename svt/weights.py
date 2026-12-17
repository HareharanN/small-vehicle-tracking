"""Fetch the fine-tuned detector weights, which are too large for the repository."""
import shutil
import urllib.request
from pathlib import Path

PLACEHOLDER = "REPLACE-ME"


def ensure_weights(path, url):
    """Return path, downloading the file first if it is missing.

    The download goes to a temporary name, so an interrupted one is never
    mistaken for a finished file on the next run.
    """
    path = Path(path)
    if path.exists():
        return path
    if PLACEHOLDER in url:
        raise SystemExit(f"{path} is missing and detector.weights_url in config.yaml is still a "
                         "placeholder. Set the URL, or train with scripts/train_detector.py.")
    print(f"downloading {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as file:
        shutil.copyfileobj(response, file)
    partial.replace(path)
    return path
