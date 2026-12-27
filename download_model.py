"""Manual setup utility to download YOLOv8 weights before running the app.

The web application itself (app.py / tracking.py) NEVER downloads weights or
makes network requests at runtime. Run this script only during initial setup
if you need to fetch or switch between yolov8n.pt and yolov8s.pt.

Usage:
    python download_model.py              # downloads models/yolov8n.pt
    python download_model.py --model yolov8s.pt
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

WEIGHT_URLS = {
    "yolov8n.pt": "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt",
    "yolov8s.pt": "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8s.pt",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download local YOLOv8 weights for offline runtime.")
    parser.add_argument(
        "--model",
        choices=sorted(WEIGHT_URLS.keys()),
        default="yolov8n.pt",
        help="Model weights filename to download (default: yolov8n.pt)",
    )
    args = parser.parse_args()

    models_dir = Path(__file__).resolve().parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / args.model
    url = WEIGHT_URLS[args.model]

    print(f"Downloading {args.model} from {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"Saved {dest} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
