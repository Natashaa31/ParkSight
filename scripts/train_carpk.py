#!/usr/bin/env python3
"""Bounded fine-tune YOLOv8n on prepared CARPK subset (optional)."""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "data" / "carpk_yolo" / "carpk.yaml"
MODELS_DIR = ROOT / "models"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--time-limit-min", type=int, default=90)
    args = parser.parse_args()

    if not DATA_YAML.is_file():
        print("Missing prepared dataset. Run: python scripts/prepare_carpk.py")
        raise SystemExit(1)

    from ultralytics import YOLO

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(MODELS_DIR),
        name="carpk_train",
        patience=5,
        device="cpu",
        workers=2,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.3,
        fliplr=0.5,
        mosaic=0.5,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    dest = MODELS_DIR / "carpk_yolov8n_best.pt"
    if best.is_file():
        dest.write_bytes(best.read_bytes())
        print("Saved fine-tuned weights to", dest)
    else:
        print("Training finished but best.pt not found; check", results.save_dir)


if __name__ == "__main__":
    main()
