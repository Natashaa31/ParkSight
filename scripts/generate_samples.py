#!/usr/bin/env python3
"""Generate small synthetic aerial-style parking images with known vehicle counts."""

from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "samples"


def make_lot(seed: int, n_cars: int, name: str) -> dict:
    rng = random.Random(seed)
    h, w = 720, 1280
    img = np.full((h, w, 3), 180, dtype=np.uint8)
    # pavement noise
    noise = np.random.default_rng(seed).integers(-15, 16, (h, w, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 120, 220).astype(np.uint8)
    # lane lines
    for x in range(80, w - 80, 95):
        cv2.line(img, (x, 60), (x, h - 60), (220, 220, 220), 2)
    for y in range(100, h - 100, 130):
        cv2.line(img, (40, y), (w - 40, y), (210, 210, 210), 1)

    placed = []
    attempts = 0
    while len(placed) < n_cars and attempts < n_cars * 50:
        attempts += 1
        cw, ch = rng.randint(55, 75), rng.randint(95, 115)
        x = rng.randint(90, w - cw - 90)
        y = rng.randint(80, h - ch - 80)
        rect = (x, y, x + cw, y + ch)
        if any(abs(x - p[0]) < 85 and abs(y - p[1]) < 125 for p in placed):
            continue
        placed.append((x, y))
        color = (rng.randint(20, 220), rng.randint(20, 220), rng.randint(20, 220))
        cv2.rectangle(img, (x, y), (x + cw, y + ch), color, -1)
        cv2.rectangle(img, (x, y), (x + cw, y + ch), (30, 30, 30), 2)
        # shadow
        cv2.rectangle(img, (x + 8, y + 8), (x + cw + 8, y + ch + 8), (90, 90, 90), -1)
        cv2.rectangle(img, (x, y), (x + cw, y + ch), color, -1)

    path = OUT / name
    cv2.imwrite(str(path), img)
    return {"image": f"samples/{name}", "count": len(placed)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = [
        make_lot(1, 12, "synthetic_lot_a.jpg"),
        make_lot(2, 28, "synthetic_lot_b.jpg"),
        make_lot(3, 7, "synthetic_lot_c.jpg"),
    ]
    out_manifest = ROOT / "eval" / "sample_manifest_synthetic.json"
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote samples and {out_manifest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
