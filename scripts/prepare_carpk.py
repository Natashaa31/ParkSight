#!/usr/bin/env python3
"""Convert a bounded CARPK subset to YOLO format for fine-tuning."""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

import numpy as np
import scipy.io as sio
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CARPK = ROOT / "data" / "carpk_raw"
OUT = ROOT / "data" / "carpk_yolo"


def download_instructions():
    print(
        "CARPK is not auto-downloaded (large archive).\n"
        "1. Request/download CARPK from the authors (see README).\n"
        f"2. Extract so images are under {DEFAULT_CARPK / 'Images'} and "
        f"annotations under {DEFAULT_CARPK / 'Annotations'}.\n"
        "3. Re-run this script with --prepare."
    )


def parse_carpk_txt(txt_path: Path) -> list:
    """CARPK .txt lines: xmin ymin xmax ymax (pixel coords)."""
    out = []
    for line in txt_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        x1, y1, x2, y2 = map(float, parts[:4])
        w, h = x2 - x1, y2 - y1
        if w <= 1 or h <= 1:
            continue
        out.append((x1, y1, w, h))
    return out


def parse_carpk_annotation(mat_path: Path) -> list:
    """Return list of (x, y, w, h) in pixel coords."""
    data = sio.loadmat(str(mat_path))
    # CARPK .mat stores 'bbox' Nx4 as [x_left, y_top, width, height] or similar
    if "bbox" in data:
        boxes = data["bbox"]
    elif "box_new" in data:
        boxes = data["box_new"]
    else:
        keys = [k for k in data if not k.startswith("__")]
        boxes = data[keys[0]]
    boxes = np.asarray(boxes, dtype=float)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, -1)
    out = []
    for row in boxes:
        if len(row) < 4:
            continue
        x, y, w, h = row[:4]
        if w <= 1 or h <= 1:
            continue
        out.append((float(x), float(y), float(w), float(h)))
    return out


def lot_id_from_name(name: str) -> str:
    """CARPK images often named like 20161225_xxx — use prefix before second underscore as lot key."""
    parts = Path(name).stem.split("_")
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return Path(name).stem


def prepare(max_images: int, holdout_lot: str | None, seed: int):
    img_dir = DEFAULT_CARPK / "Images"
    ann_dir = DEFAULT_CARPK / "Annotations"
    if not img_dir.is_dir() or not ann_dir.is_dir():
        download_instructions()
        raise SystemExit(1)

    pairs = []
    for img_path in sorted(img_dir.glob("*.png")) + sorted(img_dir.glob("*.jpg")):
        mat = ann_dir / (img_path.stem + ".mat")
        txt = ann_dir / (img_path.stem + ".txt")
        if mat.is_file():
            pairs.append((img_path, mat, "mat"))
        elif txt.is_file():
            pairs.append((img_path, txt, "txt"))

    if not pairs:
        raise SystemExit("No image/annotation pairs found in CARPK folders.")

    rng = np.random.default_rng(seed)
    rng.shuffle(pairs)
    pairs = pairs[:max_images]

    lots = {lot_id_from_name(p[0].name) for p in pairs}
    if holdout_lot is None and len(lots) >= 2:
        holdout_lot = sorted(lots)[-1]

    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = {"train": 0, "val": 0, "test": 0}
    for img_path, ann_path, ann_kind in tqdm(pairs, desc="Converting"):
        lot = lot_id_from_name(img_path.name)
        if holdout_lot and lot == holdout_lot:
            split = "test"
        else:
            split = "train" if rng.random() < 0.85 else "val"

        import cv2

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        if ann_kind == "txt":
            boxes = parse_carpk_txt(ann_path)
        else:
            boxes = parse_carpk_annotation(ann_path)
        if not boxes:
            continue

        label_lines = []
        for x, y, bw, bh in boxes:
            cx = (x + bw / 2) / w
            cy = (y + bh / 2) / h
            nw = bw / w
            nh = bh / h
            if nw <= 0 or nh <= 0:
                continue
            label_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        if not label_lines:
            continue

        dest_img = OUT / "images" / split / img_path.name
        dest_lbl = OUT / "labels" / split / (img_path.stem + ".txt")
        shutil.copy2(img_path, dest_img)
        dest_lbl.write_text("\n".join(label_lines) + "\n")
        stats[split] += 1

    yaml_path = OUT / "carpk.yaml"
    yaml_path.write_text(
        f"path: {OUT.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n  0: car\n"
    )
    print("Split counts:", stats)
    print("Hold-out lot:", holdout_lot)
    print("Wrote", yaml_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-images", type=int, default=400, help="Cap images for bounded training")
    p.add_argument("--holdout-lot", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    prepare(args.max_images, args.holdout_lot, args.seed)


if __name__ == "__main__":
    main()
