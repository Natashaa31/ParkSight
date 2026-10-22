#!/usr/bin/env python3
"""Evaluate vehicle counting (MAE) and detection metrics on labeled images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import FINETUNED_MODEL_NAME, MODELS_DIR
from src.detector import VehicleDetector


def count_gt_from_mat(mat_path: Path) -> int:
    data = sio.loadmat(str(mat_path))
    if "bbox" in data:
        boxes = np.asarray(data["bbox"])
    elif "box_new" in data:
        boxes = np.asarray(data["box_new"])
    else:
        keys = [k for k in data if not k.startswith("__")]
        boxes = np.asarray(data[keys[0]])
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, -1)
    return int(len([b for b in boxes if len(b) >= 4 and b[2] > 1 and b[3] > 1]))


def yolo_label_count(lbl_path: Path) -> int:
    if not lbl_path.is_file():
        return 0
    return sum(1 for line in lbl_path.read_text().strip().splitlines() if line.strip())


def box_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / (ua + 1e-6)


def load_gt_boxes_mat(mat_path: Path, w: int, h: int) -> list:
    data = sio.loadmat(str(mat_path))
    key = "bbox" if "bbox" in data else ("box_new" if "box_new" in data else None)
    if key is None:
        return []
    boxes = np.asarray(data[key], dtype=float)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, -1)
    out = []
    for row in boxes:
        if len(row) < 4:
            continue
        x, y, bw, bh = row[:4]
        if bw <= 1 or bh <= 1:
            continue
        out.append((int(x), int(y), int(x + bw), int(y + bh)))
    return out


def evaluate_carpk_test(model_path: str, conf: float = 0.25) -> dict:
    test_img = ROOT / "data" / "carpk_yolo" / "images" / "test"
    ann_dir = ROOT / "data" / "carpk_raw" / "Annotations"
    if not test_img.is_dir():
        return {"error": "No CARPK test split. Run prepare_carpk.py after extracting CARPK."}

    detector = VehicleDetector(model_path=model_path, conf=conf)
    gt_counts, pred_counts = [], []
    tp = fp = fn = 0
    iou_thresh = 0.5

    for img_path in sorted(test_img.glob("*.*")):
        if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        mat = ann_dir / (img_path.stem + ".mat")
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        gt_n = count_gt_from_mat(mat) if mat.is_file() else yolo_label_count(
            ROOT / "data" / "carpk_yolo" / "labels" / "test" / (img_path.stem + ".txt")
        )
        res = detector.detect(bgr)
        gt_counts.append(gt_n)
        pred_counts.append(res.vehicle_count)

        if mat.is_file():
            gt_boxes = load_gt_boxes_mat(mat, w, h)
            pred_boxes = [d.bbox_xyxy for d in res.detections]
            matched_gt = set()
            for pb in pred_boxes:
                best_iou, best_j = 0.0, -1
                for j, gb in enumerate(gt_boxes):
                    if j in matched_gt:
                        continue
                    iou = box_iou(pb, gb)
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_iou >= iou_thresh and best_j >= 0:
                    tp += 1
                    matched_gt.add(best_j)
                else:
                    fp += 1
            fn += len(gt_boxes) - len(matched_gt)

    if not gt_counts:
        return {"error": "No test images evaluated."}

    gt_arr = np.array(gt_counts, dtype=float)
    pred_arr = np.array(pred_counts, dtype=float)
    mae = float(np.mean(np.abs(gt_arr - pred_arr)))
    rmse = float(np.sqrt(np.mean((gt_arr - pred_arr) ** 2)))

    out = {
        "n_images": len(gt_counts),
        "count_mae": round(mae, 3),
        "count_rmse": round(rmse, 3),
        "mean_gt_count": round(float(gt_arr.mean()), 2),
        "mean_pred_count": round(float(pred_arr.mean()), 2),
    }
    if tp + fp + fn > 0:
        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        out["detection_precision_at_0.5_iou"] = round(precision, 3)
        out["detection_recall_at_0.5_iou"] = round(recall, 3)
    return out


def evaluate_manual(manifest: Path, model_path: str, conf: float) -> dict:
    """manifest JSON: [{\"image\": \"path\", \"count\": N}, ...]"""
    entries = json.loads(manifest.read_text())
    detector = VehicleDetector(model_path=model_path, conf=conf)
    gt, pred = [], []
    for e in entries:
        img_path = ROOT / e["image"] if not Path(e["image"]).is_absolute() else Path(e["image"])
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        gt.append(int(e["count"]))
        pred.append(detector.detect(bgr).vehicle_count)
    if not gt:
        return {"error": "No valid manifest entries."}
    gt_arr, pred_arr = np.array(gt), np.array(pred)
    return {
        "n_images": len(gt),
        "count_mae": round(float(np.mean(np.abs(gt_arr - pred_arr))), 3),
        "source": str(manifest),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model",
        choices=["geotrax_aerial", "coco_pretrained", "finetuned"],
        default="geotrax_aerial",
    )
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--manifest", type=Path, default=None, help="Optional manual count manifest")
    p.add_argument("--output", type=Path, default=ROOT / "eval" / "metrics.json")
    args = p.parse_args()

    if args.model == "finetuned":
        mp = str(MODELS_DIR / FINETUNED_MODEL_NAME)
        if not Path(mp).is_file():
            print("Fine-tuned model not found; using geotrax_aerial.")
            mp = "geotrax_aerial"
    else:
        mp = args.model

    if args.manifest and args.manifest.is_file():
        metrics = evaluate_manual(args.manifest, mp, args.conf)
    else:
        metrics = evaluate_carpk_test(mp, args.conf)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
