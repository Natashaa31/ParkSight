"""Vehicle detection and annotation for aerial parking imagery."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from src.config import (
    DEFAULT_CONF,
    DEFAULT_IOU,
    DEFAULT_MODEL,
    FINETUNED_MODEL_NAME,
    LOW_CONF_THRESHOLD,
    MODELS_DIR,
    VEHICLE_CLASS_IDS,
)
from src.models_catalog import MODEL_PRESETS, ensure_geotrax_weights


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[int, int, int, int]
    low_confidence: bool


@dataclass
class DetectionResult:
    vehicle_count: int
    detections: List[Detection]
    annotated_bgr: np.ndarray
    image_flagged: bool
    summary: str
    confidences: List[float] = field(default_factory=list)


def resolve_model_path(model_choice: str) -> str:
    """Return path or hub name for YOLO weights."""
    if model_choice in MODEL_PRESETS:
        path = MODEL_PRESETS[model_choice]["resolve"]()
        return str(path)
    if model_choice == "pretrained" or model_choice == "coco_pretrained":
        return DEFAULT_MODEL
    if model_choice == "geotrax_aerial":
        return str(ensure_geotrax_weights())
    finetuned = MODELS_DIR / FINETUNED_MODEL_NAME
    if model_choice == "finetuned" and finetuned.is_file():
        return str(finetuned)
    if model_choice == FINETUNED_MODEL_NAME and finetuned.is_file():
        return str(finetuned)
    p = Path(model_choice)
    if p.is_file():
        return str(p)
    return DEFAULT_MODEL


def _preset_for(model_choice: str) -> Dict | None:
    if model_choice in MODEL_PRESETS:
        return MODEL_PRESETS[model_choice]
    return None


def _nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float,
) -> List[int]:
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while len(order):
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_rest = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (area_i + area_rest - inter + 1e-6)
        order = rest[iou <= iou_threshold]
    return keep


class VehicleDetector:
    def __init__(
        self,
        model_path: str = "geotrax_aerial",
        conf: float = DEFAULT_CONF,
        iou: float = DEFAULT_IOU,
        low_conf_threshold: float = LOW_CONF_THRESHOLD,
        use_tiling: bool | None = None,
        tile_size: int = 640,
        tile_overlap: float = 0.25,
        imgsz: int | None = None,
    ):
        preset = _preset_for(model_path)
        self.vehicle_classes: Dict[int, str] = (
            preset["classes"] if preset else VEHICLE_CLASS_IDS
        )
        self.imgsz = imgsz if imgsz is not None else (preset["imgsz"] if preset else 640)
        self.conf = conf
        self.iou = iou
        self.low_conf_threshold = low_conf_threshold
        if use_tiling is None:
            self.use_tiling = preset["use_tiling_default"] if preset else True
        else:
            self.use_tiling = use_tiling
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.model = YOLO(resolve_model_path(model_path))

    def _predict_boxes(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        class_ids_filter = list(self.vehicle_classes.keys())

        def run_on_rgb(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            results = self.model.predict(
                source=rgb,
                conf=self.conf,
                iou=self.iou,
                imgsz=self.imgsz,
                verbose=False,
                classes=class_ids_filter,
            )[0]
            if results.boxes is None or len(results.boxes) == 0:
                return (
                    np.zeros((0, 4), dtype=float),
                    np.zeros((0,), dtype=float),
                    np.zeros((0,), dtype=int),
                )
            return (
                results.boxes.xyxy.cpu().numpy(),
                results.boxes.conf.cpu().numpy(),
                results.boxes.cls.cpu().numpy().astype(int),
            )

        if not self.use_tiling:
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            return run_on_rgb(rgb)

        h, w = image_bgr.shape[:2]
        step = max(32, int(self.tile_size * (1.0 - self.tile_overlap)))
        y_starts = list(range(0, max(h - self.tile_size, 0) + 1, step)) or [0]
        x_starts = list(range(0, max(w - self.tile_size, 0) + 1, step)) or [0]
        all_boxes, all_scores, all_cls = [], [], []
        for y0 in y_starts:
            for x0 in x_starts:
                tile = image_bgr[y0 : y0 + self.tile_size, x0 : x0 + self.tile_size]
                if tile.shape[0] < self.tile_size or tile.shape[1] < self.tile_size:
                    pad = np.zeros((self.tile_size, self.tile_size, 3), dtype=np.uint8)
                    pad[: tile.shape[0], : tile.shape[1]] = tile
                    tile = pad
                rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
                boxes, scores, cls_ids = run_on_rgb(rgb)
                if len(boxes) == 0:
                    continue
                boxes = boxes.copy()
                boxes[:, [0, 2]] += x0
                boxes[:, [1, 3]] += y0
                boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
                boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
                all_boxes.append(boxes)
                all_scores.append(scores)
                all_cls.append(cls_ids)

        if not all_boxes:
            return (
                np.zeros((0, 4), dtype=float),
                np.zeros((0,), dtype=float),
                np.zeros((0,), dtype=int),
            )
        boxes = np.vstack(all_boxes)
        scores = np.concatenate(all_scores)
        cls_ids = np.concatenate(all_cls)
        keep = _nms_boxes(boxes, scores, cls_ids, self.iou)
        return boxes[keep], scores[keep], cls_ids[keep]

    def detect(self, image_bgr: np.ndarray) -> DetectionResult:
        boxes, confs, cls_ids = self._predict_boxes(image_bgr)

        detections: List[Detection] = []
        annotated = image_bgr.copy()

        for box, conf, cls_id in zip(boxes, confs, cls_ids):
            cid = int(cls_id)
            if cid not in self.vehicle_classes:
                continue
            x1, y1, x2, y2 = map(int, box)
            low = float(conf) < self.low_conf_threshold
            name = self.vehicle_classes[cid]
            detections.append(
                Detection(
                    class_id=cid,
                    class_name=name,
                    confidence=float(conf),
                    bbox_xyxy=(x1, y1, x2, y2),
                    low_confidence=low,
                )
            )
            color = (0, 165, 255) if low else (0, 200, 0)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"{name} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
            cv2.putText(
                annotated,
                label,
                (x1, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

        count = len(detections)
        low_count = sum(1 for d in detections if d.low_confidence)
        image_flagged = low_count > 0 or count == 0

        if count == 0:
            summary = "No vehicles detected — image flagged (verify angle/lighting or lower confidence)."
        elif low_count:
            summary = (
                f"{count} vehicle(s); {low_count} low-confidence detection(s) — review flagged boxes (orange)."
            )
        else:
            summary = f"{count} vehicle(s) detected with acceptable confidence."

        return DetectionResult(
            vehicle_count=count,
            detections=detections,
            annotated_bgr=annotated,
            image_flagged=image_flagged,
            summary=summary,
            confidences=[d.confidence for d in detections],
        )


def load_image_bgr(path_or_bytes) -> np.ndarray:
    if isinstance(path_or_bytes, (str, Path)):
        img = cv2.imread(str(path_or_bytes))
        if img is None:
            raise ValueError(f"Could not read image: {path_or_bytes}")
        return img
    arr = np.frombuffer(path_or_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode uploaded image bytes")
    return img
