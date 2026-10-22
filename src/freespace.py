"""Experimental parking-space heuristics — not validated for arbitrary drone views."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.detector import Detection


@dataclass
class FreeSpaceResult:
    reliable: bool
    message: str
    occupied: int = 0
    free: int = 0
    unknown: int = 0
    overlay_bgr: Optional[np.ndarray] = None


def _iou(a: tuple, b: tuple) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter + 1e-6)


def _line_orientation_groups(
    lines: np.ndarray,
) -> Tuple[List[float], List[float]]:
    """Split Hough segments into near-horizontal and near-vertical angle buckets (degrees)."""
    horiz: List[float] = []
    vert: List[float] = []
    for seg in lines.reshape(-1, 4):
        x1, y1, x2, y2 = map(float, seg)
        dx, dy = x2 - x1, y2 - y1
        length = (dx * dx + dy * dy) ** 0.5
        if length < 35:
            continue
        angle = abs(np.degrees(np.arctan2(dy, dx)))
        if angle <= 25 or angle >= 155:
            horiz.append(angle)
        elif 65 <= angle <= 115:
            vert.append(angle)
    return horiz, vert


def estimate_freespace(image_bgr: np.ndarray, detections: List[Detection]) -> FreeSpaceResult:
    """
    Very conservative heuristic: infer a coarse grid of candidate slots, then mark occupied if a
    confident vehicle box overlaps a slot. Returns `reliable=False` unless marking structure and
    counts pass sanity checks against vehicle detections.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80, minLineLength=40, maxLineGap=10)

    if lines is None or len(lines) < 8:
        return FreeSpaceResult(
            reliable=False,
            message=(
                "This image does not support a reliable free-space estimate: parking markings "
                "are not detected clearly enough for automatic slot inference. Use vehicle count only."
            ),
        )

    horiz, vert = _line_orientation_groups(lines)
    if len(horiz) < 3 or len(vert) < 3:
        return FreeSpaceResult(
            reliable=False,
            message=(
                "Parking line structure is ambiguous from this angle (no clear row/column markings). "
                "Use vehicle count only."
            ),
        )

    h, w = gray.shape
    confident_dets = [d for d in detections if not d.low_confidence]
    n_conf = len(confident_dets)

    if detections:
        areas = [(d.bbox_xyxy[2] - d.bbox_xyxy[0]) * (d.bbox_xyxy[3] - d.bbox_xyxy[1]) for d in detections]
        med_area = float(np.median(areas))
        slot_w = int(max(20, min(w // 4, (med_area**0.5) * 1.2)))
        slot_h = int(max(15, min(h // 3, (med_area**0.5) * 0.9)))
    else:
        slot_w, slot_h = w // 12, h // 8

    margin_x, margin_y = w // 10, h // 10
    slots: List[tuple] = []
    y = margin_y
    while y + slot_h < h - margin_y:
        x = margin_x
        while x + slot_w < w - margin_x:
            slots.append((x, y, x + slot_w, y + slot_h))
            x += slot_w
        y += slot_h

    max_slots = max(12, n_conf * 4 + 15)
    if len(slots) < 3 or len(slots) > max_slots:
        return FreeSpaceResult(
            reliable=False,
            message=(
                "Could not infer a plausible slot grid for this image (density does not match "
                "detected vehicles). Use vehicle count only."
            ),
        )

    occupied = free = unknown = 0
    overlay = image_bgr.copy()

    for slot in slots:
        overlaps = [_iou(slot, d.bbox_xyxy) for d in confident_dets]
        max_iou = max(overlaps) if overlaps else 0.0
        if max_iou > 0.15:
            occupied += 1
            color = (0, 0, 220)
        elif max_iou > 0.05:
            unknown += 1
            color = (0, 200, 200)
        else:
            x1, y1, x2, y2 = slot
            roi = edges[y1:y2, x1:x2]
            edge_frac = float(np.mean(roi > 0)) if roi.size else 1.0
            if edge_frac < 0.08:
                free += 1
                color = (0, 180, 0)
            else:
                unknown += 1
                color = (0, 200, 200)

        cv2.rectangle(overlay, (slot[0], slot[1]), (slot[2], slot[3]), color, 1)

    total = occupied + free + unknown
    confident_total = occupied + free
    unknown_frac = unknown / total if total else 1.0

    def _unreliable(msg: str) -> FreeSpaceResult:
        return FreeSpaceResult(
            reliable=False,
            message=msg,
            occupied=occupied,
            free=free,
            unknown=unknown,
            overlay_bgr=overlay,
        )

    if confident_total < 3 or unknown_frac > 0.35:
        return _unreliable(
            "Free-space estimate is too uncertain for this image (many unknown slots or weak "
            "marking detection). Vehicle count remains the supported metric."
        )

    if n_conf >= 3:
        occ_ratio = occupied / (n_conf + 1e-6)
        if occ_ratio < 0.62 or occ_ratio > 1.25:
            return _unreliable(
                "Inferred occupied slots do not agree with confident vehicle detections. "
                "Use vehicle count only."
            )
        if abs(occupied - n_conf) / n_conf > 0.32:
            return _unreliable(
                "Slot occupancy and vehicle detections diverge too much for this view. "
                "Use vehicle count only."
            )

    if free > occupied * 1.5 + 12:
        return _unreliable(
            "Inferred empty slots are inconsistent with detected occupancy. Use vehicle count only."
        )

    return FreeSpaceResult(
        reliable=True,
        message=(
            "Experimental counts for visibly inferred slots only — not total lot capacity. "
            "Validate on-site before operational use."
        ),
        occupied=occupied,
        free=free,
        unknown=unknown,
        overlay_bgr=overlay,
    )
