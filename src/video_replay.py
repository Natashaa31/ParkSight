"""Recorded MP4 replay: sampled detection + optional ByteTrack IDs (CPU-friendly)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from ultralytics.trackers import BYTETracker
from ultralytics.utils import IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml

from src.detector import VehicleDetector


@dataclass
class VideoFrameSample:
    time_sec: float
    frame_index: int
    vehicle_count: int
    track_ids: List[int] = field(default_factory=list)
    annotated_bgr: Optional[np.ndarray] = None


@dataclass
class VideoReplayResult:
    samples: List[VideoFrameSample]
    duration_sec: float
    processed_frames: int
    source_fps: float
    max_width: int
    model_key: str
    preview_bgr: Optional[np.ndarray] = None
    message: str = ""


def _resize_frame(frame_bgr: np.ndarray, max_width: int) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if w <= max_width:
        return frame_bgr
    scale = max_width / w
    nh = max(1, int(h * scale))
    return cv2.resize(frame_bgr, (max_width, nh), interpolation=cv2.INTER_AREA)


def _new_tracker() -> BYTETracker:
    """Build a fresh ByteTrack instance so IDs and track state never leak between videos."""
    cfg = yaml.safe_load(Path(check_yaml("bytetrack.yaml")).read_text(encoding="utf-8"))
    return BYTETracker(IterableSimpleNamespace(**cfg))


def _assign_track_ids(tracker: BYTETracker, result) -> Dict[int, int]:
    """Update the tracker and return {detection index: track ID} for confirmed tracks."""
    tracks = tracker.update(result.boxes.cpu().numpy(), result.orig_img)
    # Rows end with [track_id, score, cls, detection_index].
    return {int(row[-1]): int(row[-4]) for row in tracks}


def _annotate_tracks(
    frame_bgr: np.ndarray, result, ids: Dict[int, int], low_conf_threshold: float
) -> Tuple[np.ndarray, int, List[int]]:
    """
    Draw every detected box; return annotated frame, count, track ids.

    ByteTrack only confirms a new track once it matches in a second frame, which fast
    vehicles may never do at low sample rates. Those are still counted, without an ID.
    """
    annotated = frame_bgr.copy()
    count = 0
    track_ids: List[int] = []

    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()

    for i, (box, conf) in enumerate(zip(boxes, confs)):
        x1, y1, x2, y2 = map(int, box)
        low = float(conf) < low_conf_threshold
        tid = ids.get(i)
        if tid is not None:
            track_ids.append(tid)
        count += 1
        color = (0, 165, 255) if low else (0, 200, 0)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"ID {tid} {conf:.2f}" if tid is not None else f"{conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(annotated, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1, y1 - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return annotated, count, track_ids


def process_recorded_video(
    video_path: Path | str,
    detector: VehicleDetector,
    *,
    max_duration_sec: float = 15.0,
    target_sample_fps: float = 2.0,
    max_width: int = 960,
    use_tracking: bool = True,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> VideoReplayResult:
    """
    Sample frames from a recorded clip (not live RTSP). Runs detection/tracking on a
    CPU-friendly schedule and returns count-over-time samples.
    """
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")

    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = total_frames / source_fps if total_frames > 0 else 0.0
    duration_sec = min(duration_sec, max_duration_sec) if duration_sec > 0 else max_duration_sec

    class_filter = list(detector.vehicle_classes.keys())
    tracker = _new_tracker() if use_tracking else None

    interval = max(1, int(round(source_fps / max(target_sample_fps, 0.5))))
    max_frame = int(duration_sec * source_fps) if duration_sec > 0 else total_frames

    samples: List[VideoFrameSample] = []
    frame_idx = 0
    processed = 0
    preview: Optional[np.ndarray] = None

    while frame_idx < max_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            break

        small = _resize_frame(frame, max_width)
        time_sec = frame_idx / source_fps

        if tracker is not None:
            det_out = detector.model.predict(
                source=small,
                conf=detector.conf,
                iou=detector.iou,
                imgsz=detector.imgsz,
                verbose=False,
                classes=class_filter,
            )[0]
            ann, count, tids = _annotate_tracks(
                small, det_out, _assign_track_ids(tracker, det_out), detector.low_conf_threshold
            )
        else:
            res = detector.detect(small)
            ann, count, tids = res.annotated_bgr, res.vehicle_count, []

        samples.append(
            VideoFrameSample(
                time_sec=round(time_sec, 2),
                frame_index=frame_idx,
                vehicle_count=count,
                track_ids=tids,
                annotated_bgr=ann,
            )
        )
        if preview is None:
            preview = ann.copy()
        processed += 1

        if progress_callback:
            frac = min(1.0, time_sec / max(duration_sec, 1e-6))
            progress_callback(frac, f"Frame {frame_idx} @ {time_sec:.1f}s — {count} vehicles")

        frame_idx += interval

    cap.release()

    return VideoReplayResult(
        samples=samples,
        duration_sec=round(duration_sec, 2),
        processed_frames=processed,
        source_fps=source_fps,
        max_width=max_width,
        model_key=getattr(detector, "_model_key", "unknown"),
        preview_bgr=preview,
        message=(
            "Processed a recorded MP4 clip (not a live camera). Counts reflect visible "
            "vehicles in sampled frames at reduced resolution."
        ),
    )


def get_video_detector(
    model_key: str,
    conf: float,
    iou: float,
    low_conf: float,
    use_tiling: bool,
) -> VehicleDetector:
    det = VehicleDetector(
        model_path=model_key,
        conf=conf,
        iou=iou,
        low_conf_threshold=low_conf,
        use_tiling=use_tiling,
    )
    det._model_key = model_key  # noqa: SLF001 — for result metadata
    return det
