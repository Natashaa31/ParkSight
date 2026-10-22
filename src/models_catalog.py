"""Model presets for vehicle detection."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from src.config import DEFAULT_MODEL, MODELS_DIR

# COCO classes for vanilla YOLOv8n
COCO_VEHICLE_CLASSES: Dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Geo-trax YOLOv8s (drone BEV; includes CARPK in training mix)
GEOTRAX_REPO = "rfonod/geo-trax"
GEOTRAX_FILENAME = "geotrax_hbb_yolov8s_1920_v1.pt"
GEOTRAX_VEHICLE_CLASSES: Dict[int, str] = {
    0: "car",
    1: "bus",
    2: "truck",
    3: "motorcycle",
}


def ensure_geotrax_weights() -> Path:
    dest = MODELS_DIR / GEOTRAX_FILENAME
    if dest.is_file():
        return dest
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download

    downloaded = Path(hf_hub_download(repo_id=GEOTRAX_REPO, filename=GEOTRAX_FILENAME))
    import shutil

    shutil.copy2(downloaded, dest)
    return dest


# Default for recorded MP4 tab (see scripts/benchmark_video_models.py)
VIDEO_MODE_DEFAULT = "geotrax_aerial"

MODEL_PRESETS = {
    "geotrax_aerial": {
        "label": "Geo-trax YOLOv8s (aerial / drone BEV)",
        "resolve": ensure_geotrax_weights,
        "classes": GEOTRAX_VEHICLE_CLASSES,
        "imgsz": 1280,
        "use_tiling_default": False,
    },
    "coco_pretrained": {
        "label": "YOLOv8n (COCO, ground-level bias)",
        "resolve": lambda: Path(DEFAULT_MODEL),
        "classes": COCO_VEHICLE_CLASSES,
        "imgsz": 640,
        "use_tiling_default": True,
    },
}
