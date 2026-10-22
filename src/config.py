"""Configuration for ParkSight."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Default COCO vehicle IDs (YOLOv8n); aerial presets use their own maps in models_catalog.py
VEHICLE_CLASS_IDS = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Default pretrained checkpoint (downloads on first use)
DEFAULT_MODEL = "yolov8n.pt"

# Inference defaults (CPU-friendly)
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.45
LOW_CONF_THRESHOLD = 0.40

# Paths
MODELS_DIR = PROJECT_ROOT / "models"
SAMPLES_DIR = PROJECT_ROOT / "samples"
DATA_DIR = PROJECT_ROOT / "data"
EVAL_DIR = PROJECT_ROOT / "eval"

FINETUNED_MODEL_NAME = "carpk_yolov8n_best.pt"
CARPK_CANDIDATE_NAME = "carpk_yolov8n_candidate.pt"

# Recorded video replay (CPU-friendly defaults)
VIDEO_SAMPLES_DIR = SAMPLES_DIR / "video"
VIDEO_MAX_DURATION_SEC = 15.0
VIDEO_SAMPLE_FPS = 2.0
VIDEO_MAX_WIDTH = 960
