# ParkSight

Local **Streamlit** demo for **aerial / drone parking-lot** occupancy: vehicle counts and annotated boxes on still images, plus count-over-time on recorded clips.

Designed for **CPU-only** laptops. The demo uses **Geo-trax YOLOv8s** (drone bird’s-eye view); weights download once from Hugging Face (~23 MB).

## Quick start

```bash
cd "Car Park"
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
python scripts/download_models.py                  # → models/
streamlit run app.py
```

- **Images:** upload JPG/PNG drone shots (or use files in `samples/`).
- **Video replay:** upload MP4/MOV/WebM, click **Analyze video** — sampled frames (~2 FPS, max 960px wide, first 15s) with ByteTrack IDs on boxes and a **Vehicle count over time** chart.

Bundled demo images: `samples/` (sources in `samples/ATTRIBUTION.md`).

## Models (evaluation / training)

| Preset | When to use |
|--------|-------------|
| **Geo-trax YOLOv8s (aerial / drone BEV)** | Demo default — best on bundled sample images |
| **YOLOv8n (COCO)** | Fallback for `scripts/evaluate.py` comparisons |
| **Fine-tuned CARPK (local)** | After `scripts/train_carpk.py` → `models/carpk_yolov8n_best.pt` |

Weights: `python scripts/download_models.py` or auto-download on first inference.

## Evaluation

Manual count manifest (`eval/sample_manifest.json`):

```bash
python scripts/evaluate.py --manifest eval/sample_manifest.json --model geotrax_aerial
python scripts/evaluate.py --manifest eval/sample_manifest.json --model coco_pretrained --output eval/metrics_coco.json
```

With CARPK extracted under `data/carpk_raw/`:

```bash
python scripts/prepare_carpk.py --prepare --max-images 400
python scripts/evaluate.py --model geotrax_aerial
python scripts/train_carpk.py --epochs 15
```

## Video benchmark (optional, offline)

For comparing model presets on a fixed clip:

```bash
python scripts/download_sample_video.py   # optional ~111 MB → samples/video/
python scripts/benchmark_video_models.py
```

Writes `eval/metrics_video_models.json` (stability heuristic — not ground-truth accuracy).

## Project layout

- `app.py` — ParkSight Streamlit UI (images + video replay)
- `src/detector.py` — YOLO inference (optional tiling + merge NMS)
- `src/video_replay.py` — sampled MP4 processing + ByteTrack overlay
- `src/freespace.py` — offline heuristic (not used in demo UI)
- `scripts/` — download, CARPK prep/train, evaluation, synthetic samples
- `eval/` — metrics JSON and sample manifest

## Synthetic samples (offline)

```bash
python scripts/generate_samples.py
```

Creates `samples/synthetic_lot_*.jpg` and `eval/sample_manifest_synthetic.json` with exact counts.

## Notes

- Vehicle **count** is the primary metric for arbitrary lots and angles.
- Geo-trax counts on bundled Pexels samples are approximate vs manual labels (see `eval/metrics_geotrax.json`).
- **Video replay** counts are **visible vehicles in sampled frames** at reduced resolution — not a full-clip occupancy audit.
- CARPK is not redistributed; obtain it from the dataset authors and place under `data/carpk_raw/`.
