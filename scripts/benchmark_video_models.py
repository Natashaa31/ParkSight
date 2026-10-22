#!/usr/bin/env python3
"""Compare model presets on a recorded parking clip (sampled frames)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import VIDEO_SAMPLES_DIR
from src.models_catalog import MODEL_PRESETS, VIDEO_MODE_DEFAULT
from src.video_replay import get_video_detector, process_recorded_video


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--video",
        type=Path,
        default=VIDEO_SAMPLES_DIR / "pexels_3848792_parking_aerial.mp4",
    )
    p.add_argument("--max-duration", type=float, default=12.0)
    p.add_argument("--output", type=Path, default=ROOT / "eval" / "metrics_video_models.json")
    args = p.parse_args()

    args.video = args.video.resolve()
    if not args.video.is_file():
        print("Video not found:", args.video)
        print("Run: python scripts/download_sample_video.py")
        raise SystemExit(1)

    video_path = args.video.resolve()
    try:
        video_rel = str(video_path.relative_to(ROOT.resolve()))
    except ValueError:
        video_rel = str(video_path)
    report = {"video": video_rel, "models": {}}
    for key, preset in MODEL_PRESETS.items():
        det = get_video_detector(
            key,
            conf=0.25,
            iou=0.45,
            low_conf=0.40,
            use_tiling=preset["use_tiling_default"],
        )
        result = process_recorded_video(
            args.video,
            det,
            max_duration_sec=args.max_duration,
            target_sample_fps=2.0,
            max_width=960,
            use_tracking=True,
        )
        counts = [s.vehicle_count for s in result.samples]
        if counts:
            mean_c = sum(counts) / len(counts)
            spread = max(counts) - min(counts)
        else:
            mean_c, spread = 0.0, 0
        report["models"][key] = {
            "n_samples": len(counts),
            "mean_count": round(mean_c, 2),
            "min_count": min(counts) if counts else 0,
            "max_count": max(counts) if counts else 0,
            "count_spread": spread,
            "tiling": preset["use_tiling_default"],
        }
        print(key, report["models"][key])

    # Prefer stable, non-zero mean; tie-break toward higher mean if aerial clip
    best = VIDEO_MODE_DEFAULT
    best_score = -1.0
    for key, m in report["models"].items():
        if m["mean_count"] <= 0:
            continue
        stability = 1.0 / (1.0 + m["count_spread"])
        score = m["mean_count"] * stability
        if score > best_score:
            best_score = score
            best = key
    report["recommended_video_preset"] = best
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Recommended video preset:", best)
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
