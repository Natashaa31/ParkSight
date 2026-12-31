"""ParkSight — Streamlit demo for aerial parking occupancy."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    DEFAULT_CONF,
    DEFAULT_IOU,
    LOW_CONF_THRESHOLD,
    SAMPLES_DIR,
    VIDEO_MAX_DURATION_SEC,
    VIDEO_MAX_WIDTH,
    VIDEO_SAMPLE_FPS,
)
from src.detector import VehicleDetector, load_image_bgr
from src.models_catalog import MODEL_PRESETS, VIDEO_MODE_DEFAULT
from src.video_replay import get_video_detector, process_recorded_video

DEMO_MODEL_KEY = VIDEO_MODE_DEFAULT

st.set_page_config(page_title="ParkSight", page_icon="🅿️", layout="wide")

st.title("ParkSight")


@st.cache_resource
def get_demo_detector() -> VehicleDetector:
    preset = MODEL_PRESETS[DEMO_MODEL_KEY]
    return VehicleDetector(
        model_path=DEMO_MODEL_KEY,
        conf=DEFAULT_CONF,
        iou=DEFAULT_IOU,
        low_conf_threshold=LOW_CONF_THRESHOLD,
        use_tiling=preset["use_tiling_default"],
    )


@st.cache_resource
def get_demo_video_detector():
    preset = MODEL_PRESETS[DEMO_MODEL_KEY]
    return get_video_detector(
        DEMO_MODEL_KEY,
        DEFAULT_CONF,
        DEFAULT_IOU,
        LOW_CONF_THRESHOLD,
        preset["use_tiling_default"],
    )


tab_images, tab_video = st.tabs(["Images", "Video replay"])

with tab_images:
    uploaded = st.file_uploader(
        "Upload one or more drone images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )

    if SAMPLES_DIR.is_dir():
        sample_paths = [
            sp
            for sp in sorted(SAMPLES_DIR.glob("*.*"))
            if sp.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        if sample_paths:
            st.markdown("**Sample images**")
            sample_cols = st.columns(min(4, len(sample_paths)))
            for i, sp in enumerate(sample_paths):
                with sample_cols[i % len(sample_cols)]:
                    st.image(str(sp), caption=sp.name, width="stretch")

    if not uploaded:
        st.info("Upload JPG/PNG images to analyze occupancy (vehicle count).")
    else:
        detector = get_demo_detector()

        for file in uploaded:
            st.divider()
            st.subheader(file.name)
            try:
                raw = file.read()
                bgr = load_image_bgr(raw)
            except ValueError as e:
                st.error(str(e))
                continue

            with st.spinner("Running detection…"):
                result = detector.detect(bgr)

            col1, col2 = st.columns([1, 1])
            with col1:
                st.metric("Vehicle count", result.vehicle_count)
                if result.image_flagged:
                    st.warning(result.summary)
                else:
                    st.success(result.summary)

            with col2:
                rgb = cv2.cvtColor(result.annotated_bgr, cv2.COLOR_BGR2RGB)
                st.image(Image.fromarray(rgb), caption="Annotated detections", width="stretch")

with tab_video:
    video_upload = st.file_uploader(
        "Upload a recorded parking clip (MP4, MOV, WebM)",
        type=["mp4", "mov", "webm", "mkv"],
        key="video_uploader",
    )

    analyze_video = st.button("Analyze video", type="primary", key="analyze_video_btn")

    if analyze_video:
        if video_upload is None:
            st.warning("Upload a video file first.")
        else:
            suffix = Path(video_upload.name).suffix or ".mp4"
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp.write(video_upload.getvalue())
            tmp.close()
            video_source = Path(tmp.name)
            video_label = video_upload.name

            detector = get_demo_video_detector()
            progress = st.progress(0.0, text="Starting…")
            status = st.empty()

            def on_progress(frac: float, msg: str) -> None:
                progress.progress(min(1.0, frac), text=msg)
                status.caption(msg)

            replay = None
            try:
                with st.spinner("Processing sampled frames…"):
                    replay = process_recorded_video(
                        video_source,
                        detector,
                        max_duration_sec=VIDEO_MAX_DURATION_SEC,
                        target_sample_fps=VIDEO_SAMPLE_FPS,
                        max_width=VIDEO_MAX_WIDTH,
                        use_tracking=True,
                        progress_callback=on_progress,
                    )
            except ValueError as exc:
                st.error(str(exc))
            finally:
                video_source.unlink(missing_ok=True)

            progress.empty()
            status.empty()

            if replay is not None:
                st.session_state["video_replay"] = {
                    "label": video_label,
                    "result": replay,
                }

    replay_state = st.session_state.get("video_replay")
    if not replay_state:
        st.info("Upload a clip and click **Analyze video** to see counts over time.")
    else:
        replay = replay_state["result"]
        st.subheader(replay_state.get("label") or "Video analysis")

        if not replay.samples:
            st.warning("No frames were processed — check the file format or duration.")
        else:
            chart_df = pd.DataFrame(
                {
                    "vehicle_count": [s.vehicle_count for s in replay.samples],
                },
                index=[s.time_sec for s in replay.samples],
            )
            st.markdown("**Vehicle count over time**")
            st.line_chart(chart_df, height=280)

            sample_idx = st.slider(
                "Preview sampled frame",
                0,
                len(replay.samples) - 1,
                len(replay.samples) - 1,
                format="Sample %d",
            )
            sample = replay.samples[sample_idx]
            st.metric("Visible vehicles (this frame)", sample.vehicle_count)

            if sample.annotated_bgr is not None:
                st.image(
                    cv2.cvtColor(sample.annotated_bgr, cv2.COLOR_BGR2RGB),
                    caption="Green = confident; orange = low confidence. Labels show track IDs; "
                    "vehicles not yet matched across frames show confidence only.",
                    width="stretch",
                )
