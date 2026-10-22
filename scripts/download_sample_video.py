#!/usr/bin/env python3
"""Download a Pexels-licensed parking-lot demo clip (optional; ~111 MB full file)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "samples" / "video"
PEXELS_VIDEO_ID = 3848792
FILENAME = "pexels_3848792_parking_aerial.mp4"
URL = f"https://www.pexels.com/download/video/{PEXELS_VIDEO_ID}/"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = OUT_DIR / FILENAME
    if dest.is_file():
        print("Already present:", dest)
        return

    try:
        import urllib.request

        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        print("Downloading", URL, "→", dest)
        with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
            f.write(resp.read())
        print("Saved", dest.stat().st_size // (1024 * 1024), "MB")
    except Exception as e:
        print("Download failed:", e)
        print("Upload any parking MP4 in the app Video Replay tab instead.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
