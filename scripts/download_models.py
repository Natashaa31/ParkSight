#!/usr/bin/env python3
"""Pre-download optional model weights (Geo-trax aerial detector)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models_catalog import ensure_geotrax_weights


def main():
    path = ensure_geotrax_weights()
    print("Aerial model ready at:", path)


if __name__ == "__main__":
    main()
