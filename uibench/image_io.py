"""Input adapters. The first image is the baseline, never a ground truth."""

from pathlib import Path

import numpy as np
from PIL import Image


def read_rgb(path):
    with Image.open(path) as source:
        return np.array(source.convert("RGB"))


def result_label(path, existing):
    """Disambiguate matching names without displaying any directory names."""
    stem = Path(path).stem
    name = stem
    index = 2
    while name in existing:
        name = f"{stem} ({index})"
        index += 1
    return name
