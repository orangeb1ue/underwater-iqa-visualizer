"""Compare a public-domain reef photograph with three simple adjustments."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

PHOTO = Path(__file__).resolve().parents[1] / "docs" / "images" / "reef.png"


def demo_images():
    with Image.open(PHOTO) as source:
        return variants(source.convert("RGB"))


def variants(original):
    """Apply each adjustment independently to the same RGB photograph."""
    return {
        "Original": np.array(original),
        "Contrast ×1.35": np.array(ImageEnhance.Contrast(original).enhance(1.35)),
        "Auto levels": np.array(ImageOps.autocontrast(original, cutoff=1)),
        "Unsharp mask": np.array(
            original.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
        ),
    }
