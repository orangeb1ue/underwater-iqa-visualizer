"""Yang & Sowmya, Eq. 14. Numerical conventions are in docs/metrics.md."""

import numpy as np
from skimage.color import rgb2lab


def lab_components(lab):
    """Return population chroma SD, lightness tail gap and mean C*/L*."""
    lightness, a, b = np.moveaxis(lab, -1, 0)
    chroma = np.hypot(a, b)
    saturation = np.divide(chroma, lightness, out=np.zeros_like(chroma), where=lightness > 0)

    # Compare means of the two tails, not indices in an auto-ranged histogram.
    n = max(1, round(lightness.size * 0.01))
    levels = np.partition(lightness.ravel(), [n - 1, lightness.size - n])
    gap = levels[-n:].mean() - levels[:n].mean()
    return chroma.std(ddof=0), gap, saturation.mean()


def compute_uciqe(img_rgb):
    """Score uint8 sRGB in native CIELAB units (D65, 2° observer)."""
    lab = rgb2lab(img_rgb, illuminant="D65", observer="2")
    # Rounded conversion matrices leave tiny residual chroma on the neutral axis.
    neutral = (img_rgb[..., 0] == img_rgb[..., 1]) & (img_rgb[..., 1] == img_rgb[..., 2])
    lab[neutral, 1:] = 0
    spread, contrast, saturation = lab_components(lab)
    return float(0.4680 * spread + 0.2745 * contrast + 0.2576 * saturation)
