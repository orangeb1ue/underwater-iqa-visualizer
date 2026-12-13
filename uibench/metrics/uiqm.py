"""Panetta et al., Section III. See docs/metrics.md for implementation choices."""

import math

import numpy as np
from skimage.color import rgb2gray
from skimage.filters import sobel

BLOCK = 8
PLIP = 1026.0


def _trimmed(values, left, right):
    """Translate the one-based inclusive sum in Eq. 3 into a Python slice."""
    if not (0 <= left < 1 and 0 <= right < 1):
        raise ValueError("Trim fractions must be in [0, 1).")
    ordered = np.sort(np.asarray(values, dtype=np.float64), axis=None)
    start = math.ceil(left * ordered.size)
    stop = ordered.size - math.floor(right * ordered.size)
    if start >= stop:
        raise ValueError("Trimming removed every sample.")
    return ordered[start:stop]


def mu_a(x, alpha_L=0.1, alpha_R=0.1):
    """Public helper retained for comparison with the original baseline."""
    return float(_trimmed(x, alpha_L, alpha_R).mean())


def _uicm(rgb):
    # Convert before adding or subtracting channels to avoid uint8 wraparound.
    r, g, b = np.moveaxis(rgb.astype(np.float64), -1, 0)
    rg = _trimmed(r - g, 0.1, 0.1)
    yb = _trimmed((r + g) / 2 - b, 0.1, 0.1)
    bias = np.hypot(rg.mean(), yb.mean())
    spread = np.sqrt(rg.var() + yb.var())
    return -0.0268 * bias + 0.1586 * spread


def _extrema(channel, size=BLOCK):
    """Count the last partial row and column of blocks exactly once."""
    rows = np.arange(0, channel.shape[0], size)
    cols = np.arange(0, channel.shape[1], size)

    def reduce(op):
        return op.reduceat(op.reduceat(channel, rows, axis=0), cols, axis=1)

    return reduce(np.minimum), reduce(np.maximum)


def _eme(edge):
    low, high = _extrema(edge)
    # Maps are rounded to integer intensities. A zero extremum gets a unit floor.
    return 2 * np.log(np.maximum(high, 1) / np.maximum(low, 1)).mean()


def _uism(rgb):
    scores = []
    for channel in np.moveaxis(rgb, -1, 0):
        magnitude = sobel(channel, mode="reflect")
        scores.append(_eme(np.rint(magnitude * channel)))
    return np.dot([0.299, 0.587, 0.114], scores)


def _logamee(intensity):
    """Logarithmic AMEE on intensity, using the signed PLIP convention."""
    low, high = _extrema(intensity)
    difference = PLIP * (high - low) / (PLIP - low)
    total = high + low - high * low / PLIP
    ratio = np.divide(difference, total, out=np.zeros_like(total), where=total > 0)
    positive = ratio[ratio > 0]
    entropy = (positive * np.log(positive)).sum()
    # PLIP scalar product with 1 / number of blocks. Limit of m log m at 0 is 0.
    return -PLIP * np.expm1(np.log1p(-entropy / PLIP) / ratio.size)


def uiqm_components(rgb):
    """Return UICM, UISM and UIConM in that order."""
    if min(rgb.shape[:2]) < BLOCK:
        raise ValueError(f"UIQM requires at least one {BLOCK} × {BLOCK} block.")
    return _uicm(rgb), _uism(rgb), _logamee(rgb2gray(rgb))


def getUIQM1(x):
    """Score a uint8 RGB image using the general-purpose coefficient set."""
    color, sharpness, contrast = uiqm_components(x)
    return float(0.0282 * color + 0.2953 * sharpness + 3.5753 * contrast)
