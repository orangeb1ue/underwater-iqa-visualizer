"""Array-based UCIQE using OpenCV's 8-bit Lab encoding."""

import cv2
import numpy as np


def compute_uciqe(img_rgb):
    """Score a uint8 RGB image at its input resolution."""
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    img_lum = img_lab[..., 0] / 255.0
    img_a = img_lab[..., 1] / 255.0
    img_b = img_lab[..., 2] / 255.0

    img_chr = np.sqrt(np.square(img_a) + np.square(img_b))  # Chroma
    img_sat = img_chr / np.sqrt(np.square(img_chr) + np.square(img_lum))  # Saturation
    aver_sat = np.mean(img_sat)  # Average saturation
    aver_chr = np.mean(img_chr)  # Average chroma
    var_chr = np.sqrt(np.mean(abs(1 - np.square(aver_chr / img_chr))))  # Variance of chroma

    # Luminance contrast between the 1st and 99th percentiles.
    hist, _ = np.histogram(img_lum, 256)
    cdf = np.cumsum(hist) / np.sum(hist)
    ilow = np.where(cdf > 0.0100)
    ihigh = np.where(cdf >= 0.9900)
    tol = [(ilow[0][0] - 1) / 255.0, (ihigh[0][0] - 1) / 255.0]
    con_lum = tol[1] - tol[0]

    uciqe = 0.4680 * var_chr + 0.2745 * con_lum + 0.2576 * aver_sat
    return uciqe
