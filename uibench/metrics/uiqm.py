"""UIQM from the ddz16 baseline (see LICENSE).

Upstream attribution: https://github.com/Owen718/Image-quality-measure-method/blob/main/uqim_utils.py
Preserve its trimming indices, channel weights and block normalization.
"""

import math

import numpy as np
from scipy import ndimage


def _uiconm(x, window_size):
    """
    Underwater image contrast measure
    https://github.com/tkrahn108/UIQM/blob/master/src/uiconm.cpp
    https://ieeexplore.ieee.org/abstract/document/5609219
    """
    # Preserve the original weight even for partial blocks at the edges.
    k1 = x.shape[1] / window_size
    k2 = x.shape[0] / window_size
    # weight
    w = -1.0 / (k1 * k2)
    blocksize_x = window_size
    blocksize_y = window_size
    # Only complete blocks enter the loops below.
    x = x[0 : int(blocksize_y * k2), 0 : int(blocksize_x * k1)]
    # entropy scale - higher helps with randomness
    alpha = 1
    val = 0
    k1 = int(k1)
    k2 = int(k2)
    for l in range(k1):
        for k in range(k2):
            block = x[
                k * window_size : window_size * (k + 1), l * window_size : window_size * (l + 1), :
            ]
            max_ = np.max(block)
            min_ = np.min(block)
            top = max_ - min_
            bot = max_ + min_
            if math.isnan(top) or math.isnan(bot) or bot == 0.0 or top == 0.0:
                val += 0.0
            else:
                val += alpha * math.pow((top / bot), alpha) * math.log(top / bot)
    return w * val


def mu_a(x, alpha_L=0.1, alpha_R=0.1):
    """
    Calculate the asymmetric alpha-trimmed mean.
    """
    # sort pixels by intensity - for clipping
    x = sorted(x)
    # get number of pixels
    K = len(x)
    # calculate T alpha L and T alpha R
    T_a_L = math.ceil(alpha_L * K)
    T_a_R = math.floor(alpha_R * K)
    # calculate mu_alpha weight
    weight = 1 / (K - T_a_L - T_a_R)
    # loop through flattened image starting at T_a_L+1 and ending at K-T_a_R
    s = int(T_a_L + 1)
    e = int(K - T_a_R)
    val = sum(x[s:e])
    val = weight * val
    return val


def s_a(x, mu):
    val = 0
    for pixel in x:
        val += math.pow((pixel - mu), 2)
    return val / len(x)


def _uicm(x):
    R = x[:, :, 0].flatten()
    G = x[:, :, 1].flatten()
    B = x[:, :, 2].flatten()
    RG = R - G
    YB = ((R + G) / 2) - B
    mu_a_RG = mu_a(RG)
    mu_a_YB = mu_a(YB)
    s_a_RG = s_a(RG, mu_a_RG)
    s_a_YB = s_a(YB, mu_a_YB)
    l = math.sqrt(math.pow(mu_a_RG, 2) + math.pow(mu_a_YB, 2))
    r = math.sqrt(s_a_RG + s_a_YB)
    return (-0.0268 * l) + (0.1586 * r)


def sobel(x):
    dx = ndimage.sobel(x, 0)
    dy = ndimage.sobel(x, 1)
    mag = np.hypot(dx, dy)
    mag *= 255.0 / np.max(mag)
    return mag


def _uism(x):
    """
    Underwater Image Sharpness Measure
    """
    # get image channels
    R = x[:, :, 0]
    G = x[:, :, 1]
    B = x[:, :, 2]
    # first apply Sobel edge detector to each RGB component
    Rs = sobel(R)
    Gs = sobel(G)
    Bs = sobel(B)
    # multiply the edges detected for each channel by the channel itself
    R_edge_map = np.multiply(Rs, R)
    G_edge_map = np.multiply(Gs, G)
    B_edge_map = np.multiply(Bs, B)
    # get eme for each channel
    r_eme = eme1(R_edge_map, 10)
    g_eme = eme1(G_edge_map, 10)
    b_eme = eme1(B_edge_map, 10)
    # coefficients
    lambda_r = 0.299
    lambda_g = 0.587
    lambda_b = 0.144
    return (lambda_r * r_eme) + (lambda_g * g_eme) + (lambda_b * b_eme)


def eme1(x, window_size):
    """
    Enhancement measure estimation
    x.shape[0] = height
    x.shape[1] = width
    """
    # Normalize using the full image area.
    k1 = x.shape[1] / window_size
    k2 = x.shape[0] / window_size
    # weight
    w = 2.0 / (k1 * k2)
    blocksize_x = window_size
    blocksize_y = window_size
    # Use complete blocks as in the original implementation.
    x = x[0 : int(blocksize_y * k2), 0 : int(blocksize_x * k1)]
    val = 0
    k1 = int(k1)
    k2 = int(k2)
    for l in range(k1):
        for k in range(k2):
            block = x[
                k * window_size : window_size * (k + 1), l * window_size : window_size * (l + 1)
            ]
            max_ = np.max(block)
            min_ = np.min(block)
            # bound checks, can't do log(0)
            if min_ == 0.0 or max_ == 0.0:
                val += 0
            else:
                val += math.log(max_ / min_)
    return w * val


def getUIQM1(x):
    x = np.asarray(x).astype(np.float32)

    c1 = 0.0282
    c2 = 0.2953
    c3 = 3.5753
    uicm = _uicm(x)
    uism = _uism(x)
    uiconm = _uiconm(x, 10)
    uiqm = (c1 * uicm) + (c2 * uism) + (c3 * uiconm)
    return uiqm
