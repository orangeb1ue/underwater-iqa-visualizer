"""Independent scalar checks for the conventions in docs/metrics.md."""

import math
import statistics
import unittest

import numpy as np
from scipy.ndimage import sobel as derivative
from skimage.color import rgb2lab

from uibench.demo import demo_images
from uibench.metrics import basic_scores
from uibench.metrics.uciqe import compute_uciqe, lab_components
from uibench.metrics.uiqm import (
    _eme,
    _logamee,
    _uicm,
    mu_a,
    uiqm_components,
)


def scalar_uiqm(rgb):
    """Loop over pixels and blocks without the production reduction or PLIP helpers."""
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    n = r.size
    opponents = (r - g, (r + g) / 2 - b)
    trimmed = [sorted(x.ravel())[math.ceil(n / 10) : n - math.floor(n / 10)] for x in opponents]
    color = -0.0268 * math.hypot(*map(statistics.mean, trimmed))
    color += 0.1586 * math.hypot(*map(statistics.pstdev, trimmed))

    def extrema(channel):
        for y in range(0, channel.shape[0], 8):
            for x in range(0, channel.shape[1], 8):
                block = channel[y : y + 8, x : x + 8]
                yield float(block.min()), float(block.max())

    sharpness = 0
    for weight, ch in zip((0.299, 0.587, 0.114), (r, g, b)):
        # skimage's normalized 2-D Sobel is the RMS of the two directional filters.
        edge = np.rint(
            ch * np.hypot(derivative(ch, 0), derivative(ch, 1)) / (255 * 4 * math.sqrt(2))
        )
        terms = [math.log(max(hi, 1) / max(lo, 1)) for lo, hi in extrema(edge)]
        sharpness += weight * 2 * statistics.mean(terms)

    gray = (0.2125 * r + 0.7154 * g + 0.0721 * b) / 255
    terms = []
    for lo, hi in extrema(gray):
        if hi == lo:
            terms.append(0.0)
        else:
            m = (hi - lo) / (1 - lo / 1026) / (hi + lo - hi * lo / 1026)
            terms.append(m * math.log(m))
    contrast = 1026 * (1 - (1 - sum(terms) / 1026) ** (1 / len(terms)))
    return color, sharpness, contrast


class UIQMTest(unittest.TestCase):
    def test_trimming(self):
        self.assertEqual(mu_a([1] * 100), 1.0)
        self.assertEqual(mu_a(range(10)), 4.5)
        self.assertEqual(mu_a(range(11)), 5.5)  # drop two low values, one high
        self.assertEqual(mu_a([9, 2, 4, 1], 0, 0), 4.0)
        with self.assertRaises(ValueError):
            mu_a([1, 2], 0.5, 0.5)

    def test_signed_channels_and_trimmed_variance(self):
        blue = np.full((10, 10, 3), [0, 0, 255], dtype=np.uint8)
        self.assertAlmostEqual(_uicm(blue), -0.0268 * 255)
        blue[0] = [255, 255, 0]
        self.assertAlmostEqual(_uicm(blue), -0.0268 * 255)
        blue[:5] = [255, 255, 0]
        self.assertAlmostEqual(_uicm(blue), 0.1586 * 255)

    def test_partial_blocks(self):
        # One full block with a 4:1 ratio and one constant partial block.
        edge = np.ones((8, 9))
        edge[2, 2] = 4
        self.assertAlmostEqual(_eme(edge), math.log(4))
        self.assertEqual(_eme(np.zeros((8, 8))), 0)

    def test_signed_plip_and_black_limit(self):
        self.assertEqual(_logamee(np.zeros((8, 8))), 0)
        ramp = np.tile([0.25, 0.75], (8, 4))
        ratio = (0.5 / (1 - 0.25 / 1026)) / (1 - 0.25 * 0.75 / 1026)
        self.assertAlmostEqual(_logamee(ramp), ratio * math.log(ratio), places=12)

    def test_independent_block_oracle(self):
        rng = np.random.default_rng(3)
        for shape in [(8, 8, 3), (17, 23, 3), (20, 30, 3)]:
            with self.subTest(shape=shape):
                rgb = rng.integers(0, 256, shape, dtype=np.uint8)
                expected = scalar_uiqm(rgb)
                np.testing.assert_allclose(uiqm_components(rgb), expected, rtol=0, atol=1e-10)
                self.assertAlmostEqual(
                    basic_scores(rgb)[1], np.dot(expected, [0.0282, 0.2953, 3.5753])
                )


class UCIQETest(unittest.TestCase):
    def test_scalar_reference(self):
        # Independently sort all values and accumulate each chroma and saturation.
        rng = np.random.default_rng(27)
        for shape in [(8, 8, 3), (18, 25, 3), (35, 32, 3)]:
            rgb = rng.integers(0, 256, shape, dtype=np.uint8)
            light, chroma, sat = [], [], []
            for pixel, (lstar, a, b) in zip(rgb.reshape(-1, 3), rgb2lab(rgb).reshape(-1, 3)):
                c = 0.0 if len(set(pixel)) == 1 else math.hypot(a, b)
                light.append(lstar)
                chroma.append(c)
                sat.append(c / lstar if lstar else 0.0)
            light.sort()
            n = max(1, round(len(light) / 100))
            gap = statistics.mean(light[-n:]) - statistics.mean(light[:n])
            expected = (
                0.468 * statistics.pstdev(chroma) + 0.2745 * gap + 0.2576 * statistics.mean(sat)
            )
            self.assertAlmostEqual(compute_uciqe(rgb), expected, places=10)

    def test_known_lab_components(self):
        lab = np.array([[[0.0, 0.0, 0.0], [10.0, -3.0, 4.0], [20.0, 6.0, -8.0]]])
        np.testing.assert_allclose(lab_components(lab), [math.sqrt(50 / 3), 20, 1 / 3])

    def test_tail_means_not_percentile_bins(self):
        lab = np.zeros((10, 20, 3))
        lab[..., 0] = 50
        lab[0, :4, 0] = [0, 10, 70, 100]
        self.assertEqual(lab_components(lab)[1], 80.0)

    def test_black_white(self):
        rgb = np.zeros((10, 10, 3), dtype=np.uint8)
        rgb[5:] = 255
        self.assertAlmostEqual(compute_uciqe(rgb), 0.2745 * 100, places=9)
        for level in (0, 1, 128, 255):
            self.assertEqual(basic_scores(np.full_like(rgb, level)), (0.0, 0.0))

    def test_srgb_red(self):
        # D65 red is approximately Lab (53.24, 80.09, 67.20).
        red = np.full((8, 8, 3), [255, 0, 0], dtype=np.uint8)
        expected = 0.2576 * math.hypot(80.09, 67.20) / 53.24
        self.assertAlmostEqual(compute_uciqe(red), expected, delta=0.0002)

    def test_color_patches(self):
        # Approximate D65 primary coordinates rounded to 0.01 Lab units.
        rgb = np.tile(np.eye(3, dtype=np.uint8) * 255, (10, 10, 1))
        lab = [(53.24, 80.09, 67.20), (87.73, -86.18, 83.18), (32.30, 79.19, -107.86)]
        c = [math.hypot(a, b) for _, a, b in lab]
        score = 0.4680 * statistics.pstdev(c) + 0.2745 * (87.73 - 32.30)
        score += 0.2576 * statistics.mean(v / p[0] for v, p in zip(c, lab))
        self.assertAlmostEqual(compute_uciqe(rgb), score, delta=0.01)

    def test_demo_regression(self):
        # A regression sentinel only. The analytic checks establish the conventions.
        original = demo_images()["Original"]
        np.testing.assert_allclose(basic_scores(original), [26.04990566, 0.56624049], atol=1e-6)

    def test_input_contract(self):
        for invalid in (np.ones((16, 16, 3)), np.zeros((10, 10), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                basic_scores(invalid)
