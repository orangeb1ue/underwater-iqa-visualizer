"""No-reference scores for full-resolution RGB inputs."""

import math

import numpy as np

from .uciqe import compute_uciqe
from .uiqm import getUIQM1

BASE = ("UCIQE", "UIQM")
EXTRA = ("NIQE", "MUSIQ", "URanker")


def basic_scores(rgb):
    if min(rgb.shape[:2]) < 10:
        raise ValueError("UIQM requires at least one 10 × 10 block.")
    with np.errstate(divide="raise", invalid="raise"):
        values = (float(compute_uciqe(rgb)), float(getUIQM1(rgb)))
    if not all(map(math.isfinite, values)):
        raise ValueError("The image produced a non-finite score.")
    return values


class ExtraMetrics:
    """Import the optional stack only on request. Reuse models within a run."""

    def __init__(self):
        import pyiqa
        import torch

        self.torch = torch
        self.models = [
            pyiqa.create_metric(name.lower(), device=torch.device("cpu")) for name in EXTRA
        ]

    def __call__(self, rgb):
        tensor = self.torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255
        with self.torch.no_grad():
            values = tuple(metric(tensor).item() for metric in self.models)
        if not all(map(math.isfinite, values)):
            raise ValueError("Non-finite optional score.")
        return values
