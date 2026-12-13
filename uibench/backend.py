"""Background scoring for already-rendered RGB images."""

import cv2
from PyQt6.QtCore import QThread, pyqtSignal

from .metrics import BASE, EXTRA, ExtraMetrics, basic_scores


class EvalWorker(QThread):
    progress = pyqtSignal(int, str)
    completed = pyqtSignal(tuple, dict, list)

    def __init__(self, images, include_extra):
        super().__init__()
        self.images = images
        self.include_extra = include_extra

    def run(self):
        scores, warnings = {}, []
        for index, (name, rgb) in enumerate(self.images.items()):
            if self.isInterruptionRequested():
                return
            self.progress.emit(index * 100 // len(self.images), f"Scoring {name}…")
            try:
                scores[name] = basic_scores(rgb)
            except (ValueError, ArithmeticError, RuntimeError, cv2.error) as exc:
                warnings.append(f"{name} skipped ({type(exc).__name__}). Check image content.")
        metrics = BASE
        if self.include_extra and scores:
            self.progress.emit(0, "Loading optional metrics…")
            try:
                models = ExtraMetrics()
                extended = {}
                for index, (name, values) in enumerate(scores.items()):
                    if self.isInterruptionRequested():
                        return
                    self.progress.emit(index * 100 // len(scores), f"Extra metrics · {name}")
                    extended[name] = values + models(self.images[name])
                # Only compare columns computed for the entire selection.
                scores, metrics = extended, BASE + EXTRA
            except Exception as exc:  # noqa: BLE001 - isolate third-party model failures
                warnings.append(
                    f"Optional metrics unavailable ({type(exc).__name__}). "
                    "Check requirements-extra.txt, model downloads and image size. "
                    "Showing UCIQE and UIQM only."
                )
        self.completed.emit(metrics, scores, warnings)
