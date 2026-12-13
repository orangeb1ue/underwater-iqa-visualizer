"""Exercise actual Qt widgets and the scoring thread without external data."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QSignalSpy
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

from uibench.charts import relative_scores
from uibench.demo import PHOTO, demo_images
from uibench.metrics import BASE, EXTRA, basic_scores
from uibench_visualizer import MainWindow


class MetricsTest(unittest.TestCase):
    def test_demo_uses_bundled_photo(self):
        images = demo_images()
        with Image.open(PHOTO) as source:
            original = np.array(source.convert("RGB"))
        np.testing.assert_array_equal(images["Original"], original)
        self.assertEqual(len(images), 4)
        for name, rgb in images.items():
            self.assertEqual(rgb.shape, original.shape)
            if name != "Original":
                self.assertFalse(np.array_equal(rgb, original))

    def test_relative_scores(self):
        scores = {"a": (1, 4, 10), "b": (1, 2, 7)}
        np.testing.assert_allclose(
            relative_scores(("UCIQE", "UIQM", "NIQE"), scores),
            [[0.5, 1, 0], [0.5, 0, 1]],
        )

    def test_minimum_block(self):
        with self.assertRaises(ValueError):
            basic_scores(np.zeros((9, 10, 3), dtype=np.uint8))


class ViewerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = MainWindow()
        self.window.show()
        self.addCleanup(self.window.close)
        handler = patch.object(QMessageBox, "warning")
        self.warning = handler.start()
        self.addCleanup(handler.stop)

    def finish(self):
        window = self.window
        self.assertFalse(window.add_button.isEnabled())
        spy = QSignalSpy(window.worker.finished)
        if not spy and window.worker.isRunning():
            self.assertTrue(spy.wait(120000))
        self.app.processEvents()
        self.assertIsNone(window.worker)
        self.assertTrue(window.evaluate.isEnabled())
        for i in range(window.tabs.count()):
            if window.tabs.isTabEnabled(i):
                window.tabs.setCurrentIndex(i)
                self.app.processEvents()
                self.assertFalse(window.grab().isNull())

    def test_demo_and_repeat(self):
        w = self.window
        w.demo_button.click()
        self.finish()
        self.warning.assert_not_called()
        self.assertEqual(w.table.rowCount(), 4)
        self.assertEqual(w.table.columnCount(), 3)
        self.assertTrue(np.isfinite(list(w.scores.values())).all())
        self.assertEqual(len(w.bars.figure.axes), 2)
        self.assertFalse(w.tabs.isTabEnabled(3))
        w.delta.click()
        self.assertEqual(w.table.item(0, 1).text(), "+0.0000")
        w.selection.item(0).setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(w.table.rowCount(), 0)
        self.assertFalse(w.bars.figure.axes)
        w.evaluate.click()
        self.finish()
        self.assertFalse(w.delta.isEnabled())
        self.assertEqual(w.table.rowCount(), 3)

    def test_file_selection_and_invalid_inputs(self):
        w = self.window
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = [
                root / name for name in ("source.png", "variant.png", "size.png", "broken.png")
            ]
            for i, rgb in enumerate(list(demo_images().values())[:3]):
                Image.fromarray(rgb[: 50 + i // 2, :60]).save(files[i])
            files[3].write_bytes(b"invalid")
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(files[0]), "")):
                w.open_button.click()
            with patch.object(
                QFileDialog, "getOpenFileNames", return_value=(list(map(str, files[1:])), "")
            ):
                w.add_button.click()
            self.warning.assert_called_once()
            self.assertEqual(list(w.images), ["Original", "variant"])
            self.warning.reset_mock()
            w.evaluate.click()
            self.finish()
            self.warning.assert_not_called()
            self.assertEqual(len(w.scores), 2)
            self.assertNotIn(directory, w.status.text())

    def test_unavailable_optional_stack(self):
        w = self.window
        w.set_images({"Original": demo_images()["Original"][:50, :50]})
        w.extra.click()
        with patch("uibench.backend.ExtraMetrics", side_effect=ImportError):
            w.evaluate.click()
            self.finish()
        self.warning.assert_called_once()
        self.assertEqual(w.metrics, BASE)
        self.assertEqual(len(w.scores), 1)

    def test_failed_image_keeps_valid_rows(self):
        w = self.window
        rgb = demo_images()["Original"][:50, :50]
        w.set_images({"Original": rgb, "Blank": np.zeros_like(rgb)})
        w.evaluate.click()
        self.finish()
        self.warning.assert_called_once()
        self.assertEqual(list(w.scores), ["Original"])

    @unittest.skipUnless(os.environ.get("IQA_TEST_EXTRA") == "1", "requires optional models")
    def test_optional_metrics(self):
        w = self.window
        w.extra.click()
        w.demo_button.click()
        self.finish()
        self.warning.assert_not_called()
        self.assertEqual(w.metrics, BASE + EXTRA)
        self.assertEqual(np.shape(list(w.scores.values())), (4, 5))
        self.assertTrue(np.isfinite(list(w.scores.values())).all())
        self.assertEqual(len(w.radar.figure.axes[0].lines), 4)
        self.assertEqual(len(w.bars.figure.axes), 5)


if __name__ == "__main__":
    unittest.main()
