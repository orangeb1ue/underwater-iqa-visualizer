"""Run the desktop viewer with local images or an in-memory example."""

import argparse
import sys
from pathlib import Path

from PIL.Image import DecompressionBombError as ImageError
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

# isort: split
# Import Qt first so Matplotlib uses the same binding on mixed Qt installations.
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from uibench.backend import EvalWorker
from uibench.charts import draw_bars, draw_radar
from uibench.demo import demo_images
from uibench.image_io import read_rgb, result_label
from uibench.metrics import BASE

FORMATS = "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp)"
CENTER = Qt.AlignmentFlag.AlignCenter
CHECKED = Qt.CheckState.Checked


def label(text, role="note"):
    widget = QLabel()
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setText(text)
    widget.setObjectName(role)
    widget.setWordWrap(True)
    return widget


class Preview(QLabel):
    """Keep the source image intact as the comparison grid changes size."""

    def __init__(self, rgb):
        super().__init__()
        h, w = rgb.shape[:2]
        image = QImage(rgb.tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self.source = QPixmap.fromImage(image)
        self.setAlignment(CENTER)
        self.setMinimumSize(240, 150)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

    def resizeEvent(self, event):
        self.setPixmap(
            self.source.scaled(
                event.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        super().resizeEvent(event)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Underwater IQA Visualizer")
        self.resize(1220, 780)
        self.images = {}
        self.scores = {}
        self.metrics = BASE
        self.worker = None
        self.closing = False

        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(18)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(269)
        panel = QVBoxLayout(sidebar)
        panel.setContentsMargins(18, 21, 18, 19)
        panel.setSpacing(10)
        panel.addWidget(label("Underwater IQA", "title"))
        panel.addWidget(label("No-reference image comparison"))
        panel.addSpacing(12)
        panel.addWidget(label("INPUTS", "section"))
        self.open_button = QPushButton("Open original…")
        self.open_button.clicked.connect(self.open_original)
        panel.addWidget(self.open_button)
        self.add_button = QPushButton("Add result images…")
        self.add_button.clicked.connect(self.add_results)
        self.add_button.setEnabled(False)
        panel.addWidget(self.add_button)
        self.demo_button = QPushButton("Load reef photo demo")
        self.demo_button.clicked.connect(self.load_demo)
        panel.addWidget(self.demo_button)
        panel.addSpacing(12)
        self.summary = label("NO IMAGES", "section")
        panel.addWidget(self.summary)
        self.selection = QListWidget()
        self.selection.itemChanged.connect(self.refresh)
        panel.addWidget(self.selection, 1)
        panel.addWidget(label("METRICS", "section"))
        panel.addWidget(label("UCIQE and UIQM", "caption"))
        self.extra = QCheckBox("NIQE, MUSIQ and URanker")
        self.extra.toggled.connect(self.refresh)
        panel.addWidget(self.extra)
        panel.addWidget(
            label("Optional metrics require pyiqa and may download weights on first use.")
        )
        panel.addSpacing(8)
        self.evaluate = QPushButton("Evaluate selection")
        self.evaluate.setObjectName("primary")
        self.evaluate.clicked.connect(self.run_eval)
        panel.addWidget(self.evaluate)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        panel.addWidget(self.progress)
        self.status = label("")
        panel.addWidget(self.status)
        layout.addWidget(sidebar)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        gallery = QWidget()
        gallery.setObjectName("gallery")
        scroll.setWidget(gallery)
        self.grid = QGridLayout(gallery)
        self.grid.setContentsMargins(0, 12, 0, 0)
        self.grid.setSpacing(12)
        self.tabs.addTab(scroll, "Comparison")
        self.table = QTableWidget()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(42)
        self.delta = QCheckBox("Show differences from Original")
        self.delta.toggled.connect(self.render_table)
        page = QWidget()
        box = QVBoxLayout(page)
        box.addWidget(self.delta)
        box.addWidget(self.table)
        box.addWidget(
            label("Highlighted values are best in this selection. Arrows show preferred direction.")
        )
        self.tabs.addTab(page, "Scores")
        self.bars = self.plot_tab(
            "Bar charts", "Raw scores by metric. Each panel has its own scale."
        )
        self.radar = self.plot_tab(
            "Radar", "Relative to this selection only. NIQE is reversed. Equal values map to 0.5."
        )
        self.tabs.setTabToolTip(3, "Requires the optional metrics.")
        layout.addWidget(self.tabs, 1)
        self.refresh()

    def plot_tab(self, title, note):
        page = QWidget()
        box = QVBoxLayout(page)
        canvas = FigureCanvasQTAgg(Figure(figsize=(7, 5)))
        canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        box.addWidget(canvas)
        box.addWidget(label(note))
        self.tabs.addTab(page, title)
        return canvas

    def open_original(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open original", "", FORMATS)
        if path:
            try:
                image = read_rgb(path)
            except (OSError, ValueError, ImageError):
                QMessageBox.warning(self, "Cannot open image", "Choose a readable RGB image.")
                return
            self.set_images({"Original": image})

    def add_results(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Add result images", "", FORMATS)
        if not paths:
            return
        images = self.images.copy()
        for path in paths:
            try:
                image = read_rgb(path)
            except (OSError, ValueError, ImageError):
                continue
            if image.shape == images["Original"].shape:
                images[result_label(path, images)] = image
        skipped = len(paths) - (len(images) - len(self.images))
        if len(images) > len(self.images):
            self.set_images(images)
        if skipped:
            QMessageBox.warning(
                self,
                "Images skipped",
                f"Skipped {skipped} file(s). Check format and original dimensions.",
            )

    def load_demo(self):
        self.set_images(demo_images(), demo=True)
        self.run_eval()

    def set_images(self, images, demo=False):
        self.images = images
        h, w = images["Original"].shape[:2]
        self.summary.setText(f"{'DEMO' if demo else 'IMAGES'}   /   {w} × {h} PX")
        self.selection.blockSignals(True)
        self.selection.clear()
        for name in images:
            item = QListWidgetItem(name)
            item.setCheckState(CHECKED)
            self.selection.addItem(item)
        self.selection.blockSignals(False)
        self.add_button.setEnabled(True)
        self.refresh()

    def selected(self):
        items = (self.selection.item(i) for i in range(self.selection.count()))
        return {
            item.text(): self.images[item.text()] for item in items if item.checkState() == CHECKED
        }

    def refresh(self):
        self.delta.setChecked(False)
        self.scores = {}
        self.metrics = BASE
        self.progress.setValue(0)
        self.tabs.setCurrentIndex(0)
        for index in (1, 2, 3):
            self.tabs.setTabEnabled(index, False)
        self.table.clear()
        self.table.setRowCount(0)
        self.bars.figure.clear()
        self.radar.figure.clear()
        self.evaluate.setEnabled(bool(self.selected()))
        self.status.setText("Ready to evaluate" if self.selected() else "Select an image to begin")
        self.render_gallery()

    def run_eval(self):
        if self.worker is not None or not self.selected():
            return
        self.refresh()
        self.set_busy(True)
        self.worker = EvalWorker(self.selected(), self.extra.isChecked())
        self.worker.progress.connect(self.on_progress)
        self.worker.completed.connect(self.on_result)
        self.worker.finished.connect(self.on_stopped)
        self.worker.start()

    def set_busy(self, busy):
        for widget in (
            self.open_button,
            self.add_button,
            self.demo_button,
            self.selection,
            self.evaluate,
            self.extra,
        ):
            widget.setEnabled(not busy)

    def on_progress(self, value, text):
        self.progress.setValue(value)
        self.status.setText(text)

    def on_result(self, metrics, scores, warnings):
        self.metrics, self.scores = metrics, scores
        self.progress.setValue(100)
        self.status.setText(f"{len(scores)} images scored · {len(metrics)} metrics")
        if scores:
            self.delta.setEnabled("Original" in scores)
            self.render_gallery()
            self.render_table()
            self.bars.figure.set_layout_engine("constrained")
            draw_bars(self.bars.figure, metrics, scores)
            draw_radar(self.radar.figure, metrics, scores)
            self.bars.draw_idle()
            self.radar.draw_idle()
            for index in (1, 2, 3):
                self.tabs.setTabEnabled(index, index != 3 or len(metrics) >= 3)
        if warnings and not self.closing:
            QMessageBox.warning(self, "Evaluation notes", "\n".join(warnings))

    def on_stopped(self):
        self.worker = None
        self.set_busy(False)
        if self.closing:
            self.close()

    def closeEvent(self, event):
        if self.worker is not None:
            self.closing = True
            self.worker.requestInterruption()
            self.status.setText("Closing after the current operation…")
            event.ignore()
        else:
            event.accept()

    def render_gallery(self):
        while self.grid.count():
            widget = self.grid.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        selected = self.selected()
        if not selected:
            help_text = label(
                "Open an original image and add matching results, or load the reef photo demo."
            )
            help_text.setAlignment(CENTER)
            self.grid.addWidget(help_text, 0, 0, 1, 2)
        for i, (name, rgb) in enumerate(selected.items()):
            card = QFrame()
            card.setObjectName("card")
            box = QVBoxLayout(card)
            box.setContentsMargins(13, 12, 13, 12)
            box.addWidget(label(name, "caption"))
            box.addWidget(Preview(rgb), 1)
            if name in self.scores:
                text = "    ".join(
                    f"{key}  {value:.3f}" for key, value in zip(self.metrics, self.scores[name])
                )
                box.addWidget(label(text))
            self.grid.addWidget(card, i // 2, i % 2, 1, 2 if len(selected) == 1 else 1)

    def render_table(self):
        if not self.scores:
            return
        self.table.setColumnCount(len(self.metrics) + 1)
        self.table.setRowCount(len(self.scores))
        names = [m + (" ↓" if m == "NIQE" else " ↑") for m in self.metrics]
        self.table.setHorizontalHeaderLabels(["Image"] + names)
        best = [
            (min if m == "NIQE" else max)(v[i] for v in self.scores.values())
            for i, m in enumerate(self.metrics)
        ]
        for row, (name, values) in enumerate(self.scores.items()):
            self.table.setItem(row, 0, QTableWidgetItem(name))
            for i, value in enumerate(values):
                text = f"{value:.4f}"
                if self.delta.isChecked():
                    text = f"{value - self.scores['Original'][i]:+.4f}"
                item = QTableWidgetItem(text)
                item.setTextAlignment(CENTER)
                if value == best[i]:
                    item.setBackground(QColor("#d8f2ed"))
                    item.setForeground(QColor("#00635f"))
                self.table.setItem(row, i + 1, item)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--demo", action="store_true", help="Score a reef photograph and three adjustments"
    )
    group.add_argument(
        "--selftest", action="store_true", help="Open and close the window without scoring"
    )
    args = parser.parse_args()
    app = QApplication([sys.argv[0]])
    app.setStyle("Fusion")
    app.setStyleSheet((Path(__file__).parent / "uibench/style.qss").read_text(encoding="utf-8"))
    window = MainWindow()
    window.show()
    if args.selftest:
        QTimer.singleShot(300, window.close)
    elif args.demo:
        window.load_demo()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
