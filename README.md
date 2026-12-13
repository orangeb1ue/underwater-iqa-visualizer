# Underwater IQA Visualizer

A PyQt6 desktop tool for comparing underwater image enhancement results with no-reference quality metrics.

Load an original image and outputs from the same scene. The viewer scores each image independently and uses the original as a baseline for reporting differences. Enhancement runs outside the viewer, so you can compare outputs from different pipelines without installing their models.

## Preview

| Image comparison | Scores by metric |
| --- | --- |
| [![Parrotfish over a reef in Guam, original and three adjustments](docs/images/comparison.png)](docs/images/comparison.png) | [![Bar charts for five quality metrics](docs/images/metrics.png)](docs/images/metrics.png) |

Both views show a [reef photograph](docs/images/reef.png) with optional metrics enabled. The demo compares the original with three independent Pillow adjustments — contrast ×1.35, per-channel auto levels (1% cutoff) and an unsharp mask.

## Key Features

- Compare same-size images at their input resolution, with scoring in a background thread.
- Compute UCIQE and UIQM locally on CPU. Optionally add NIQE, MUSIQ and URanker through [pyiqa](https://github.com/chaofengc/IQA-PyTorch).
- Inspect raw scores, differences from the original and per-metric bar charts. Lower NIQE is preferred.
- Compare all five metrics on a radar plot. Each axis is scaled within the current selection, with NIQE reversed and ties on a constant axis placed at 0.5.

## Quick Start

Use Python 3.12 in a virtual environment with a desktop display. From the project root, run

```bash
python -m pip install -r requirements.txt
python uibench_visualizer.py --demo
```

The demo runs offline with the bundled photo and two base metrics. For your own files, choose **Open original**, **Add result images**, then **Evaluate selection**.

For all five metrics, install `python -m pip install -r requirements-extra.txt`, restart the viewer and check **NIQE, MUSIQ and URanker**. The first run may download weights. If optional scoring fails, the viewer keeps the two base metrics.

Run the tests with `python -m unittest discover -s tests -v`. Set `IQA_TEST_EXTRA=1` to include the optional models.

## Project Structure

```text
uibench_visualizer.py   Desktop entry point
uibench/                Image loading, demo, worker and charts
  metrics/              UCIQE, UIQM and optional pyiqa adapter
tests/                  Metric and Qt integration checks
docs/images/            Demo photograph and screenshots
```

## Attribution / License

Demo photograph by Kaylyn McCoy, NOAA Fisheries (Guam, 2022). [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Parrotfish_school_over_coral_reef_Guam_2022.png) identifies the source as public domain. The viewer uses the 500-pixel preview.

The local [UCIQE](https://ieeexplore.ieee.org/document/7300447) and [UIQM](https://ieeexplore.ieee.org/document/7305804) implementations follow the baseline code credited to ddz16. The [MIT notice](LICENSE) is retained. UIQM also credits [Owen718's implementation](https://github.com/Owen718/Image-quality-measure-method/blob/main/uqim_utils.py). PyQt6 and other dependencies carry their own licenses.
