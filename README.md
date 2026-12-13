# Underwater Image Quality Assessment Visualizer

A PyQt6 desktop tool for comparing underwater image enhancement results without ground-truth images.

Load the original scene and same-size outputs from any enhancement pipeline. Each image receives an independent score. The original serves as a baseline for reporting differences.

## Preview

| Image comparison | Scores by metric |
| --- | --- |
| [![Reef and three adjustments](docs/images/comparison.png)](docs/images/comparison.png) | [![Five quality metrics](docs/images/metrics.png)](docs/images/metrics.png) |

## Example Observation

On the [demo photograph](docs/images/reef.png), auto levels ranks first under UCIQE, NIQE and URanker. UIQM and MUSIQ favor sharpening.

In a separate [20-scene experiment](docs/evaluation.md), UCIQE and UIQM agreed on the top version in **7 of 20 scenes**, even with a mean within-scene Spearman correlation of **0.71**.

**Limitations.** The sample covers three fixed adjustments and the original. Without human ratings, agreement between metrics cannot establish which result people prefer.

## Key Features

- Score images in a background thread with UCIQE and UIQM on CPU.
- Add NIQE, MUSIQ and URanker via [pyiqa](https://github.com/chaofengc/IQA-PyTorch).
- Inspect raw scores, changes from the original and bar charts. Lower NIQE is preferred.
- Compare five metrics on a radar chart scaled within the current selection, with NIQE reversed.

## Quick Start

Use a Python 3.12 virtual environment with a desktop display. Run from the repository root.

```bash
python -m pip install -r requirements.txt
python uibench_visualizer.py --demo
```

The offline demo uses two metrics. For the five-metric previews, install `python -m pip install -r requirements-extra.txt`, restart, select **NIQE, MUSIQ and URanker** and click **Load reef photo demo**. First use may download weights.

Run `python -m experiments.agreement` to analyze the bundled scores offline. Run `python -m unittest discover -s tests -v` for tests. Set `IQA_TEST_EXTRA=1` to include optional models.

## Project Structure

```text
uibench_visualizer.py   Desktop entry point
uibench/                Scoring worker, metrics, demo and plots
experiments/            Photo manifest, measurements and rank analysis
tests/                  Numerical, statistical and GUI checks
docs/                   Methods, results and previews
```

## Project Contributions

Project work includes the desktop workflow, asynchronous evaluation, metric validation and the paired ranking experiment. The [metric notes](docs/metrics.md) document the published methods, implementation choices and score changes since the first commit.

## Attribution / License

The project retains the [MIT notice](LICENSE) from ddz16 and credits [Owen718](https://github.com/Owen718/Image-quality-measure-method) for the earlier UIQM baseline. Dependencies retain their own licenses. [Demo photo](https://commons.wikimedia.org/wiki/File:Parrotfish_school_over_coral_reef_Guam_2022.png) by Kaylyn McCoy, NOAA Fisheries (Guam, 2022, public domain).
