# Do underwater quality metrics select the same adjustment?

On 20 reef photographs, **UCIQE and UIQM selected the same top version in 7 of 20 scenes**, despite a mean within-scene Spearman correlation of **0.71**. UIQM ranked the unsharp mask first in all 20 scenes. NIQE never did. Their mean rank correlation was −0.71 after reversing NIQE.

![Mean within-scene rank correlations and top-set matches](images/agreement.png)

## Design

The [manifest](../experiments/sources.csv) fixes 20 NOAA Photo Library scenes from Wikimedia Commons. Each source page labels the image public domain. The sample includes Hawaii, Guam, the Great Barrier Reef and Fiji. Photographs are credited to Dwayne Meadows, David Burdick, Eric Johnson and Julie Bedford. The README demo is separate. Two unavailable previews were replaced with other NOAA reef photographs before scoring.

For each 500-pixel-wide JPEG, the [same code as the viewer](../uibench/demo.py) creates three independent adjustments from the original. The four candidates are the original, contrast ×1.35, per-channel auto levels with 1% cutoff and an unsharp mask with radius 2, strength 150% and threshold 3. No output is applied to another. The [score table](../experiments/scores.csv) contains 80 rows and 400 scores, with raw NIQE retained.

For each scene, rank the four candidates under each metric, reversing only NIQE. Give tied values their average rank. Compute Pearson correlation of these ranks for each metric pair, then take the arithmetic mean over scenes. Each scene has equal weight. Count a top match only when the complete sets of winners agree. Constant rankings stop the analysis because their correlation is undefined.

## Reading the disagreement

[Reef0762](https://commons.wikimedia.org/wiki/File:Reef0762_-_Flickr_-_NOAA_Photo_Library.jpg) illustrates the split. Contrast led UCIQE (30.380), NIQE (4.626) and MUSIQ (63.747). Sharpening led UIQM (1.022) and URanker (−0.216). A rank correlation summarizes the full ordering, while a top match depends on the first position alone.

On [Reef4439](https://commons.wikimedia.org/wiki/File:Reef4439_-_Flickr_-_NOAA_Photo_Library.jpg), auto levels left every pixel unchanged. Original and auto levels tied for first under NIQE, MUSIQ and URanker. Excluding that scene yields mean correlations of 0.695 for UCIQE–UIQM and −0.695 for UIQM–NIQE. No scene had identical top sets under all five metrics.

## Limitations

The sample is small and selected by availability. Nine photographs come from the Great Barrier Reef group. Scenes may share photographers or conditions, and the four ranks per scene are coarse. Resizing, JPEG compression, implementation choices and adjustment strength can all affect the ordering. There are no human ratings or paired ground truths. These data describe metric disagreement under these settings and cannot establish perceptual superiority or performance on other enhancement methods.

## Reproduce

From the project root, the base requirements suffice to analyze the included CSV offline.

```bash
python -m experiments.agreement
python -m experiments.agreement --plot docs/images/agreement.png
```

To rescore, install the optional requirements and allow network access for missing images and model files. The downloader verifies each JPEG against its recorded SHA-256 and stops if a thumbnail has changed. Local files stay under the ignored `data/noaa/` directory. The published CSV remains intact by default.

```bash
python -m pip install -r requirements-extra.txt
python -m experiments.evaluate --download
python -m experiments.agreement --scores data/noaa/rerun.csv
```

The recorded run used CPU scoring on Windows with Python 3.9.25, NumPy 1.26.4, SciPy 1.13.1, scikit-image 0.24.0, Pillow 11.3.0, PyTorch 1.13.0+cu117 and pyiqa 0.1.15.post2. NIQE, MUSIQ and URanker used pyiqa defaults. Different library or model versions can change the results. The base metrics were also recomputed on Python 3.12. See [metric conventions](metrics.md) and [analysis tests](../tests/test_agreement.py).
