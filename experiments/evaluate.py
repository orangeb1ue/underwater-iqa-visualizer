"""Score the fixed NOAA sample. Run from the repository root with -m."""

import argparse
import csv
import hashlib
import io
import time
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image

from uibench.demo import variants
from uibench.metrics import BASE, EXTRA, ExtraMetrics, basic_scores

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "data" / "noaa"
SCORES = HERE / "scores.csv"
METRICS = BASE + EXTRA


def sources():
    with (HERE / "sources.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def photo(row, download):
    """Only reuse bytes identical to the source used for the published ranking."""
    path = CACHE / (row["scene"] + ".jpg")
    if path.exists():
        payload = path.read_bytes()
    elif download:
        url = row["thumbnail"]
        if not url.startswith("https://upload.wikimedia.org/wikipedia/commons/thumb/"):
            raise ValueError("Unexpected thumbnail origin")
        headers = {
            "User-Agent": "Underwater-IQA/1.0 (github.com/orangeb1ue/underwater-iqa-visualizer)"
        }
        with urlopen(Request(url, headers=headers), timeout=30) as response:
            payload = response.read()
        time.sleep(1)
    else:
        raise FileNotFoundError(f"Missing {path.name}. Run with --download to fetch inputs.")
    if hashlib.sha256(payload).hexdigest() != row["sha256"]:
        raise ValueError(f"Source changed for {path.name}. Refusing to mix different images.")
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    with Image.open(io.BytesIO(payload)) as image:
        return image.convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing NOAA thumbnails")
    parser.add_argument("--output", type=Path, default=CACHE / "rerun.csv")
    args = parser.parse_args()
    models = ExtraMetrics()
    rows = []
    for source in sources():
        print(source["scene"], flush=True)
        for method, rgb in variants(photo(source, args.download)).items():
            rows.append([source["scene"], method, *basic_scores(rgb), *models(rgb)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["scene", "variant", *METRICS])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
