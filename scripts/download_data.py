"""Download the two FRED daily close series into data/.

Usage:
    python scripts/download_data.py [--data-dir data]

The series are free to download but copyrighted, so they are not committed
to this repository. FRED serves only the latest ten years of daily SP500
values, so a file downloaded later than Nov. 2026 starts later than the
sample used in the report; the pipeline trims both files to
2016-11-25 .. 2026-11-19 (see src/volregime/data.py).
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volregime.data import FRED_URL, SERIES  # noqa: E402


def main(data_dir: str) -> None:
    d = Path(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    for series in SERIES.values():
        url = FRED_URL.format(series=series)
        dest = d / f"{series}.csv"
        print(f"{url} -> {dest}")
        with urllib.request.urlopen(url, timeout=60) as resp:
            dest.write_bytes(resp.read())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    main(ap.parse_args().data_dir)
