#!/usr/bin/env python3
"""
Download the CREMA-D subset listed in crema_d_subset.csv into Backend/data/crema_d_subset.

144 of the 7,442 clips: one by a woman and one by a man for each of the 6 emotions and 12
sentences, picked at random and spread over all 91 actors. Only needs the standard library.

CREMA-D is made available under the Open Database License (ODbL) 1.0:
https://github.com/CheyneyComputerScience/CREMA-D
"""
import csv
import hashlib
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SOURCE = ("https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/"
          "1658cd342dff90010aa843eaeebd53610a08b1dc/AudioWAV/")
MANIFEST = Path(__file__).with_name("crema_d_subset.csv")
TARGET = Path(__file__).resolve().parents[1] / "data" / "crema_d_subset"
ATTEMPTS = 3


def _matches(data: bytes, row: dict) -> bool:
    return hashlib.sha256(data).hexdigest() == row["sha256"]


def fetch(row: dict) -> None:
    path = TARGET / row["filename"]
    if path.exists() and _matches(path.read_bytes(), row):
        return
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(SOURCE + row["filename"], timeout=30) as response:
                data = response.read()
            break
        except OSError:
            if attempt == ATTEMPTS:
                raise
            time.sleep(attempt)
    if not _matches(data, row):
        raise ValueError(f"{row['filename']} differs from the expected file")
    # Renamed when complete, so an interrupted download never leaves half a clip
    partial = path.with_suffix(".part")
    partial.write_bytes(data)
    partial.replace(path)


def main() -> int:
    with MANIFEST.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    TARGET.mkdir(parents=True, exist_ok=True)
    try:
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(fetch, rows))
    except (OSError, ValueError) as e:
        print(f"CREMA-D could not be downloaded: {e}", file=sys.stderr)
        return 1

    columns = [c for c in rows[0] if c != "sha256"]
    with (TARGET / "crema_d_subset_metadata.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Backend/data/crema_d_subset: {len(rows)} CREMA-D clips")
    return 0


if __name__ == "__main__":
    sys.exit(main())
