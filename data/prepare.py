"""
Download and preprocess DWD RADOLAN-RW hourly composites.

RADOLAN-RW: hourly rain-rate composite, ~1 km grid, 900x900 pixels covering Germany.
We download a configurable date range, crop to a 256x256 sub-region, and save each
frame as a compressed NumPy array.

Usage:
    python data/prepare.py --start 2023-06-01 --end 2023-06-14 --out data/processed
"""

import argparse
import gzip
import os
import struct
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import requests
from tqdm import tqdm

# DWD open-data base URL for RADOLAN-RW historical hourly files.
# Files are stored under: /climate_environment/CDC/grids_germany/hourly/radolan/recent/bin/
# and historical: /climate_environment/CDC/grids_germany/hourly/radolan/historical/bin/<YYYY>/
DWD_BASE = "https://opendata.dwd.de/climate_environment/CDC/grids_germany/hourly/radolan"

# RADOLAN-RW grid dimensions
RADOLAN_ROWS = 900
RADOLAN_COLS = 900

# Crop region: centre of Germany, 256x256 pixels starting at (row 322, col 322)
CROP_ROW = 322
CROP_COL = 322
CROP_SIZE = 256

# Rain-rate conversion: RADOLAN stores 1/10 mm/h units as int16 (0..4095 = 0..409.5 mm/h)
# Values >= 4096 are "no-data" flags (DWD documentation §5.2)
RADOLAN_SCALE = 0.1
NODATA_THRESHOLD = 4096


def radolan_url(dt: datetime) -> str:
    """Return the DWD open-data URL for the RADOLAN-RW file at datetime dt."""
    year = dt.strftime("%Y")
    yearmonth = dt.strftime("%Y%m")
    filename = f"RW_{yearmonth}{dt.strftime('%d%H%M')}-dwd---bin.gz"
    # Historical archive path
    return f"{DWD_BASE}/historical/bin/{year}/{yearmonth}/raa01-rw_10000-{dt.strftime('%y%m%d%H%M')}-dwd---bin.gz"


def parse_radolan_binary(data: bytes) -> np.ndarray:
    """
    Parse a RADOLAN binary payload (after gunzip) into a float32 array (mm/h).

    RADOLAN binary format (DWD spec, §5):
    - ASCII header of variable length, terminated by 0x03
    - Packed int16 little-endian data, row-major, 900*900 values
    """
    # Find end of ASCII header (ETX = 0x03)
    etx = data.index(0x03)
    header = data[:etx].decode("ascii", errors="replace")
    raw = data[etx + 1 :]

    n_pixels = RADOLAN_ROWS * RADOLAN_COLS
    expected_bytes = n_pixels * 2
    if len(raw) < expected_bytes:
        raise ValueError(
            f"Payload too short: got {len(raw)} bytes, expected {expected_bytes}"
        )

    arr = np.frombuffer(raw[:expected_bytes], dtype="<i2").astype(np.float32)
    arr = arr.reshape(RADOLAN_ROWS, RADOLAN_COLS)

    # Mask no-data and convert to mm/h
    nodata_mask = arr >= NODATA_THRESHOLD
    arr = arr * RADOLAN_SCALE
    arr[nodata_mask] = 0.0  # treat missing as zero rain (conservative)
    return arr


def download_frame(dt: datetime, raw_dir: Path) -> Path | None:
    """Download one RADOLAN-RW hourly frame; return local .gz path or None on failure."""
    url = radolan_url(dt)
    filename = url.split("/")[-1]
    local_gz = raw_dir / filename

    if local_gz.exists():
        return local_gz

    try:
        resp = requests.get(url, timeout=60)
        if resp.status_code == 404:
            # Try alternate URL pattern (recent archive)
            alt_url = (
                f"{DWD_BASE}/recent/bin/"
                f"raa01-rw_10000-{dt.strftime('%y%m%d%H%M')}-dwd---bin.gz"
            )
            resp = requests.get(alt_url, timeout=60)
        resp.raise_for_status()
    except requests.RequestException as exc:
        print(f"  WARN: failed to download {dt.isoformat()} — {exc}", file=sys.stderr)
        return None

    local_gz.write_bytes(resp.content)
    return local_gz


def process_frame(gz_path: Path, out_dir: Path) -> Path | None:
    """Decompress, parse, crop, and save one frame as .npy; return path or None."""
    stem = gz_path.stem  # e.g. raa01-rw_10000-2306010050-dwd---bin
    npy_path = out_dir / (stem + ".npy")
    if npy_path.exists():
        return npy_path

    try:
        with gzip.open(gz_path, "rb") as f:
            raw = f.read()
        arr = parse_radolan_binary(raw)
        cropped = arr[CROP_ROW : CROP_ROW + CROP_SIZE, CROP_COL : CROP_COL + CROP_SIZE]
        np.save(npy_path, cropped.astype(np.float32))
        return npy_path
    except Exception as exc:
        print(f"  WARN: failed to process {gz_path.name} — {exc}", file=sys.stderr)
        return None


def main():
    parser = argparse.ArgumentParser(description="Download and preprocess RADOLAN-RW data")
    parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="End date YYYY-MM-DD (inclusive)")
    parser.add_argument("--out", default="data/processed", help="Output directory for .npy frames")
    parser.add_argument("--raw", default="data/raw", help="Cache directory for raw .gz files")
    args = parser.parse_args()

    start = datetime.strptime(args.start, "%Y-%m-%d")
    end = datetime.strptime(args.end, "%Y-%m-%d") + timedelta(hours=23)

    raw_dir = Path(args.raw)
    out_dir = Path(args.out)
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Generate hourly timestamps
    timestamps = []
    cur = start
    while cur <= end:
        timestamps.append(cur)
        cur += timedelta(hours=1)

    print(f"Downloading {len(timestamps)} RADOLAN-RW frames ({args.start} – {args.end})")
    print(f"  Raw cache : {raw_dir.resolve()}")
    print(f"  Processed : {out_dir.resolve()}")
    print(f"  Crop      : {CROP_SIZE}x{CROP_SIZE} @ row={CROP_ROW}, col={CROP_COL}")

    ok, failed = 0, 0
    for dt in tqdm(timestamps, unit="frame"):
        gz = download_frame(dt, raw_dir)
        if gz is None:
            failed += 1
            continue
        npy = process_frame(gz, out_dir)
        if npy is None:
            failed += 1
        else:
            ok += 1

    print(f"\nDone. {ok} frames saved, {failed} failed.")
    if failed > 0:
        print(
            "  Some frames are missing (typical for RADOLAN archive gaps). "
            "The dataset loader skips missing frames automatically."
        )
    if ok == 0:
        print("ERROR: no frames downloaded. Check network access to opendata.dwd.de", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
