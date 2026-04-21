"""
Download and preprocess DWD RADOLAN-RW composites.

DWD archive format (as of 2025):
  Historical: monthly *plain* tar at
    .../historical/bin/{YYYY}/RW{YYYYMM}.tar.gz   (despite the .tar.gz name,
                                                    the outer file is a plain tar)
  Each monthly tar contains per-day gzip-compressed tars:
    RW_YYYYMMDD.tar.gz
  Each daily tar contains raw RADOLAN binary files (not gzip-compressed):
    raa01-rw_10000-YYMMDDHHMM-dwd---bin

Temporal resolution: 10 minutes (144 files per day).
We save EVERY frame, giving the dataset module flexibility to subsample.

Usage:
    python data/prepare.py --start 2023-06-01 --end 2023-06-14 --out data/processed
"""

import argparse
import gzip
import io
import sys
import tarfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import requests
from tqdm import tqdm

DWD_HISTORICAL = (
    "https://opendata.dwd.de/climate_environment/CDC/"
    "grids_germany/hourly/radolan/historical/bin"
)

RADOLAN_ROWS = 900
RADOLAN_COLS = 900
CROP_ROW = 322
CROP_COL = 322
CROP_SIZE = 256
RADOLAN_SCALE = 0.1
NODATA_THRESHOLD = 4096


def parse_radolan_binary(data: bytes) -> np.ndarray:
    """Parse raw RADOLAN binary → float32 mm/h (900×900)."""
    etx = data.index(0x03)
    raw = data[etx + 1 :]
    n = RADOLAN_ROWS * RADOLAN_COLS
    if len(raw) < n * 2:
        raise ValueError(f"Too short: {len(raw)} bytes")
    arr = np.frombuffer(raw[: n * 2], dtype="<i2").astype(np.float32)
    arr = arr.reshape(RADOLAN_ROWS, RADOLAN_COLS)
    arr[arr >= NODATA_THRESHOLD] = 0.0
    return arr * RADOLAN_SCALE


def ts_from_name(name: str) -> str | None:
    """Extract YYMMDDHHMM from 'raa01-rw_10000-YYMMDDHHMM-dwd---bin'."""
    try:
        stem = Path(name).stem
        parts = stem.split("-")
        ts = parts[2]
        return ts if len(ts) == 10 and ts.isdigit() else None
    except (IndexError, AttributeError):
        return None


def download_monthly_tar(year: int, month: int, raw_dir: Path) -> Path | None:
    ym = f"{year:04d}{month:02d}"
    filename = f"RW{ym}.tar.gz"
    local = raw_dir / filename
    if local.exists() and local.stat().st_size > 1_000_000:
        print(f"  Cached: {filename}")
        return local

    url = f"{DWD_HISTORICAL}/{year:04d}/{filename}"
    print(f"  Downloading {filename} from DWD …")
    try:
        resp = requests.get(url, timeout=600, stream=True)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        buf = io.BytesIO()
        with tqdm(total=total, unit="B", unit_scale=True, desc=f"  {filename}", leave=False) as pbar:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                buf.write(chunk)
                pbar.update(len(chunk))
        local.write_bytes(buf.getvalue())
        return local
    except requests.RequestException as exc:
        print(f"  ERROR: {exc}", file=sys.stderr)
        return None


def process_monthly_tar(tar_path: Path, out_dir: Path, days_wanted: set[date]) -> tuple[int, int]:
    """
    Extract frames for requested days from the DWD monthly nested-tar archive.

    Structure: plain tar → per-day .tar.gz → raw RADOLAN binary files.
    Returns (n_ok, n_failed).
    """
    ok = failed = 0

    # Outer: plain tar (not gzip despite .tar.gz extension)
    with tarfile.open(tar_path, "r:") as outer:
        day_members = {m.name: m for m in outer.getmembers() if m.name.endswith(".tar.gz")}
        for day_filename, day_member in tqdm(
            sorted(day_members.items()), desc=f"  {tar_path.stem}", unit="day", leave=False
        ):
            # Parse day from filename like 'RW_20230604.tar.gz'
            try:
                day_str = Path(day_filename).stem.replace("RW_", "").replace(".tar", "")
                d = date(int(day_str[:4]), int(day_str[4:6]), int(day_str[6:8]))
            except (ValueError, IndexError):
                continue

            if d not in days_wanted:
                continue

            f = outer.extractfile(day_member)
            if f is None:
                continue
            day_bytes = f.read()

            try:
                with tarfile.open(fileobj=io.BytesIO(day_bytes), mode="r:gz") as inner:
                    for frame_member in inner.getmembers():
                        ts = ts_from_name(frame_member.name)
                        if ts is None:
                            continue
                        npy_path = out_dir / f"rw_{ts}.npy"
                        if npy_path.exists():
                            ok += 1
                            continue
                        ff = inner.extractfile(frame_member)
                        if ff is None:
                            continue
                        raw = ff.read()
                        # Files inside daily tar are raw RADOLAN binary (not gzip'd)
                        try:
                            arr = parse_radolan_binary(raw)
                        except Exception as exc:
                            print(f"    WARN parse {ts}: {exc}", file=sys.stderr)
                            failed += 1
                            continue
                        cropped = arr[CROP_ROW : CROP_ROW + CROP_SIZE, CROP_COL : CROP_COL + CROP_SIZE]
                        np.save(npy_path, cropped.astype(np.float32))
                        ok += 1
            except Exception as exc:
                print(f"  WARN day {d}: {exc}", file=sys.stderr)
                failed += 1

    return ok, failed


def main():
    parser = argparse.ArgumentParser(description="Download and preprocess RADOLAN-RW data")
    parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="End date YYYY-MM-DD (inclusive)")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--raw", default="data/raw")
    args = parser.parse_args()

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)

    raw_dir = Path(args.raw)
    out_dir = Path(args.out)
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build set of requested dates
    days_wanted: set[date] = set()
    cur = start
    while cur <= end:
        days_wanted.add(cur)
        cur += timedelta(days=1)

    # Identify months needed
    months: set[tuple[int, int]] = {(d.year, d.month) for d in days_wanted}

    print(f"Fetching {len(days_wanted)} days ({args.start} – {args.end}), {len(months)} monthly archive(s)")
    print(f"  Raw  : {raw_dir.resolve()}")
    print(f"  Out  : {out_dir.resolve()}")
    print(f"  Crop : {CROP_SIZE}×{CROP_SIZE} @ row={CROP_ROW}, col={CROP_COL}")
    print(f"  Note : Each day has 144 frames (10-min cadence)")
    print()

    total_ok = total_failed = 0
    for year, month in sorted(months):
        tar_path = download_monthly_tar(year, month, raw_dir)
        if tar_path is None:
            total_failed += len([d for d in days_wanted if d.year == year and d.month == month]) * 144
            continue
        ok, failed = process_monthly_tar(tar_path, out_dir, days_wanted)
        total_ok += ok
        total_failed += failed

    n_saved = len(list(out_dir.glob("rw_*.npy")))
    print(f"\nDone. {total_ok} frames saved ({total_failed} failed).  Total .npy files: {n_saved}")

    if n_saved == 0:
        print("ERROR: no frames saved. Check network/DWD access.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
