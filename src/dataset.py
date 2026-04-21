"""
PyTorch Dataset for RADOLAN nowcasting sequences.

Each sample is:
  input:  (in_steps, H, W)  — last `in_steps` frames at 10-min cadence
  target: (out_steps, H, W) — next `out_steps` frames (= out_steps×10 min ahead)

Default: in_steps=12 (2 h), out_steps=6 (1 h ahead).
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# Normalisation: clip at 30 mm/h (covers 99.9th percentile of German rain-rate)
CLIP_MAX = 30.0


def _load_sorted_frames(processed_dir: Path, stride: int = 1) -> list[Path]:
    """Return .npy frame files sorted chronologically; keep every `stride`-th frame."""
    files = sorted(processed_dir.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy files found in {processed_dir}")
    return files[::stride]


class RadolanDataset(Dataset):
    """
    Sliding-window sequence dataset over a list of RADOLAN frames.

    Args:
        processed_dir: directory containing .npy frame files.
        in_steps: number of input frames (default 12 = 12 h with hourly data).
        out_steps: number of target frames (default 6 = 6 h ahead).
        transform: optional callable applied to (input_tensor, target_tensor).
        max_gap_hours: skip a window if any consecutive pair of frames in it
                       is more than this many hours apart (handles archive gaps).
    """

    def __init__(
        self,
        processed_dir: str | Path,
        in_steps: int = 12,
        out_steps: int = 6,
        transform=None,
        max_gap_hours: int = 2,
        stride: int = 3,
    ):
        self.in_steps = in_steps
        self.out_steps = out_steps
        self.transform = transform
        self.window = in_steps + out_steps

        files = _load_sorted_frames(Path(processed_dir), stride=stride)
        # Parse timestamps from filenames for gap detection
        self.files = files
        self.timestamps = [self._parse_ts(f) for f in files]

        # Build valid window start indices (no large gaps within any window)
        self.indices = []
        for i in range(len(files) - self.window + 1):
            if self._window_is_contiguous(i, max_gap_hours):
                self.indices.append(i)

        if not self.indices:
            raise ValueError(
                f"No valid windows found in {processed_dir}. "
                f"Need at least {self.window} contiguous hourly frames."
            )

    def _parse_ts(self, path: Path) -> int | None:
        """Extract a sortable integer timestamp from RADOLAN filename, or None."""
        # Filename pattern: rw_YYMMDDHHMM.npy  (produced by prepare.py)
        try:
            stem = path.stem  # rw_2306010050
            ts = stem.split("_", 1)[1]  # '2306010050'
            return int(ts)
        except (IndexError, ValueError):
            return None

    def _window_is_contiguous(self, start: int, max_gap_hours: int) -> bool:
        """Return True if all consecutive frames in window [start, start+window) are close.

        Timestamps are YYMMDDHHMM integers. Consecutive 10-min frames differ by 10
        in the HHMM field (or roll over at hour boundary). We convert to total minutes
        from a reference to compute the gap.
        """
        for i in range(start, start + self.window - 1):
            t0 = self.timestamps[i]
            t1 = self.timestamps[i + 1]
            if t0 is None or t1 is None:
                continue
            # Decompose YYMMDDHHMM
            def to_minutes(ts: int) -> int:
                mm = ts % 100
                hh = (ts // 100) % 100
                dd = (ts // 10000) % 100
                mo = (ts // 1000000) % 100
                yy = ts // 100000000
                return yy * 525960 + mo * 43800 + dd * 1440 + hh * 60 + mm

            gap_minutes = abs(to_minutes(t1) - to_minutes(t0))
            if gap_minutes > max_gap_hours * 60:
                return False
        return True

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        start = self.indices[idx]
        frames = []
        for i in range(start, start + self.window):
            arr = np.load(self.files[i])
            frames.append(arr)

        stack = np.stack(frames, axis=0).astype(np.float32)  # (window, H, W)
        stack = np.clip(stack, 0.0, CLIP_MAX) / CLIP_MAX  # normalise to [0, 1]

        x = torch.from_numpy(stack[: self.in_steps])   # (in_steps, H, W)
        y = torch.from_numpy(stack[self.in_steps :])   # (out_steps, H, W)

        if self.transform is not None:
            x, y = self.transform(x, y)

        return x, y


def split_dataset(
    processed_dir: str | Path,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    in_steps: int = 12,
    out_steps: int = 6,
    stride: int = 3,
) -> tuple[RadolanDataset, RadolanDataset, RadolanDataset]:
    """
    Split frames chronologically into train / val / test datasets.
    The split is done on the raw frame list before building windows to avoid leakage.
    stride: keep every Nth frame (default 3 = 30-min cadence from 10-min raw data).
    """
    processed_dir = Path(processed_dir)
    files = _load_sorted_frames(processed_dir, stride=1)  # full list for splitting
    n = len(files)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    def _subdir_symlinks(name: str, subset: list[Path]) -> Path:
        """Create a temp sub-directory with symlinks for each split."""
        sub = processed_dir / name
        sub.mkdir(exist_ok=True)
        for f in subset:
            link = sub / f.name
            if not link.exists():
                try:
                    link.symlink_to(f.resolve())
                except OSError:
                    # On Windows without symlink privilege, copy instead
                    import shutil
                    shutil.copy2(f, link)
        return sub

    train_dir = _subdir_symlinks("train", files[:n_train])
    val_dir = _subdir_symlinks("val", files[n_train : n_train + n_val])
    test_dir = _subdir_symlinks("test", files[n_train + n_val :])

    train_ds = RadolanDataset(train_dir, in_steps=in_steps, out_steps=out_steps, stride=stride)
    val_ds = RadolanDataset(val_dir, in_steps=in_steps, out_steps=out_steps, stride=stride)
    test_ds = RadolanDataset(test_dir, in_steps=in_steps, out_steps=out_steps, stride=stride)

    return train_ds, val_ds, test_ds
