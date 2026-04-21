"""
PyTorch Dataset for RADOLAN nowcasting sequences.

Each sample is:
  input:  (in_steps, H, W)  — last `in_steps` hourly frames
  target: (out_steps, H, W) — next `out_steps` hourly frames
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# Normalisation: clip at 30 mm/h (covers 99.9th percentile of German hourly rain-rate)
# then divide by 30 so values live in [0, 1].  Anything above is saturated.
CLIP_MAX = 30.0


def _load_sorted_frames(processed_dir: Path) -> list[Path]:
    """Return all .npy frame files sorted chronologically by filename."""
    files = sorted(processed_dir.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy files found in {processed_dir}")
    return files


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
    ):
        self.in_steps = in_steps
        self.out_steps = out_steps
        self.transform = transform
        self.window = in_steps + out_steps

        files = _load_sorted_frames(Path(processed_dir))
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
        # Filename pattern: raa01-rw_10000-YYMMDDHHMM-dwd---bin.npy
        try:
            stem = path.stem  # raa01-rw_10000-2306010050-dwd---bin
            parts = stem.split("-")
            return int(parts[2])  # YYMMDDHHMM as int
        except (IndexError, ValueError):
            return None

    def _window_is_contiguous(self, start: int, max_gap_hours: int) -> bool:
        """Return True if all consecutive frames in window [start, start+window) are close."""
        for i in range(start, start + self.window - 1):
            t0 = self.timestamps[i]
            t1 = self.timestamps[i + 1]
            if t0 is None or t1 is None:
                continue
            # Timestamps are YYMMDDHHMM; compute hour difference approximately
            # by checking the difference in the HH field
            t0_h = (t0 // 100) % 100  # HH part
            t1_h = (t1 // 100) % 100
            t0_day = (t0 // 10000) % 100
            t1_day = (t1 // 10000) % 100
            hours_diff = (t1_day - t0_day) * 24 + (t1_h - t0_h)
            if abs(hours_diff) > max_gap_hours:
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
) -> tuple[RadolanDataset, RadolanDataset, RadolanDataset]:
    """
    Split frames chronologically into train / val / test datasets.
    The split is done on the raw frame list before building windows to avoid leakage.
    """
    processed_dir = Path(processed_dir)
    files = _load_sorted_frames(processed_dir)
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

    train_ds = RadolanDataset(train_dir, in_steps=in_steps, out_steps=out_steps)
    val_ds = RadolanDataset(val_dir, in_steps=in_steps, out_steps=out_steps)
    test_ds = RadolanDataset(test_dir, in_steps=in_steps, out_steps=out_steps)

    return train_ds, val_ds, test_ds
