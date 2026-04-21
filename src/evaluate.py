"""
Evaluation metrics for radar nowcasting.

Metrics:
  - MSE  (Mean Squared Error) in normalised [0,1] space
  - CSI  (Critical Success Index) at rain-rate thresholds 1, 4, 8 mm/h

All inputs are expected in normalised [0, 1] space (divide by CLIP_MAX=30).
Thresholds are converted from mm/h to normalised units internally.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

CLIP_MAX = 30.0  # must match dataset.py

# Rain-rate thresholds in mm/h → normalised
THRESHOLDS_MMH = [1.0, 4.0, 8.0]
THRESHOLDS_NORM = [t / CLIP_MAX for t in THRESHOLDS_MMH]


def mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """MSE averaged over all pixels, time steps, and batch."""
    return float(((pred - target) ** 2).mean())


def csi(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float,
) -> float:
    """
    Critical Success Index at a given normalised threshold.

    CSI = TP / (TP + FP + FN)

    A perfect forecast scores 1.0; random/no-skill scores near 0.
    """
    pred_bin = (pred >= threshold).float()
    tgt_bin = (target >= threshold).float()

    tp = float((pred_bin * tgt_bin).sum())
    fp = float((pred_bin * (1 - tgt_bin)).sum())
    fn = float(((1 - pred_bin) * tgt_bin).sum())

    denom = tp + fp + fn
    if denom == 0:
        return float("nan")
    return tp / denom


def evaluate_all(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> dict:
    """
    Compute MSE and CSI at all standard thresholds.

    Args:
        pred:   (B, out_steps, H, W) in [0, 1]
        target: (B, out_steps, H, W) in [0, 1]
    Returns:
        dict with keys: mse, csi_1mmh, csi_4mmh, csi_8mmh
    """
    result = {"mse": mse(pred, target)}
    for thr_mmh, thr_norm in zip(THRESHOLDS_MMH, THRESHOLDS_NORM):
        key = f"csi_{int(thr_mmh)}mmh"
        result[key] = csi(pred, target, thr_norm)
    return result


def accumulate_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    accum: dict | None = None,
) -> dict:
    """
    Accumulate numerators and denominators for CSI across batches.
    Call with accum=None to start, then pass the returned dict each time.
    Use finalise_metrics() to get the final scores.
    """
    if accum is None:
        accum = {
            "sum_sq_err": 0.0,
            "n_pixels": 0,
        }
        for thr_mmh, thr_norm in zip(THRESHOLDS_MMH, THRESHOLDS_NORM):
            k = f"csi_{int(thr_mmh)}mmh"
            accum[k] = {"tp": 0.0, "fp": 0.0, "fn": 0.0}

    accum["sum_sq_err"] += float(((pred - target) ** 2).sum())
    accum["n_pixels"] += pred.numel()

    for thr_mmh, thr_norm in zip(THRESHOLDS_MMH, THRESHOLDS_NORM):
        k = f"csi_{int(thr_mmh)}mmh"
        pred_bin = (pred >= thr_norm).float()
        tgt_bin = (target >= thr_norm).float()
        accum[k]["tp"] += float((pred_bin * tgt_bin).sum())
        accum[k]["fp"] += float((pred_bin * (1 - tgt_bin)).sum())
        accum[k]["fn"] += float(((1 - pred_bin) * tgt_bin).sum())

    return accum


def finalise_metrics(accum: dict) -> dict:
    """Convert accumulated stats to final metric values."""
    result = {"mse": accum["sum_sq_err"] / max(accum["n_pixels"], 1)}
    for thr_mmh in THRESHOLDS_MMH:
        k = f"csi_{int(thr_mmh)}mmh"
        c = accum[k]
        denom = c["tp"] + c["fp"] + c["fn"]
        result[k] = c["tp"] / denom if denom > 0 else float("nan")
    return result


def save_metrics(metrics: dict, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {path}")
