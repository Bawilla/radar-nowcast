"""
Visualisation helpers for radar nowcasting results.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch

CLIP_MAX = 30.0  # mm/h, must match dataset.py

# Colormap: white (0) → light blue → dark blue → green → yellow → red (high rain)
_RAIN_COLORS = [
    (1.00, 1.00, 1.00),  # 0 mm/h — white
    (0.68, 0.85, 0.90),  # 0.5
    (0.20, 0.60, 0.80),  # 2
    (0.00, 0.40, 0.20),  # 5
    (0.50, 0.80, 0.00),  # 10
    (1.00, 0.90, 0.00),  # 15
    (1.00, 0.50, 0.00),  # 20
    (0.90, 0.00, 0.00),  # 30+
]
RAIN_CMAP = mcolors.LinearSegmentedColormap.from_list("rain", _RAIN_COLORS)


def _to_mmh(tensor: torch.Tensor | np.ndarray) -> np.ndarray:
    """Convert normalised [0,1] tensor/array to mm/h."""
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.cpu().numpy()
    return np.clip(tensor * CLIP_MAX, 0.0, CLIP_MAX)


def plot_comparison(
    x: torch.Tensor,
    target: torch.Tensor,
    persistence_pred: torch.Tensor,
    flow_pred: torch.Tensor,
    unet_pred: torch.Tensor,
    lead_step: int = 0,
    save_path: str | Path | None = None,
    title_suffix: str = "",
):
    """
    Plot a side-by-side comparison for one sample and one lead time.

    Columns: Last Input | Ground Truth | Persistence | Optical Flow | U-Net
    """
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    fig.suptitle(
        f"Nowcast comparison — lead time +{lead_step + 1} h{title_suffix}",
        fontsize=13,
        y=1.02,
    )

    frames = {
        "Last Input": _to_mmh(x[0, -1]),
        f"Ground Truth\n(+{lead_step+1} h)": _to_mmh(target[0, lead_step]),
        "Persistence": _to_mmh(persistence_pred[0, lead_step]),
        "Optical Flow": _to_mmh(flow_pred[0, lead_step]),
        "U-Net": _to_mmh(unet_pred[0, lead_step]),
    }

    vmin, vmax = 0.0, 15.0
    for ax, (title, frame) in zip(axes, frames.items()):
        im = ax.imshow(frame, cmap=RAIN_CMAP, vmin=vmin, vmax=vmax, origin="upper")
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    plt.colorbar(im, ax=axes[-1], fraction=0.046, pad=0.04, label="mm/h")
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved {save_path}")
    else:
        plt.show()
    plt.close(fig)


def plot_metrics_bar(metrics: dict, save_path: str | Path | None = None):
    """Bar chart comparing MSE and CSI across methods."""
    methods = list(next(iter(metrics.values())).keys()) if metrics else []
    # metrics format: {metric_name: {method_name: value}}

    metric_keys = list(metrics.keys())
    n = len(metric_keys)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, key in zip(axes, metric_keys):
        vals = metrics[key]
        names = list(vals.keys())
        values = [vals[m] for m in names]
        colors = ["#888888", "#4e9af1", "#e06c1e"]
        bars = ax.bar(names, values, color=colors[: len(names)], edgecolor="black", linewidth=0.5)
        ax.set_title(key.upper().replace("_", " @ "), fontsize=11)
        ax.set_ylim(0, max(values) * 1.25 if max(values) > 0 else 1)
        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.02,
                f"{v:.4f}",
                ha="center", va="bottom", fontsize=9,
            )

    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved {save_path}")
    else:
        plt.show()
    plt.close(fig)
