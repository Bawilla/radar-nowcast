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

# Custom rain colormap: white (0) → blues → greens → yellows → red
_RAIN_COLORS = [
    (1.00, 1.00, 1.00),
    (0.68, 0.85, 0.90),
    (0.20, 0.60, 0.80),
    (0.00, 0.40, 0.20),
    (0.50, 0.80, 0.00),
    (1.00, 0.90, 0.00),
    (1.00, 0.50, 0.00),
    (0.90, 0.00, 0.00),
]
RAIN_CMAP = mcolors.LinearSegmentedColormap.from_list("rain", _RAIN_COLORS)

# PowerNorm(gamma=0.5) gives a sqrt-stretch: light rain (~0.1 mm/h) maps to
# ~8% of the colour range instead of <1%, making drizzle visible without
# saturating heavy rain.  Tried LogNorm(vmin=0.1) too — PowerNorm was more
# readable because it handles zero natively (no clipping artefact at the edges).
NORM = mcolors.PowerNorm(gamma=0.5, vmin=0.0, vmax=15.0)
VMIN, VMAX = 0.0, 15.0


def _to_mmh(t: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(t, torch.Tensor):
        t = t.cpu().numpy()
    return np.clip(t * CLIP_MAX, 0.0, CLIP_MAX)


# ── Multi-lead-time grid ──────────────────────────────────────────────────────

def plot_prediction_grid(
    x: torch.Tensor,
    target: torch.Tensor,
    persistence_pred: torch.Tensor,
    flow_pred: torch.Tensor,
    unet_pred: torch.Tensor,
    lead_indices: list[int] | None = None,
    lead_labels: list[str] | None = None,
    title: str = "",
    save_path: str | Path | None = None,
    dpi: int = 120,
):
    """
    Grid figure: rows = methods, columns = lead times.

    Layout:
        Columns: lead_indices (default: 0,1,2,5 → +1h,+2h,+3h,+6h at 1-h cadence)
        Rows:    Ground Truth | Persistence | Optical Flow | U-Net
    """
    if lead_indices is None:
        lead_indices = [0, 1, 2, 5]
    if lead_labels is None:
        lead_labels = [f"+{i+1}h" for i in lead_indices]

    n_leads = len(lead_indices)
    rows = ["Ground Truth", "Persistence", "Optical Flow", "U-Net"]
    preds = [target, persistence_pred, flow_pred, unet_pred]
    n_rows = len(rows)

    # Each panel ~2.5 inch; extra 0.6 inch for row labels
    fig_w = n_leads * 2.5 + 0.6
    fig_h = n_rows * 2.5 + 0.8  # room for title + colorbar
    fig, axes = plt.subplots(
        n_rows, n_leads,
        figsize=(fig_w, fig_h),
        squeeze=False,
        layout="constrained",
    )

    if title:
        fig.suptitle(title, fontsize=11, y=1.01)

    im = None
    for r, (row_label, pred_tensor) in enumerate(zip(rows, preds)):
        for c, (li, ll) in enumerate(zip(lead_indices, lead_labels)):
            ax = axes[r, c]
            frame = _to_mmh(pred_tensor[0, li])
            im = ax.imshow(frame, cmap=RAIN_CMAP, norm=NORM, origin="upper")
            ax.axis("off")
            if r == 0:
                ax.set_title(ll, fontsize=9, pad=3)

    # Row labels via fig.text (ax.set_ylabel is ignored after axis("off"))
    for r, row_label in enumerate(rows):
        ax0 = axes[r, 0]
        # Get the vertical centre of this row in figure coordinates
        bbox = ax0.get_position()
        y_center = bbox.y0 + bbox.height / 2
        fig.text(
            0.01, y_center, row_label,
            ha="left", va="center", fontsize=9, rotation=90,
            fontweight="bold",
        )

    # Single shared colorbar
    cbar = fig.colorbar(
        im, ax=axes, orientation="vertical",
        fraction=0.015, pad=0.02, shrink=0.8,
    )
    cbar.set_label("mm/h", fontsize=9)
    cbar.set_ticks([0, 1, 4, 8, 15])

    _save_or_show(fig, save_path, dpi)


# ── CSI vs lead-time curve ────────────────────────────────────────────────────

def plot_csi_vs_leadtime(
    csi_data: dict[str, dict[str, list[float]]],
    lead_labels: list[str] | None = None,
    save_path: str | Path | None = None,
    dpi: int = 120,
):
    """
    Three-subplot figure: one subplot per CSI threshold (1, 4, 8 mm/h).
    Each subplot has one line per method.

    csi_data format:
        {method_name: {"csi_1mmh": [...], "csi_4mmh": [...], "csi_8mmh": [...]}}
    """
    thresholds = ["csi_1mmh", "csi_4mmh", "csi_8mmh"]
    thr_labels  = ["CSI @ 1 mm/h", "CSI @ 4 mm/h", "CSI @ 8 mm/h"]
    method_styles = {
        "persistence":  {"color": "#888888", "ls": "--",  "marker": "o"},
        "optical_flow": {"color": "#4e9af1", "ls": "-",   "marker": "s"},
        "unet":         {"color": "#e06c1e", "ls": "-",   "marker": "^"},
    }
    method_display = {
        "persistence": "Persistence",
        "optical_flow": "Optical Flow",
        "unet": "U-Net",
    }

    n_steps = max(len(v[thresholds[0]]) for v in csi_data.values())
    if lead_labels is None:
        lead_labels = [f"+{i+1}h" for i in range(n_steps)]
    x = list(range(1, n_steps + 1))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)
    for ax, thr_key, thr_label in zip(axes, thresholds, thr_labels):
        for method, series in csi_data.items():
            vals = series[thr_key]
            style = method_styles.get(method, {})
            ax.plot(
                x, vals,
                label=method_display.get(method, method),
                color=style.get("color", None),
                ls=style.get("ls", "-"),
                marker=style.get("marker", "o"),
                markersize=5,
                linewidth=1.5,
            )
        ax.set_title(thr_label, fontsize=11)
        ax.set_xlabel("Lead time")
        ax.set_ylabel("CSI")
        ax.set_xticks(x)
        ax.set_xticklabels(lead_labels, fontsize=8)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    _save_or_show(fig, save_path, dpi)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _save_or_show(fig, save_path, dpi):
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"Saved {save_path}")
    else:
        plt.show()
    plt.close(fig)
