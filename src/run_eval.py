"""
Evaluate persistence, optical flow, and U-Net on the held-out test set.

Writes:
  results/metrics.json
  results/sample_predictions.png   (multi-lead grid on a rainy sample)
  results/csi_vs_leadtime.png      (CSI vs lead time for all three methods)

Usage:
    python src/run_eval.py --data data/processed --checkpoint checkpoints/best_model.pt
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from baselines import optical_flow_advection, persistence
from dataset import split_dataset
from evaluate import (
    THRESHOLDS_MMH,
    THRESHOLDS_NORM,
    accumulate_metrics,
    finalise_metrics,
    save_metrics,
)
from model import UNet
from viz import plot_csi_vs_leadtime, plot_prediction_grid


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(checkpoint_path: str, device: torch.device) -> UNet:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    a = ckpt["args"]
    model = UNet(
        in_steps=a["in_steps"],
        out_steps=a["out_steps"],
        base_channels=a["base_channels"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


# ── Rainy-sample picker ───────────────────────────────────────────────────────

def pick_rainy_sample(test_ds, top_pct: float = 0.10) -> tuple[int, float]:
    """
    Return (index, mean_rain_mmh) for the middle sample of the top `top_pct`
    windows ranked by mean target rain rate.  Falls back to top 5% if the
    10% cut-off is still below 0.01 mm/h (essentially dry).
    """
    means = []
    from dataset import CLIP_MAX
    for i in range(len(test_ds)):
        _, y = test_ds[i]
        means.append((float(y.mean()) * CLIP_MAX, i))  # convert to mm/h
    means.sort(reverse=True)

    for pct in (top_pct, 0.05, 0.02, 0.01):
        top_n = max(1, int(len(means) * pct))
        top_slice = means[:top_n]
        best_mean = top_slice[0][0]
        if best_mean > 0.01:
            chosen_mean, chosen_idx = top_slice[len(top_slice) // 2]
            print(
                f"  Rainy sample: index={chosen_idx}  "
                f"mean_rain={chosen_mean:.4f} mm/h  "
                f"(top {int(pct*100)}%, {top_n} candidates)"
            )
            return chosen_idx, chosen_mean

    # Last resort: any sample with any rain
    for mean_val, idx in means:
        if mean_val > 0:
            print(f"  Rainy sample: index={idx}  mean_rain={mean_val:.4f} mm/h (best available)")
            return idx, mean_val

    print("  WARN: no rainy sample found — using index 0")
    return 0, 0.0


def _ts_label_from_dataset(test_ds, sample_idx: int) -> str:
    """Try to extract a human-readable datetime from the dataset filename."""
    try:
        files = test_ds.files
        # files covers the window; last input frame is at index in_steps-1
        in_steps = test_ds.in_steps
        fname = files[test_ds.indices[sample_idx] + in_steps - 1].stem
        ts = fname.split("_")[1]  # YYMMDDHHMM
        return f"20{ts[:2]}-{ts[2:4]}-{ts[4:6]} {ts[6:8]}:{ts[8:10]} UTC"
    except Exception:
        return f"sample #{sample_idx}"


# ── Aggregate evaluation ──────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_method(name: str, pred_fn, loader, device):
    accum = None
    for x, y in tqdm(loader, desc=f"  {name}", leave=False):
        x, y = x.to(device), y.to(device)
        pred = pred_fn(x).to(device)
        accum = accumulate_metrics(pred, y, accum)
    return finalise_metrics(accum)


# ── Per-lead-step CSI ─────────────────────────────────────────────────────────

@torch.no_grad()
def csi_per_lead(name: str, pred_fn, test_ds, device, out_steps: int) -> dict[str, list[float]]:
    """Compute CSI at each lead step separately for the CSI-vs-time plot."""
    from evaluate import csi as csi_fn

    # Accumulators: tp/fp/fn per threshold per lead step
    stats = {
        f"csi_{int(thr)}mmh": [{"tp": 0.0, "fp": 0.0, "fn": 0.0} for _ in range(out_steps)]
        for thr in THRESHOLDS_MMH
    }

    for i in tqdm(range(len(test_ds)), desc=f"  {name} per-lead", leave=False):
        x, y = test_ds[i]
        x = x.unsqueeze(0).to(device)
        y = y.unsqueeze(0).to(device)
        pred = pred_fn(x).to(device)

        for thr_mmh, thr_norm in zip(THRESHOLDS_MMH, THRESHOLDS_NORM):
            key = f"csi_{int(thr_mmh)}mmh"
            for t in range(out_steps):
                pb = (pred[:, t:t+1] >= thr_norm).float()
                yb = (y[:, t:t+1]    >= thr_norm).float()
                stats[key][t]["tp"] += float((pb * yb).sum())
                stats[key][t]["fp"] += float((pb * (1 - yb)).sum())
                stats[key][t]["fn"] += float(((1 - pb) * yb).sum())

    result = {}
    for thr_mmh in THRESHOLDS_MMH:
        key = f"csi_{int(thr_mmh)}mmh"
        vals = []
        for t in range(out_steps):
            c = stats[key][t]
            denom = c["tp"] + c["fp"] + c["fn"]
            vals.append(c["tp"] / denom if denom > 0 else 0.0)
        result[key] = vals
    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--stride", type=int, default=6)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    _, _, test_ds = split_dataset(args.data, in_steps=12, out_steps=6, stride=args.stride)
    out_steps = test_ds[0][1].shape[0]
    print(f"Test windows: {len(test_ds)}  out_steps: {out_steps}")

    loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers
    )

    has_model = Path(args.checkpoint).exists()
    model = load_model(args.checkpoint, device) if has_model else None

    # ── Aggregate metrics ──
    results = {}
    print("\nEvaluating Persistence …")
    results["persistence"] = evaluate_method(
        "Persistence", lambda x: persistence(x, out_steps=out_steps), loader, device
    )
    print("Evaluating Optical Flow …")
    results["optical_flow"] = evaluate_method(
        "Optical Flow", lambda x: optical_flow_advection(x, out_steps=out_steps), loader, device
    )
    if has_model:
        print("Evaluating U-Net …")
        results["unet"] = evaluate_method("U-Net", lambda x: model(x), loader, device)
    else:
        print(f"WARN: checkpoint not found at {args.checkpoint} — skipping U-Net")
        results["unet"] = None

    # Print summary
    print("\n── Results ──────────────────────────────────────────────")
    print(f"{'Method':<16} {'MSE':>8}  {'CSI@1':>7}  {'CSI@4':>7}  {'CSI@8':>7}")
    print("-" * 55)
    for method, m in results.items():
        if m is None:
            print(f"{method:<16}  (not evaluated)")
            continue
        print(
            f"{method:<16} {m['mse']:8.5f}  {m['csi_1mmh']:7.4f}  "
            f"{m['csi_4mmh']:7.4f}  {m['csi_8mmh']:7.4f}"
        )

    save_metrics(results, Path(args.results_dir) / "metrics.json")

    # ── Per-lead-step CSI for the curve plot ──
    print("\nComputing per-lead-step CSI …")
    csi_data = {}
    csi_data["persistence"] = csi_per_lead(
        "Persistence", lambda x: persistence(x, out_steps=out_steps), test_ds, device, out_steps
    )
    csi_data["optical_flow"] = csi_per_lead(
        "Optical Flow", lambda x: optical_flow_advection(x, out_steps=out_steps), test_ds, device, out_steps
    )
    if has_model:
        csi_data["unet"] = csi_per_lead(
            "U-Net", lambda x: model(x), test_ds, device, out_steps
        )
    else:
        csi_data["unet"] = {f"csi_{int(t)}mmh": [0.0] * out_steps for t in THRESHOLDS_MMH}

    lead_labels = [f"+{i+1}h" for i in range(out_steps)]
    print("Saving csi_vs_leadtime.png …")
    plot_csi_vs_leadtime(
        csi_data,
        lead_labels=lead_labels,
        save_path=Path(args.results_dir) / "csi_vs_leadtime.png",
    )

    # ── Sample prediction grid ──
    print("\nPicking rainy sample for visualisation …")
    sample_idx, sample_rain = pick_rainy_sample(test_ds)
    ts_label = _ts_label_from_dataset(test_ds, sample_idx)

    sample_x, sample_y = test_ds[sample_idx]
    sample_x = sample_x.unsqueeze(0)
    sample_y = sample_y.unsqueeze(0)

    with torch.no_grad():
        p_pers = persistence(sample_x, out_steps=out_steps)
        p_flow = optical_flow_advection(sample_x, out_steps=out_steps)
        if has_model:
            p_unet = model(sample_x.to(device)).cpu()
            from dataset import CLIP_MAX as _CLIP_MAX
            p_unet_mmh = p_unet * _CLIP_MAX
            gt_mmh = sample_y * _CLIP_MAX
            print(
                f"\n[DIAG] Normalisation: clip_max={_CLIP_MAX:.1f} mm/h  "
                f"(no mean/std subtraction)"
            )
            print(
                f"[DIAG] U-Net raw output (normalised [0,1]):  "
                f"min={p_unet.min():.4f}  max={p_unet.max():.4f}  "
                f"mean={p_unet.mean():.4f}  std={p_unet.std():.4f}"
            )
            print(
                f"[DIAG] U-Net after denorm (mm/h):           "
                f"min={p_unet_mmh.min():.4f}  max={p_unet_mmh.max():.4f}  "
                f"mean={p_unet_mmh.mean():.4f}"
            )
            print(
                f"[DIAG] Ground truth (mm/h):                 "
                f"min={gt_mmh.min():.4f}  max={gt_mmh.max():.4f}  "
                f"mean={gt_mmh.mean():.4f}"
            )
            print(
                f"[DIAG] Input (normalised [0,1]):             "
                f"min={sample_x.min():.4f}  max={sample_x.max():.4f}  "
                f"mean={sample_x.mean():.4f}"
            )
        else:
            p_unet = torch.zeros_like(sample_y)

    # Columns: +1h, +2h, +3h, +6h (indices 0,1,2,5)
    lead_indices = [0, 1, 2, 5]
    lead_col_labels = [f"+{i+1}h" for i in lead_indices]

    title = f"Input ending {ts_label} — mean rain {sample_rain:.3f} mm/h"
    print(f"Saving sample_predictions.png ({title}) …")
    plot_prediction_grid(
        sample_x, sample_y, p_pers, p_flow, p_unet,
        lead_indices=lead_indices,
        lead_labels=lead_col_labels,
        title=title,
        save_path=Path(args.results_dir) / "sample_predictions.png",
    )


if __name__ == "__main__":
    main()
