"""
Evaluate persistence, optical flow, and U-Net on the held-out test set.
Writes results/metrics.json and results/sample_predictions.png.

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

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).parent))

from baselines import optical_flow_advection, persistence
from dataset import split_dataset
from evaluate import accumulate_metrics, finalise_metrics, save_metrics
from model import UNet
from viz import plot_comparison


def load_model(checkpoint_path: str, device: torch.device) -> UNet:
    ckpt = torch.load(checkpoint_path, map_location=device)
    a = ckpt["args"]
    model = UNet(
        in_steps=a["in_steps"],
        out_steps=a["out_steps"],
        base_channels=a["base_channels"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


@torch.no_grad()
def evaluate_method(name: str, pred_fn, loader, device):
    accum = None
    for x, y in tqdm(loader, desc=f"  {name}", leave=False):
        x, y = x.to(device), y.to(device)
        pred = pred_fn(x).to(device)
        accum = accumulate_metrics(pred, y, accum)
    return finalise_metrics(accum)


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
    print(f"Test windows: {len(test_ds)}")

    loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers
    )

    results = {}

    print("\nEvaluating Persistence …")
    results["persistence"] = evaluate_method(
        "Persistence", lambda x: persistence(x, out_steps=6), loader, device
    )

    print("Evaluating Optical Flow …")
    results["optical_flow"] = evaluate_method(
        "Optical Flow", lambda x: optical_flow_advection(x, out_steps=6), loader, device
    )

    if Path(args.checkpoint).exists():
        print("Evaluating U-Net …")
        model = load_model(args.checkpoint, device)
        results["unet"] = evaluate_method(
            "U-Net", lambda x: model(x), loader, device
        )
    else:
        print(f"WARN: checkpoint not found at {args.checkpoint} — skipping U-Net eval")
        results["unet"] = None

    # Print summary table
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

    # Save metrics
    save_metrics(results, Path(args.results_dir) / "metrics.json")

    # Generate sample prediction figure
    print("\nGenerating sample_predictions.png …")
    sample_x, sample_y = test_ds[0]
    sample_x = sample_x.unsqueeze(0)
    sample_y = sample_y.unsqueeze(0)

    p_pers = persistence(sample_x, out_steps=6)
    p_flow = optical_flow_advection(sample_x, out_steps=6)
    if results["unet"] is not None:
        model = load_model(args.checkpoint, device)
        with torch.no_grad():
            p_unet = model(sample_x.to(device)).cpu()
    else:
        p_unet = torch.zeros_like(sample_y)

    plot_comparison(
        sample_x, sample_y, p_pers, p_flow, p_unet,
        lead_step=0,
        save_path=Path(args.results_dir) / "sample_predictions.png",
    )


if __name__ == "__main__":
    main()
