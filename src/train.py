"""
Training script for the U-Net nowcaster.

Usage:
    python src/train.py --data data/processed --epochs 20 --batch-size 4

Checkpoints are saved to checkpoints/best_model.pt (gitignored).
Training log is printed to stdout; no external experiment tracker needed.
"""

import argparse
import os
import time
from pathlib import Path

# Prevents a Windows access-violation in PyTorch's OpenMP thread pool
# when mixed with numpy 2.x.  Must be set before importing torch.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import split_dataset
from model import UNet, count_parameters


def train_epoch(model, loader, optimiser, criterion, device):
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimiser.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        optimiser.step()
        total_loss += loss.item() * x.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def val_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x)
        total_loss += criterion(pred, y).item() * x.size(0)
    return total_loss / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed", help="Processed frames directory")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--in-steps", type=int, default=12)
    parser.add_argument("--out-steps", type=int, default=6)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--stride", type=int, default=3, help="Keep every Nth frame (3 = 30-min cadence)")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers (0=main process)")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Scale up modestly if GPU is available
    if device.type == "cuda":
        args.batch_size = min(args.batch_size * 4, 16)
        args.base_channels = 32
        print(f"GPU detected — batch_size={args.batch_size}, base_channels={args.base_channels}")

    print("Loading dataset …")
    train_ds, val_ds, _ = split_dataset(
        args.data,
        in_steps=args.in_steps,
        out_steps=args.out_steps,
        stride=args.stride,
    )
    print(f"  Train: {len(train_ds)} windows  |  Val: {len(val_ds)} windows")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
    )

    model = UNet(
        in_steps=args.in_steps,
        out_steps=args.out_steps,
        base_channels=args.base_channels,
    ).to(device)
    print(f"Model parameters: {count_parameters(model):,}")

    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, patience=3, factor=0.5
    )
    criterion = nn.MSELoss()

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    best_path = ckpt_dir / "best_model.pt"

    print(f"\nTraining for {args.epochs} epochs …")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimiser, criterion, device)
        val_loss = val_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        elapsed = time.time() - t0

        marker = ""
        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "val_loss": val_loss,
                    "args": vars(args),
                },
                best_path,
            )
            marker = "  ← best"

        print(
            f"Epoch {epoch:3d}/{args.epochs}  "
            f"train={train_loss:.5f}  val={val_loss:.5f}  "
            f"({elapsed:.1f}s){marker}"
        )

    print(f"\nBest val loss: {best_val:.5f}  →  {best_path}")


if __name__ == "__main__":
    main()
