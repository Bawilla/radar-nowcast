"""
Baseline nowcasting methods.

1. Persistence: predict last input frame repeated for all lead times.
2. Optical flow advection: estimate flow from last two input frames using
   Farneback's dense optical flow (OpenCV), then warp frames forward iteratively.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch


# ── Persistence ──────────────────────────────────────────────────────────────

def persistence(x: torch.Tensor, out_steps: int) -> torch.Tensor:
    """
    Return the last input frame repeated `out_steps` times.

    Args:
        x: (B, in_steps, H, W) input tensor in [0, 1].
        out_steps: number of future frames to predict.
    Returns:
        (B, out_steps, H, W)
    """
    last = x[:, -1:, :, :]           # (B, 1, H, W)
    return last.expand(-1, out_steps, -1, -1)


# ── Optical flow (Farneback) ─────────────────────────────────────────────────

# Farneback parameters tuned for 1 km/pixel RADOLAN data at 1-hour cadence.
_FB_PARAMS = dict(
    pyr_scale=0.5,
    levels=3,
    winsize=15,
    iterations=3,
    poly_n=5,
    poly_sigma=1.2,
    flags=0,
)


def _to_uint8(frame: np.ndarray) -> np.ndarray:
    """Scale [0,1] float32 frame to uint8 for OpenCV."""
    return (np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8)


def _warp(frame: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """
    Warp `frame` by `flow` using remap.

    flow: (H, W, 2) in pixels (dx, dy).
    """
    h, w = frame.shape[:2]
    map_x, map_y = np.meshgrid(np.arange(w, dtype=np.float32),
                                np.arange(h, dtype=np.float32))
    map_x -= flow[..., 0]
    map_y -= flow[..., 1]
    return cv2.remap(
        frame, map_x, map_y, interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def optical_flow_advection(x: torch.Tensor, out_steps: int) -> torch.Tensor:
    """
    Farneback optical flow advection nowcast.

    Estimates flow between the last two input frames, then iteratively warps
    the most recent frame forward by that flow for each lead step.

    Args:
        x: (B, in_steps, H, W) in [0, 1].
        out_steps: number of future frames.
    Returns:
        (B, out_steps, H, W)
    """
    B, T, H, W = x.shape
    preds = torch.zeros(B, out_steps, H, W, dtype=x.dtype)

    x_np = x.cpu().numpy()

    for b in range(B):
        prev = _to_uint8(x_np[b, -2])
        curr = _to_uint8(x_np[b, -1])
        flow = cv2.calcOpticalFlowFarneback(prev, curr, None, **_FB_PARAMS)

        # flow: (H, W, 2) — displacement from prev to curr in pixels
        current_frame = x_np[b, -1].astype(np.float32)

        for t in range(out_steps):
            warped = _warp(current_frame, flow)
            warped = np.clip(warped, 0.0, 1.0)
            preds[b, t] = torch.from_numpy(warped)
            current_frame = warped
            # Keep accumulating the same flow (constant velocity assumption)

    return preds
