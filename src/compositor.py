"""
compositor.py — High-performance alpha blending compositor.

Responsibility: Efficiently blend warped hologram frames onto the webcam stream
using NumPy array slicing and boolean masks.
"""

from __future__ import annotations

import numpy as np


def blend_hologram(
    frame: np.ndarray,
    warped_bgra: np.ndarray,
    dest_poly_mask: np.ndarray | None = None,
) -> None:
    """
    Composite the warped BGRA hologram onto the BGR frame in-place.

    Uses a vectorized NumPy implementation restricted to modified pixels to
    prevent redundant frame copies and maintain high FPS on the CPU.

    Args:
        frame:          The destination frame, BGR format (H, W, 3) (modified in-place).
        warped_bgra:    The warped source frame, BGRA format (H, W, 4).
        dest_poly_mask: Optional binary mask (H, W) where 255 indicates the polygon
                        interior. Restricts rendering to avoid edge pixel leakage.
    """
    # Convert alpha channel to float in the range [0.0, 1.0]
    alpha = warped_bgra[:, :, 3].astype(np.float32) / 255.0

    # Constrain alpha using the polygon mask to prevent interpolation artifacts
    # from leaking past the hand boundaries.
    if dest_poly_mask is not None:
        alpha *= (dest_poly_mask / 255.0)

    # Boolean mask: process only pixels that contribute visually AND are inside the polygon ROI
    if dest_poly_mask is not None:
        mask = (alpha > 0.005) & (dest_poly_mask > 0)
    else:
        mask = alpha > 0.005

    if not np.any(mask):
        return

    # Extract 3-channel alpha for broadcasting over color channels
    alpha_3ch = alpha[mask, np.newaxis]

    # Vectorized alpha blending on the active sub-region
    frame[mask] = (
        warped_bgra[mask, :3].astype(np.float32) * alpha_3ch
        + frame[mask].astype(np.float32) * (1.0 - alpha_3ch)
    ).astype(np.uint8)
