"""
geometry.py — Polygon drawing and 3D foldable perspective mesh warping.

Responsibility: Draw the connecting quad, split the quad into Left/Right
sub-quads to simulate a 3D crease fold, and generate the hologram mesh.
"""

from __future__ import annotations

import numpy as np
import cv2

# ── Placeholder image settings ────────────────────────────────
_PLACEHOLDER_SIZE = 240  # Slightly larger for better grid line definition.


def create_placeholder(size: int = _PLACEHOLDER_SIZE) -> np.ndarray:
    """
    Generate a vibrant neon BGR+Alpha placeholder image with 3D folding shading,
    fine grid lines, scanlines, and glowing corner reticles.

    This is a NumPy-generated asset — no external .png files.

    Args:
        size: Width and height of the square image in pixels.

    Returns:
        A (size, size, 4) uint8 BGRA NumPy array.
    """
    img = np.zeros((size, size, 4), dtype=np.uint8)

    # 1. Base Fill: Vibrant Neon Cyan/Blue (BGR: 255, 190, 0)
    # Start with transparent cyan base
    img[:, :] = (255, 190, 0, 90)  # ~35% base opacity

    # 2. 3D Folding Crease Shading:
    # Smooth darkening gradient towards the center fold line (x = size // 2)
    mid = size // 2
    for x in range(size):
        dist_to_center = abs(x - mid)
        # Factor drops from 1.0 (at edges) to 0.55 (at center crease)
        factor = 0.55 + 0.45 * (dist_to_center / mid)
        img[:, x, :3] = (img[:, x, :3] * factor).astype(np.uint8)
        img[:, x, 3] = (img[:, x, 3] * factor).astype(np.uint8)

    # 3. Fine Grid Lines (every 30 pixels)
    grid_color = (255, 235, 150, 45)  # Light cyan-white, low opacity
    for i in range(30, size, 30):
        # Horizontal
        cv2.line(img, (0, i), (size, i), grid_color, 1, cv2.LINE_AA)
        # Vertical
        cv2.line(img, (i, 0), (i, size), grid_color, 1, cv2.LINE_AA)

    # 4. Scanlines (every 4th row)
    img[::4, :, 3] = (img[::4, :, 3] * 0.4).astype(np.uint8)

    # 5. Glowing Neon Outline (thick soft border + sharp inner border)
    # Soft outer glow (cyan, thickness=4, low alpha)
    cv2.rectangle(img, (2, 2), (size - 3, size - 3), (255, 190, 0, 75), 4, cv2.LINE_AA)
    # Sharp inner border (bright white-cyan, thickness=1, high alpha)
    cv2.rectangle(img, (2, 2), (size - 3, size - 3), (255, 255, 180, 210), 1, cv2.LINE_AA)

    # 6. Futuristic Decorative Elements (Corner Reticles)
    c_len = 15
    # TL
    cv2.line(img, (0, 0), (c_len, 0), (255, 255, 255, 230), 2)
    cv2.line(img, (0, 0), (0, c_len), (255, 255, 255, 230), 2)
    # TR
    cv2.line(img, (size - 1, 0), (size - 1 - c_len, 0), (255, 255, 255, 230), 2)
    cv2.line(img, (size - 1, 0), (size - 1, c_len), (255, 255, 255, 230), 2)
    # BL
    cv2.line(img, (0, size - 1), (c_len, size - 1), (255, 255, 255, 230), 2)
    cv2.line(img, (0, size - 1), (0, size - 1 - c_len), (255, 255, 255, 230), 2)
    # BR
    cv2.line(img, (size - 1, size - 1), (size - 1 - c_len, size - 1), (255, 255, 255, 230), 2)
    cv2.line(img, (size - 1, size - 1), (size - 1, size - 1 - c_len), (255, 255, 255, 230), 2)

    return img


def draw_quad(
    frame: np.ndarray,
    anchors: list[tuple[int, int]],
    color: tuple[int, int, int] = (255, 190, 0),
    thickness: int = 1,
) -> None:
    """
    Draw a closed 4-sided polygon connecting the anchors, in-place.

    Args:
        frame:     BGR image (modified in-place).
        anchors:   Exactly 4 (x, y) pixel coordinate tuples.
        color:     BGR line color (cyan).
        thickness: Line thickness in pixels.
    """
    pts = np.array(anchors, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)


def warp_mesh_foldable(
    frame: np.ndarray,
    placeholder: np.ndarray,
    anchors: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Split the 4-point anchors into Left and Right sub-quads to simulate a
    3D folding screen mesh. Warps the respective halves of the placeholder,
    combines them, and returns the full warped BGRA image plus a binary boundary mask.

    The 4 anchors map to the corners:
        anchors[0] (TL) = Left Hand Index
        anchors[1] (TR) = Right Hand Index
        anchors[2] (BR) = Right Hand Thumb
        anchors[3] (BL) = Left Hand Thumb

    Args:
        frame:       BGR destination frame (used for shape reference).
        placeholder: BGRA source image.
        anchors:     Exactly 4 (x, y) pixel coordinate tuples.

    Returns:
        A tuple of:
          - warped_full (H, W, 4) BGRA NumPy array.
          - poly_mask (H, W) uint8 binary mask of the boundary quad.
    """
    fh, fw = frame.shape[:2]
    ph, pw = placeholder.shape[:2]

    tl, tr, br, bl = anchors

    # Calculate midpoints for the central fold line
    m_top = (int((tl[0] + tr[0]) / 2), int((tl[1] + tr[1]) / 2))
    m_bot = (int((bl[0] + br[0]) / 2), int((bl[1] + br[1]) / 2))

    # ── Left Half Warping ─────────────────────────────────────
    # Source: Left half of placeholder (X: 0 -> pw//2)
    src_pts_left = np.array(
        [[0, 0], [pw // 2, 0], [pw // 2, ph - 1], [0, ph - 1]],
        dtype=np.float32,
    )
    # Destination: [tl, m_top, m_bot, bl]
    dst_pts_left = np.array([tl, m_top, m_bot, bl], dtype=np.float32)

    M_left = cv2.getPerspectiveTransform(src_pts_left, dst_pts_left)
    warped_left = cv2.warpPerspective(
        placeholder[:, : pw // 2],
        M_left,
        (fw, fh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    # ── Right Half Warping ────────────────────────────────────
    # Source: Right half of placeholder (X: pw//2 -> pw)
    src_pts_right = np.array(
        [[pw // 2, 0], [pw - 1, 0], [pw - 1, ph - 1], [pw // 2, ph - 1]],
        dtype=np.float32,
    )
    # Destination: [m_top, tr, br, m_bot]
    dst_pts_right = np.array([m_top, tr, br, m_bot], dtype=np.float32)

    M_right = cv2.getPerspectiveTransform(src_pts_right, dst_pts_right)
    warped_right = cv2.warpPerspective(
        placeholder[:, pw // 2 :],
        M_right,
        (fw, fh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    # Combine the warped halves using element-wise maximum
    warped_full = cv2.max(warped_left, warped_right)

    # Create precise binary mask of the outer quad boundary
    poly_mask = np.zeros((fh, fw), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [np.array(anchors, dtype=np.int32)], 255)

    return warped_full, poly_mask
