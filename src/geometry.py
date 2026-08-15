"""
geometry.py — Deformable 8-point prism topology and rendering.

Responsibility: Map 8 tracked fingertips directly to 8 vertices of a deformable
prism structure and render filled faces + edges.  No idealization or normalization.

Vertex layout:
    L0..L3 = Left Hand  (Thumb, Index, Middle, Ring)
    R0..R3 = Right Hand (Thumb, Index, Middle, Ring)

Topology (6 faces, 12 edges, 8 vertices):
    Left   = L0 L1 L2 L3
    Right  = R0 R1 R2 R3
    Side 1 = L0 R0 R1 L1
    Side 2 = L1 R1 R2 L2
    Side 3 = L2 R2 R3 L3
    Side 4 = L3 R3 R0 L0
"""

from __future__ import annotations

import numpy as np
import cv2

# Vertex indices:
#   0=L0  1=L1  2=L2  3=L3
#   4=R0  5=R1  6=R2  7=R3

# Face definitions: (name, vertex_indices, BGR color)
FACES = [
    ("left",   [0, 1, 2, 3], (180, 105, 255)),  # Pink
    ("right",  [4, 5, 6, 7], (50, 205, 50)),     # Hijau
    ("side1",  [0, 4, 5, 1], (0, 215, 255)),     # Kuning
    ("side2",  [1, 5, 6, 2], (220, 20, 60)),     # Biru
    ("side3",  [2, 6, 7, 3], (0, 140, 255)),     # Oranye
    ("side4",  [3, 7, 4, 0], (128, 0, 128)),     # Ungu
]


EDGES = [
    # Left facecl
    (0, 1), (1, 2), (2, 3), (3, 0),
    # Right face
    (4, 5), (5, 6), (6, 7), (7, 4),
    # Depth connections (L→R per finger)
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def map_fingers_to_prism(
    left_pts: list[np.ndarray],
    right_pts: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Directly map the 8 fingertip positions to the 8 prism vertices.

    left_pts order:  [Thumb, Index, Middle, Ring]  → L0, L1, L2, L3
    right_pts order: [Thumb, Index, Middle, Ring]  → R0, R1, R2, R3

    Returns:
        projected: (8, 2) int32 pixel coordinates.
        depths:    (8,) float32 Z values (used for face sorting).
    """
    vertices = np.zeros((8, 3), dtype=np.float32)

    # Left hand → vertices 0..3
    for i in range(4):
        vertices[i] = left_pts[i]

    # Right hand → vertices 4..7
    for i in range(4):
        vertices[4 + i] = right_pts[i]

    projected = vertices[:, :2].copy()
    depths = vertices[:, 2].copy()

    return projected, depths


def draw_prism(
    frame: np.ndarray,
    projected_pts: np.ndarray,
    depths: np.ndarray,
    alpha: float = 0.40,
) -> None:
    """
    Render the 6 filled faces sorted by depth (Painter's Algorithm),
    then draw the 12 wireframe edges on top.  All in-place.

    Args:
        frame:         BGR destination frame (modified in-place).
        projected_pts: (8, 2) 2D coordinates of vertices.
        depths:        (8,) Z-depth per vertex.
        alpha:         Face fill opacity.
    """
    overlay = np.zeros_like(frame)

    # 1. Sort faces back-to-front by average vertex depth (descending = furthest first)
    sorted_faces = sorted(
        FACES,
        key=lambda f: float(np.mean(depths[f[1]])),
        reverse=True,
    )

    # 2. Draw filled faces onto the overlay buffer
    for _name, indices, color in sorted_faces:
        pts = projected_pts[indices].astype(np.int32)
        cv2.fillConvexPoly(overlay, pts, color)

    # 3. Blend faces onto the live frame
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

    # 4. Draw edges (bright white, anti-aliased)
    edge_color = (255, 255, 255)
    for i1, i2 in EDGES:
        pt1 = tuple(projected_pts[i1].astype(np.int32))
        pt2 = tuple(projected_pts[i2].astype(np.int32))
        cv2.line(frame, pt1, pt2, edge_color, 2, cv2.LINE_AA)
