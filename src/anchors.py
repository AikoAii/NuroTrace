"""
anchors.py — 8-point fingertip anchor extraction for Left and Right hands.

Responsibility: Extract 8 fingertip landmarks (Thumb=4, Index=8, Middle=12, Ring=16)
from both hands to control the 3D perspective cube.
"""

from __future__ import annotations

import numpy as np

# Landmark indices to extract
CUBE_LMS = [4, 8, 12, 16]  # Thumb, Index, Middle, Ring
_MIN_PRESENCE = 0.5


def extract_cube_anchors(
    result,
    frame_w: int,
    frame_h: int,
    min_presence: float = _MIN_PRESENCE,
) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
    """
    Extract 8 control points (Thumb, Index, Middle, Ring) for Left and Right hands.

    Args:
        result:       HandLandmarkerResult.
        frame_w:      Frame width.
        frame_h:      Frame height.
        min_presence: Presence threshold.

    Returns:
        Tuple of (left_pts, right_pts) where each list contains 4 numpy arrays
        representing [x, y, z] coordinates in pixel scale, or None if hands are missing.
    """
    if not result.hand_landmarks or len(result.hand_landmarks) < 2:
        return None

    left_lms = None
    right_lms = None

    # Identify hands based on MediaPipe handedness classification
    for i, hand_lms in enumerate(result.hand_landmarks):
        if i >= len(result.handedness) or not result.handedness[i]:
            continue

        hand_type = result.handedness[i][0].category_name

        if hand_type == "Left":
            left_lms = hand_lms
        elif hand_type == "Right":
            right_lms = hand_lms

    # Both hands must be detected to form a valid 8-point system
    if left_lms is None or right_lms is None:
        return None

    def get_points(lms) -> list[np.ndarray] | None:
        pts = []
        for idx in CUBE_LMS:
            lm = lms[idx]
            presence = getattr(lm, "presence", None)
            if presence is not None and presence < min_presence:
                return None
            # Scale coordinates relative to pixel frame (Z scaled by width for aspect ratio)
            pts.append(np.array([lm.x * frame_w, lm.y * frame_h, lm.z * frame_w], dtype=np.float32))
        return pts

    left_pts = get_points(left_lms)
    right_pts = get_points(right_lms)

    if left_pts is None or right_pts is None:
        return None

    return left_pts, right_pts
