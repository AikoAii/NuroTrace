"""
anchors.py — Two-hand Holo Motion anchor extraction and fail-safe handling.

Responsibility: Redefine the 4 anchor points based on Left and Right hands:
- Top-Left (TL): Left Hand Index Tip (8)
- Top-Right (TR): Right Hand Index Tip (8)
- Bottom-Right (BR): Right Hand Thumb Tip (4)
- Bottom-Left (BL): Left Hand Thumb Tip (4)
"""

from __future__ import annotations

# Landmark indices
THUMB_TIP = 4
INDEX_TIP = 8

# Minimum visibility/presence threshold.
_MIN_PRESENCE = 0.5


def extract_two_hand_anchors(
    result,
    frame_w: int,
    frame_h: int,
    min_presence: float = _MIN_PRESENCE,
) -> list[tuple[int, int]] | None:
    """
    Extract 4-point anchors from Left and Right hand landmarks.

    Order of returned corners (clockwise for warpPerspective):
    [Top-Left, Top-Right, Bottom-Right, Bottom-Left]

    Top-Left:     Left Hand Index (8)
    Top-Right:    Right Hand Index (8)
    Bottom-Right: Right Hand Thumb (4)
    Bottom-Left:  Left Hand Thumb (4)

    Returns:
        List of exactly 4 (x, y) pixel coordinates, or None if either hand is
        missing or landmark presence is too low.
    """
    # Fail-safe: We need at least 2 hands detected to form a quad.
    if not result.hand_landmarks or len(result.hand_landmarks) < 2:
        return None

    left_hand_lms = None
    right_hand_lms = None

    # Identify hands based on MediaPipe handedness classification
    for i, hand_lms in enumerate(result.hand_landmarks):
        if i >= len(result.handedness) or not result.handedness[i]:
            continue

        hand_type = result.handedness[i][0].category_name

        if hand_type == "Left":
            left_hand_lms = hand_lms
        elif hand_type == "Right":
            right_hand_lms = hand_lms

    # Both hands must be detected
    if left_hand_lms is None or right_hand_lms is None:
        return None

    # Helper to validate and convert a landmark to pixel coords
    def get_pixel_coords(lm) -> tuple[int, int] | None:
        presence = getattr(lm, "presence", None)
        if presence is not None and presence < min_presence:
            return None
        return int(lm.x * frame_w), int(lm.y * frame_h)

    # Extract the 4 required points
    tl = get_pixel_coords(left_hand_lms[INDEX_TIP])
    tr = get_pixel_coords(right_hand_lms[INDEX_TIP])
    br = get_pixel_coords(right_hand_lms[THUMB_TIP])
    bl = get_pixel_coords(left_hand_lms[THUMB_TIP])

    # If any required point is invalid/unreliable, return None
    if tl is None or tr is None or br is None or bl is None:
        return None

    return [tl, tr, br, bl]
