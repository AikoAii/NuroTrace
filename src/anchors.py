"""
anchors.py — Fingertip anchor extraction and fail-safe handling.

Responsibility: Given a list of 21 hand landmarks, isolate the 4 target
fingertip landmarks (Index, Middle, Ring, Pinky), convert them to pixel
coordinates, and handle the case where fewer than 4 are usable.
"""

from __future__ import annotations

# ── Target landmark indices (MediaPipe 21-point hand model) ───
# See: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker
FINGERTIP_INDICES = {
    "index":  8,
    "middle": 12,
    "ring":   16,
    "pinky":  20,
}

# Minimum visibility/presence threshold.  Landmarks below this are
# considered unreliable and excluded from the anchor set.
_MIN_PRESENCE = 0.5


def extract_anchors(
    landmarks,
    frame_w: int,
    frame_h: int,
    min_presence: float = _MIN_PRESENCE,
) -> list[tuple[int, int]] | None:
    """
    Extract the 4 fingertip anchor points as pixel coordinates.

    Args:
        landmarks:    A single hand's list of NormalizedLandmark (len 21).
        frame_w:      Frame width in pixels.
        frame_h:      Frame height in pixels.
        min_presence: Minimum `presence` score to accept a landmark.
                      Set to 0.0 to accept all landmarks unconditionally.

    Returns:
        A list of exactly 4 (px_x, px_y) tuples in the order
        [index, middle, ring, pinky], or **None** if fewer than 4
        fingertips pass the presence threshold.

        Returning None is the fail-safe: callers must NOT attempt
        perspective transforms with < 4 points (would crash
        cv2.getPerspectiveTransform).
    """
    if len(landmarks) < 21:
        return None

    anchors: list[tuple[int, int]] = []

    for name, idx in FINGERTIP_INDICES.items():
        lm = landmarks[idx]

        # Check presence if the field is available and non-None.
        presence = getattr(lm, "presence", None)
        if presence is not None and presence < min_presence:
            # This fingertip is not reliably visible.
            return None

        px_x = int(lm.x * frame_w)
        px_y = int(lm.y * frame_h)
        anchors.append((px_x, px_y))

    # Sanity: we must have exactly 4 points.
    assert len(anchors) == 4, f"Expected 4 anchors, got {len(anchors)}"
    return anchors
