"""
main.py — Core runtime loop for NuroTrace.

Responsibility: Fetch frames, run hand tracking, draw debug landmarks,
compute/display FPS, and handle clean shutdown via 'q' key.
"""

import time

import cv2
import numpy as np

from camera import init_capture, release_capture
from tracker import create_landmarker, detect
from anchors import extract_two_hand_anchors
from geometry import create_placeholder, draw_quad, warp_overlay

# ── Constants ─────────────────────────────────────────────────
WINDOW_NAME = "NuroTrace"
FONT = cv2.FONT_HERSHEY_SIMPLEX
FPS_COLOR = (0, 255, 200)   # Cyan-green, high visibility on any scene.
FPS_POS = (10, 30)
FPS_SCALE = 0.7
FPS_THICKNESS = 2

# Debug landmark rendering.
LANDMARK_RADIUS = 4
LANDMARK_COLOR = (0, 255, 0)       # Green dots for all 21 landmarks.
LANDMARK_THICKNESS = -1            # Filled circle.
CONNECTION_COLOR = (200, 200, 200) # Light grey for skeleton lines.
CONNECTION_THICKNESS = 1

# Anchor (fingertip) rendering — visually distinct from debug landmarks.
ANCHOR_RADIUS = 8
ANCHOR_COLOR = (255, 0, 255)       # Magenta — stands out from green.
ANCHOR_THICKNESS = -1              # Filled circle.
ANCHOR_LABEL_COLOR = (255, 255, 255)
ANCHOR_NAMES = ["TL", "TR", "BR", "BL"]

# MediaPipe hand skeleton connections (21 landmarks, 0-indexed).
# Defined here to avoid importing mediapipe drawing utils.
HAND_CONNECTIONS = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm base
    (5, 9), (9, 13), (13, 17),
]


def _landmarks_to_pixels(landmarks, frame_w: int, frame_h: int) -> list[tuple[int, int]]:
    """
    Convert normalized MediaPipe landmarks to pixel coordinates.

    Args:
        landmarks: List of NormalizedLandmark (x, y in [0,1]).
        frame_w:   Frame width in pixels.
        frame_h:   Frame height in pixels.

    Returns:
        List of (px_x, px_y) integer tuples, one per landmark.
    """
    return [
        (int(lm.x * frame_w), int(lm.y * frame_h))
        for lm in landmarks
    ]


def _draw_landmarks(frame, pixel_coords: list[tuple[int, int]]) -> None:
    """
    Draw debug skeleton and landmark dots on the frame in-place.

    Args:
        frame:        BGR image (modified in-place, no copy).
        pixel_coords: List of 21 (x, y) pixel coordinate tuples.
    """
    # Draw connections first (behind dots).
    for start_idx, end_idx in HAND_CONNECTIONS:
        if start_idx < len(pixel_coords) and end_idx < len(pixel_coords):
            cv2.line(
                frame,
                pixel_coords[start_idx],
                pixel_coords[end_idx],
                CONNECTION_COLOR,
                CONNECTION_THICKNESS,
                cv2.LINE_AA,
            )

    # Draw landmark dots on top.
    for px, py in pixel_coords:
        cv2.circle(frame, (px, py), LANDMARK_RADIUS, LANDMARK_COLOR, LANDMARK_THICKNESS, cv2.LINE_AA)


def run() -> None:
    """Main application loop."""

    cap = init_capture(device_index=0, width=640, height=480)
    landmarker = create_landmarker(num_hands=2)

    # Create the placeholder overlay ONCE (not per-frame).
    placeholder = create_placeholder()
    print(f"[NuroTrace] Placeholder: {placeholder.shape} BGRA")

    prev_time = time.perf_counter()
    fps = 0.0
    frame_count = 0

    print(f"[NuroTrace] Running. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()

            if not ret or frame is None:
                print("[NuroTrace] Lost camera feed. Exiting.")
                break

            frame_h, frame_w = frame.shape[:2]

            # ── Hand tracking ─────────────────────────────────
            # Convert BGR -> RGB for MediaPipe (no extra copy:
            # cvtColor allocates a new array but we need it anyway).
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Monotonically increasing timestamp (ms).
            timestamp_ms = int(time.perf_counter() * 1000)
            result = detect(landmarker, rgb_frame, timestamp_ms)

            # ── Draw debug landmarks ──────────────────────────
            if result.hand_landmarks:
                for hand_lms in result.hand_landmarks:
                    pixel_coords = _landmarks_to_pixels(hand_lms, frame_w, frame_h)
                    _draw_landmarks(frame, pixel_coords)

                # ── Extract Two-Hand Holo Motion Anchors ───────
                anchors = extract_two_hand_anchors(result, frame_w, frame_h)

                if anchors is not None:
                    # Draw hologram quad outline + warp perspective overlay.
                    draw_quad(frame, anchors)
                    warp_overlay(frame, placeholder, anchors)

                    # Draw anchor points (larger, magenta) on top.
                    for i, (ax, ay) in enumerate(anchors):
                        cv2.circle(
                            frame, (ax, ay),
                            ANCHOR_RADIUS, ANCHOR_COLOR,
                            ANCHOR_THICKNESS, cv2.LINE_AA,
                        )
                        # Label each anchor.
                        cv2.putText(
                            frame, ANCHOR_NAMES[i],
                            (ax + 10, ay - 5),
                            FONT, 0.4, ANCHOR_LABEL_COLOR,
                            1, cv2.LINE_AA,
                        )

            # ── FPS calculation (wall-clock delta) ────────────
            curr_time = time.perf_counter()
            delta = curr_time - prev_time
            prev_time = curr_time
            if delta > 0:
                fps = 1.0 / delta

            # ── Draw FPS directly on the captured frame ──────
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                FPS_POS,
                FONT,
                FPS_SCALE,
                FPS_COLOR,
                FPS_THICKNESS,
                cv2.LINE_AA,
            )

            # ── Display ──────────────────────────────────────
            cv2.imshow(WINDOW_NAME, frame)

            # CRITICAL (Linux): waitKey must be called every iteration
            # to let X11/Wayland process GUI events — prevents freeze.
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("[NuroTrace] 'q' pressed. Shutting down.")
                break

            frame_count += 1

    finally:
        landmarker.close()
        release_capture(cap)
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        print(f"[NuroTrace] Shutdown complete. Processed {frame_count} frames.")


if __name__ == "__main__":
    run()
