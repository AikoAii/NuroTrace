"""
main.py — Core runtime loop for NuroTrace.

Responsibility: Fetch frames, compute/draw FPS, display output,
and handle clean shutdown via 'q' key.
"""

import time

import cv2

from camera import init_capture, release_capture

# ── Constants ─────────────────────────────────────────────────
WINDOW_NAME = "NuroTrace"
FONT = cv2.FONT_HERSHEY_SIMPLEX
FPS_COLOR = (0, 255, 200)   # Cyan-green, high visibility on any scene.
FPS_POS = (10, 30)
FPS_SCALE = 0.7
FPS_THICKNESS = 2


def run() -> None:
    """Main application loop."""

    cap = init_capture(device_index=0, width=640, height=480)

    prev_time = time.perf_counter()
    fps = 0.0

    print(f"[NuroTrace] Running. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()

            if not ret or frame is None:
                print("[NuroTrace] Lost camera feed. Exiting.")
                break

            # ── FPS calculation (wall-clock delta) ────────────
            curr_time = time.perf_counter()
            delta = curr_time - prev_time
            prev_time = curr_time
            if delta > 0:
                fps = 1.0 / delta

            # ── Draw FPS directly on the captured frame ──────
            # No frame.copy() — we draw in-place to save memory.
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

    finally:
        release_capture(cap)
        cv2.destroyAllWindows()
        # Extra waitKey to ensure the window actually closes on Linux.
        cv2.waitKey(1)
        print("[NuroTrace] Shutdown complete.")


if __name__ == "__main__":
    run()
