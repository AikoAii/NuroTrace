"""
camera.py — Webcam capture initialization and resource management.

Responsibility: Open/release VideoCapture, validate the device index,
and provide a clean interface for frame retrieval.
"""

import cv2


def init_capture(device_index: int = 0, width: int = 640, height: int = 480) -> cv2.VideoCapture:
    """
    Initialize a cv2.VideoCapture with the given device and resolution.

    Args:
        device_index: V4L2 device index (default 0).
        width:  Requested frame width.
        height: Requested frame height.

    Returns:
        An opened cv2.VideoCapture object.

    Raises:
        RuntimeError: If the camera cannot be opened.
    """
    cap = cv2.VideoCapture(device_index)

    if not cap.isOpened():
        raise RuntimeError(
            f"[NuroTrace] Failed to open camera at index {device_index}. "
            "Check that the device exists (ls /dev/video*) and is not in use."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    # Verify the capture is truly delivering frames.
    ret, test_frame = cap.read()
    if not ret or test_frame is None:
        cap.release()
        raise RuntimeError(
            f"[NuroTrace] Camera at index {device_index} opened but returned no frame."
        )

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[NuroTrace] Camera ready: {actual_w}x{actual_h} @ index {device_index}")

    return cap


def release_capture(cap: cv2.VideoCapture) -> None:
    """Safely release camera resources."""
    if cap is not None and cap.isOpened():
        cap.release()
        print("[NuroTrace] Camera released.")
