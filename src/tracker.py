"""
tracker.py — MediaPipe HandLandmarker wrapper (tasks.vision API).

Responsibility: Load the model ONCE, process frames, and return
raw landmark results. No drawing or coordinate conversion here —
single responsibility principle.
"""

import os

import mediapipe as mp

# ── Type aliases for readability ──────────────────────────────
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
BaseOptions = mp.tasks.BaseOptions
RunningMode = mp.tasks.vision.RunningMode

# Default model path (relative to project root).
_DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models",
    "hand_landmarker.task",
)


def create_landmarker(
    model_path: str | None = None,
    num_hands: int = 1,
    min_detection_confidence: float = 0.5,
    min_presence_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> HandLandmarker:
    """
    Create and return a HandLandmarker instance in VIDEO mode.

    VIDEO mode is chosen over IMAGE because sequential frames benefit
    from MediaPipe's internal tracking (temporal smoothing), and over
    LIVE_STREAM because synchronous return values are simpler to
    integrate into a single-threaded main loop.

    Args:
        model_path:               Path to hand_landmarker.task file.
        num_hands:                Max hands to detect (1 keeps it fast).
        min_detection_confidence: Threshold for initial detection.
        min_presence_confidence:  Threshold for hand-presence score.
        min_tracking_confidence:  Threshold for frame-to-frame tracking.

    Returns:
        A ready-to-use HandLandmarker instance.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    resolved_path = model_path or _DEFAULT_MODEL_PATH

    if not os.path.isfile(resolved_path):
        raise FileNotFoundError(
            f"[NuroTrace] Model not found at '{resolved_path}'. "
            "Download it with:\n"
            "  curl -L -o models/hand_landmarker.task "
            "https://storage.googleapis.com/mediapipe-models/"
            "hand_landmarker/hand_landmarker/float16/latest/"
            "hand_landmarker.task"
        )

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=resolved_path),
        running_mode=RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=min_detection_confidence,
        min_hand_presence_confidence=min_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )

    landmarker = HandLandmarker.create_from_options(options)
    print(f"[NuroTrace] HandLandmarker loaded: {os.path.basename(resolved_path)}")
    return landmarker


def detect(
    landmarker: HandLandmarker,
    rgb_frame,
    timestamp_ms: int,
) -> HandLandmarkerResult:
    """
    Run hand detection on a single RGB frame.

    Args:
        landmarker:    The HandLandmarker instance (created once).
        rgb_frame:     NumPy array in RGB format (H, W, 3), uint8.
        timestamp_ms:  Monotonically increasing timestamp in ms.

    Returns:
        HandLandmarkerResult with .hand_landmarks (list of lists of
        NormalizedLandmark) and .handedness.
    """
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    return landmarker.detect_for_video(mp_image, timestamp_ms)
