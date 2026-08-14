# NuroTrace - System Memory & Log

## System Context
- **OS:** Artix Linux
- **Hardware:** Ryzen 5 3500U, 8GB RAM (Limited memory, avoid heavy data copies).
- **Goal:** Real-time (low latency) webcam hologram overlay using CPU.

## Architectural Decisions
- We use MediaPipe `tasks.vision` (Object-Oriented API) because it is the current standard.
- We strictly avoid `frame.copy()` inside the main loop to maximize performance on low-end CPUs.
- Dynamic hologram assets are generated programmatically on a smaller canvas (e.g. 200x200) rather than full frame sizes.
- Custom vectorized NumPy alpha blending applied using a boolean mask (`alpha > 0`) to only blend modified pixels, dramatically improving CPU throughput.

## Resolved Bugs & Quirk Log
- **Linux GUI Freeze:** Handled by ensuring `cv2.waitKey(1)` is executed on every iteration of the loop, allowing X11/Wayland to process GUI events properly.
- **MediaPipe tasks.vision Imports:** In MediaPipe 1.0.0, we must load tasks via `mediapipe.tasks.vision` and instantiate `BaseOptions(model_asset_path=...)`.
- **Degenerate Perspective Transforms:** Ensured exactly 4 fingertips are detected and pass the confidence threshold (`extract_anchors` returns `None` as fail-safe if any fingertip is lost, preventing `cv2.getPerspectiveTransform` from throwing an exception and crashing).