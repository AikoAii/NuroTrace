# HoloTrack - System Memory & Log

## System Context
- **OS:** Artix Linux
- **Hardware:** Ryzen 5 3500U, 8GB RAM (Limited memory, avoid heavy data copies).
- **Goal:** Real-time (low latency) webcam hologram overlay using CPU.

## Architectural Decisions
- We use MediaPipe `tasks.vision` (Object-Oriented API) because it is the current standard.
- We strictly avoid `frame.copy()` inside the main loop unless absolutely necessary for alpha blending.

## Resolved Bugs & Quirk Log
*(AI will log specific Linux or OpenCV bugs encountered during development here)*
- [Initial Entry] Linux GUI freeze prevention: Ensure `cv2.waitKey(1)` is called every frame to give X11/Wayland time to process GUI events.