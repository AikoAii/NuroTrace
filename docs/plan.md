# HoloTrack - Execution Plan

## ⚠️ AI INSTRUCTIONS (CRITICAL)
1. Read this file before executing any task.
2. Execute ONLY ONE incomplete step (`[ ]`) at a time. Never jump ahead.
3. After providing the code for a step, ask the user to test it.
4. If the user confirms success, internally mark the step as `[x]` and proceed to the next step ONLY when instructed.

---

## Phase 1: Camera & Runtime Loop
- [ ] 1.1 Create `src/camera.py` with a class/function to initialize `cv2.VideoCapture`.
      - *Verification:* Returns a valid capture object and handles invalid indices safely.
- [ ] 1.2 Create `src/main.py` to run the core `while` loop, fetch frames, and display them.
      - *Verification:* Script runs, opens a window, and exits cleanly on 'q'.
- [ ] 1.3 Add FPS calculation and display it on the frame.
      - *Verification:* FPS is visible in the corner and stable (~30 FPS).

## Phase 2: Hand Tracking Integration
- [ ] 2.1 Create `src/tracker.py` and initialize MediaPipe `HandLandmarker` (using `tasks.vision`). Load model efficiently (run once, not in loop).
      - *Verification:* Model loads without errors. Use a dummy model path if needed, but structure the loading logic correctly.
- [ ] 2.2 Integrate the tracker into `main.py` loop. Convert OpenCV BGR frame to RGB for MediaPipe, then process it.
      - *Verification:* Script runs without crashing, processing frames through the model.
- [ ] 2.3 Extract the 21 landmarks and draw raw debug points on the OpenCV frame.
      - *Verification:* Hand movements are tracked with visible dots on screen.

## Phase 3: Anchors & Fingertips
- [ ] 3.1 Create `src/anchors.py`. Extract specific fingertips (Index: 8, Middle: 12, Ring: 16, Pinky: 20) and convert normalized coordinates to pixel coordinates.
      - *Verification:* Only the 4 specific fingertips are highlighted with a distinct color.
- [ ] 3.2 Implement a missing-point fail-safe. If a finger is hidden, return `None` or a safe flag, do not crash.
      - *Verification:* Hiding one finger does not crash the loop.

## Phase 4: Geometry & Polygon
- [ ] 4.1 Create `src/geometry.py`. Use the 4 fingertip pixel coordinates to draw a connecting polygon (Lines/Quad).
      - *Verification:* A dynamic 4-sided shape connects the fingertips.
- [ ] 4.2 Implement `cv2.getPerspectiveTransform` and `cv2.warpPerspective` using a placeholder NumPy image (e.g., a cyan semi-transparent block) mapped to the 4 fingertips.
      - *Verification:* The placeholder block wraps and transforms matching the hand's perspective.

## Phase 5: Hologram Polish (Pending)
- [ ] 5.1 Implement Alpha Blending compositing.
- [ ] 5.2 Add optional effects (glow/scanlines).