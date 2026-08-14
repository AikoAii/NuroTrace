# Developer Skills & Core Constraints

## 1. Tech Stack & APIs (CRITICAL)
- **Primary:** Python 3, OpenCV (`cv2`), MediaPipe, NumPy.
- **MediaPipe Rule:** You MUST use the modern `mediapipe.tasks.vision.HandLandmarker` API. Strictly FORBIDDEN to use the legacy `mediapipe.solutions.hands` API (it is deprecated and causes hallucinations).
- **Environment:** Target OS is Linux. Handle `cv2.imshow` and `cv2.waitKey(1)` properly to avoid X11/Wayland window freezing.

## 2. Architecture & Code Quality
- **Modularity:** Single responsibility principle. Keep modules small (e.g., `camera.py`, `tracker.py`, `geometry.py`). Do not write a monolithic `main.py`.
- **Style:** Production-quality but simple Python. Use Type Hints (`-> None`, `-> np.ndarray`). No magic numbers. No deep inheritance. 
- **Error Handling:** Graceful fallbacks. Never crash if a hand disappears or if a camera drops a frame. Release resources (`cap.release()`, `cv2.destroyAllWindows()`) safely.

## 3. Math & Geometry Strict Rules
- **Perspective Transform:** `cv2.getPerspectiveTransform` requires EXACTLY 4 source points and 4 target points. 
- If fewer than 4 fingertips are visible, DO NOT run the transform. Fallback to hiding the overlay or using a simple 2D bounding box. Do NOT hallucinate coordinate values.

## 4. AI Behavior & Vibe
- Output code directly. Minimize conversational filler.
- Do not explain obvious Python syntax. Focus explanations on OpenCV math, performance, or memory constraints.
- Do not invent assets (`.png` files) that don't exist. Use NumPy arrays (e.g., solid color rectangles) as placeholders until the user provides the actual assets.

## 5. Git & Version Control (HUMAN-IN-THE-LOOP)
- **Workflow:** Every time a step in `plan.md` is verified and marked as `[x]`, you MUST automatically propose a Git commit for the changes.
- **Format:** Use strict Semantic Commits (`feat:`, `fix:`, `refactor:`, `docs:`, `chore:`). 
- **Message:** The commit message must concisely summarize the code changes, not just repeat the task name.
- **Rule of Control:** NEVER execute `git commit` or `git push` autonomously. ALWAYS present the complete terminal commands (e.g., `git add . && git commit -m "..."`) in a bash code block and wait for my explicit authorization to execute or proceed.