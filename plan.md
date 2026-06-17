# Guitar Fret Detection — Computer Vision Project Plan

> **Purpose:** A step-by-step implementation blueprint for an agentic coding tool. Each phase is self-contained, has clear inputs/outputs, defined acceptance criteria, and explicit file targets. Phases build on each other; do not skip ahead.

---

## Project Overview

**Goal:** A real-time computer vision system that ingests a webcam feed of a guitarist's fretting hand and outputs the (string, fret) position of each pressed finger, plus the chord name when applicable.

**Primary Stack:** Python 3.11+, OpenCV, MediaPipe, NumPy, PyTorch (later phases)

**Repository Structure (build toward this):**
```
guitar-fret-cv/
├── README.md
├── requirements.txt
├── config/
│   └── calibration.json          # Saved fretboard calibration data
├── src/
│   ├── __init__.py
│   ├── capture.py                # Video capture abstraction
│   ├── fretboard.py              # Fretboard detection & grid
│   ├── hands.py                  # Hand landmark detection
│   ├── mapper.py                 # Coordinate → (string, fret) mapping
│   ├── smoother.py               # Temporal smoothing
│   ├── chord_lookup.py           # Finger position → chord name
│   └── overlay.py                # Drawing / HUD rendering
├── calibration/
│   └── calibrate.py              # One-time fretboard calibration tool
├── tests/
│   ├── test_fretboard.py
│   ├── test_mapper.py
│   └── fixtures/                 # Static test images
└── main.py                       # Entry point
```

---

## Phase 0 — Project Scaffolding & Environment

**Objective:** Create the project skeleton, verify all dependencies install cleanly, and confirm the webcam pipeline runs end-to-end before any CV logic is written.

### 0.1 — Dependency Setup

Create `requirements.txt`:
```
opencv-python==4.9.0.80
mediapipe==0.10.11
numpy==1.26.4
torch==2.2.2
torchvision==0.17.2
scikit-learn==1.4.2
scipy==1.13.0
Pillow==10.3.0
pydantic==2.7.1
pytest==8.2.0
```

### 0.2 — Project Skeleton

- Create all directories and empty `__init__.py` files as per the structure above
- Create a `README.md` with project description, setup instructions, and usage
- Create a `.gitignore` appropriate for Python + model weights

### 0.3 — Baseline Webcam Loop (`src/capture.py`)

Implement a `VideoCapture` class that:
- Opens the default webcam (index 0) or a file path passed as argument
- Exposes a `read()` method returning `(success: bool, frame: np.ndarray)`
- Exposes a `release()` method and supports use as a context manager (`__enter__`/`__exit__`)
- Flips the frame horizontally (mirror mode) by default — configurable
- Resizes to a target resolution (default: 1280×720) on read

### 0.4 — Entry Point (`main.py`)

Implement a minimal `main.py` that:
- Instantiates `VideoCapture`
- Runs a `while True` loop: read frame → display with `cv2.imshow` → exit on `q` key
- Prints FPS to the terminal every 30 frames using `time.perf_counter`
- Catches `KeyboardInterrupt` gracefully

### Acceptance Criteria — Phase 0
- [ ] `pip install -r requirements.txt` completes with no errors
- [ ] `python main.py` opens a live webcam window with mirrored video
- [ ] FPS prints to terminal; should exceed 25 FPS on any modern machine
- [ ] `q` key exits cleanly with no unclosed resource warnings

---

## Phase 1 — Hand Landmark Detection

**Objective:** Integrate MediaPipe Hands to detect and visualize all 21 hand landmarks in real time. Understand the landmark coordinate system before any fret mapping logic is written.

### 1.1 — Hand Detector Class (`src/hands.py`)

Implement a `HandDetector` class wrapping `mediapipe.solutions.hands.Hands` with:

**Constructor parameters:**
- `max_hands: int = 1` — detect only the fretting hand
- `min_detection_confidence: float = 0.7`
- `min_tracking_confidence: float = 0.5`
- `model_complexity: int = 1`

**Methods:**
- `detect(frame: np.ndarray) -> HandResult | None` — runs inference on the frame, returns structured result or `None` if no hand found
- `close()` — releases MediaPipe resources

**`HandResult` dataclass** (define in `src/hands.py`):
```python
@dataclass
class HandResult:
    landmarks: np.ndarray          # shape (21, 3) — x, y, z in normalized [0,1] coords
    landmarks_px: np.ndarray       # shape (21, 2) — x, y in pixel coords for current frame
    handedness: str                # "Left" or "Right"
    confidence: float
```

**Landmark index constants** (add as module-level constants):
```python
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20
FINGERTIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
# MCP joints (knuckles at the hand base)
INDEX_MCP = 5; MIDDLE_MCP = 9; RING_MCP = 13; PINKY_MCP = 17
```

### 1.2 — Landmark Visualization (`src/overlay.py`)

Implement a `draw_landmarks(frame, hand_result)` function that:
- Draws all 21 landmark points as filled circles (color by finger: thumb=red, index=green, middle=blue, ring=yellow, pinky=purple)
- Draws the hand skeleton connections using MediaPipe's `HAND_CONNECTIONS`
- Labels each fingertip with its name in small white text
- Draws a bounding box around the detected hand
- Returns the annotated frame (do not mutate in-place)

### 1.3 — Wire into `main.py`

Update `main.py` to:
- Instantiate `HandDetector`
- On each frame: run `detect()` → if result exists, call `draw_landmarks()` → display
- Print landmark count and handedness to terminal when first detected

### 1.4 — Unit Tests (`tests/test_hands.py`)

- Test that `HandResult` is `None` when passed a blank black frame
- Test that `landmarks` shape is `(21, 3)` when a hand is present (use a fixture image)
- Test that `landmarks_px` values are within `[0, frame_width]` and `[0, frame_height]`

### Acceptance Criteria — Phase 1
- [ ] All 21 landmarks draw correctly on the live feed
- [ ] Fingertip landmarks are visually distinguishable by color
- [ ] Detection is stable at 20+ FPS with `model_complexity=1`
- [ ] `HandResult` is `None` (not an error) when no hand is in frame
- [ ] All Phase 1 tests pass

---

## Phase 2 — Fretboard Detection & Calibration

**Objective:** Detect the guitar neck in the frame, correct for camera perspective, and establish a pixel-space grid of (string × fret) cells. This phase has two parts: a one-time calibration tool and the runtime detector.

### 2.1 — Calibration Tool (`calibration/calibrate.py`)

Build a standalone interactive calibration script that the user runs once per camera setup:

**Behavior:**
1. Open the webcam feed
2. Pause on a key press and let the user click exactly **4 corner points** of the visible fretboard region (top-left nut, top-right fret N, bottom-right fret N, bottom-left nut) using `cv2.setMouseCallback`
3. Compute a perspective homography matrix from these 4 points to a canonical 800×300 rectangle
4. Let the user specify number of visible strings (typically 6) and number of visible frets (typically 5–7 for a camera crop)
5. Save output to `config/calibration.json`:

```json
{
  "src_points": [[x0,y0],[x1,y1],[x2,y2],[x3,y3]],
  "dst_size": [800, 300],
  "n_strings": 6,
  "n_frets": 7,
  "frame_resolution": [1280, 720],
  "calibrated_at": "ISO timestamp"
}
```

6. Show a preview of the warped fretboard with grid lines overlaid; prompt user to confirm or redo

### 2.2 — Fretboard Class (`src/fretboard.py`)

Implement a `Fretboard` class:

**Constructor:**
- Loads `config/calibration.json`
- Computes `cv2.getPerspectiveTransform` from saved src points
- Builds a grid: list of `Cell` objects, each with `(string_idx, fret_idx, poly_px)` where `poly_px` is the 4-corner polygon in original pixel space

**Methods:**
- `warp_frame(frame: np.ndarray) -> np.ndarray` — returns a perspective-corrected crop of the fretboard, size `dst_size`
- `warp_point(pt: tuple[float, float]) -> tuple[float, float]` — transforms a single point from original pixel space to warped space
- `point_to_cell(pt_warped: tuple[float, float]) -> tuple[int, int] | None` — maps a warped-space point to `(string_idx, fret_idx)`, returns `None` if outside grid
- `draw_grid(frame: np.ndarray, alpha: float = 0.4) -> np.ndarray` — overlays the fret grid onto the original frame as a semi-transparent mesh

**`Cell` dataclass:**
```python
@dataclass
class Cell:
    string_idx: int     # 0 = low E, 5 = high e
    fret_idx: int       # 0 = open string, 1 = first fret, ...
    poly_px: np.ndarray # shape (4, 2), corners in original frame pixels
    center_px: tuple[float, float]
```

### 2.3 — Classical Fret Line Detection (optional sub-module in `src/fretboard.py`)

Implement `detect_fret_lines(warped_frame) -> list[float]` using:
1. Convert to grayscale
2. Apply `cv2.GaussianBlur` (kernel 5×5)
3. `cv2.Canny` with thresholds (50, 150)
4. `cv2.HoughLinesP` with `minLineLength=50`, `maxLineGap=10`
5. Filter for near-vertical lines (angle within 15° of vertical in the warped view)
6. Cluster close-together lines (within 10px) and take the median → these are fret positions

> **Note:** This is used to auto-refine calibration if enough contrast is available. It is not the primary detection path — calibration.json is the primary path.

### 2.4 — Visualization Update

Add to `overlay.py`:
- `draw_fretboard_grid(frame, fretboard)` — draws the grid from `Fretboard.draw_grid()`
- `draw_warped_preview(frame, fretboard)` — draws a small PIP (picture-in-picture) of the warped fretboard in the corner

### Acceptance Criteria — Phase 2
- [ ] Calibration tool runs, accepts 4 mouse clicks, saves `config/calibration.json`
- [ ] Warped preview shows a flat, rectangular fretboard with no skew
- [ ] Grid lines align visually with actual fret positions to within ~1 fret width
- [ ] `point_to_cell` correctly returns `None` for points outside the fretboard region
- [ ] All Phase 2 tests pass (`tests/test_fretboard.py`)

---

## Phase 3 — Finger-to-Fret Mapping

**Objective:** Combine Phase 1 (hand landmarks) and Phase 2 (fretboard grid) to map each fingertip's pixel position to a specific `(string, fret)` cell.

### 3.1 — Mapper Class (`src/mapper.py`)

Implement a `FretMapper` class:

**Constructor:**
- Takes a `Fretboard` instance

**Core method: `map(hand_result: HandResult, frame_shape: tuple) -> list[FretPress]`**

Steps:
1. For each of the 4 fretting fingertips (index=8, middle=12, ring=16, pinky=20 — exclude thumb):
   - Get pixel coordinates from `hand_result.landmarks_px`
   - Use a **press offset heuristic**: the actual contact point is below the fingertip landmark — offset downward by ~15% of the inter-knuckle distance to simulate where the fingertip pad presses the string
   - Warp the adjusted point using `fretboard.warp_point()`
   - Call `fretboard.point_to_cell()` to get `(string_idx, fret_idx)`
   - If not `None`, record as a `FretPress`
2. Return list of `FretPress` objects

**`FretPress` dataclass:**
```python
@dataclass
class FretPress:
    finger: str                      # "index", "middle", "ring", "pinky"
    landmark_idx: int                # MediaPipe landmark index
    string_idx: int                  # 0-5
    fret_idx: int                    # 1-N (0 = open, shouldn't appear from fingertips)
    confidence: float                # Pass through hand detection confidence
    px_original: tuple[float, float] # Original frame coords
    px_warped: tuple[float, float]   # Warped frame coords
```

### 3.2 — Press Confidence Scoring

Add a confidence score per `FretPress` based on:
- Distance of fingertip from the string centerline in warped space (closer = higher confidence)
- Whether the MCP joint of that finger is in a "bent" configuration (landmark angle > threshold) — straight fingers are unlikely to be pressing

Implement `score_press(press: FretPress, hand_result: HandResult) -> float` in `src/mapper.py`. Confidence < 0.4 → discard the press.

### 3.3 — Visualization Update

Add to `overlay.py`:
- `draw_fret_presses(frame, presses: list[FretPress], fretboard: Fretboard)`:
  - For each press: highlight the corresponding `Cell` polygon in green
  - Draw a circle at `px_original` colored by finger
  - Label cell with `"S{string_idx} F{fret_idx}"` in small white text inside the cell

### 3.4 — Integration into `main.py`

Update `main.py` to:
- Instantiate `Fretboard` and `FretMapper`
- Pipeline: capture → detect hand → map presses → draw grid → draw presses → display
- Print detected presses to terminal each frame (gated to only print when presses change)

### 3.5 — Unit Tests (`tests/test_mapper.py`)

- Test that a fingertip landmark clearly inside a cell maps to the correct `(string, fret)`
- Test that a fingertip outside the fretboard returns no press
- Test that `score_press` returns < 0.4 for a clearly straight (unbent) finger configuration

### Acceptance Criteria — Phase 3
- [ ] Moving fingers across the fretboard highlights the correct cells
- [ ] Presses on strings 1 and 6 are correctly distinguished (not collapsed to the same string)
- [ ] Open strings (no finger pressing) produce no `FretPress` entries
- [ ] Confidence filtering eliminates most false positives from hovering fingers
- [ ] All Phase 3 tests pass

---

## Phase 4 — Temporal Smoothing & Stability

**Objective:** Raw per-frame detections are noisy. This phase adds filters so that detected chords are stable, not flickering.

### 4.1 — Press Smoother (`src/smoother.py`)

Implement a `PressSmoother` class:

**Algorithm — Voting Buffer:**
- Maintain a circular buffer of the last `N=8` frames of `list[FretPress]`
- For a `FretPress` to be considered "held", it must appear in at least `threshold=5` of the last 8 frames (configurable)
- Use `(finger, string_idx, fret_idx)` as the identity key for voting
- Expose method `update(presses: list[FretPress]) -> list[FretPress]` — adds current frame to buffer and returns the voted stable presses

**Debounce:**
- A chord is only emitted as "changed" if the stable press set has been different from the previous stable set for at least `debounce_frames=3` consecutive frames
- Prevents single-frame chord blips from being reported as chord changes
- Expose property `chord_changed: bool` and `stable_presses: list[FretPress]`

### 4.2 — Optional: Kalman Filter for Landmark Smoothing

Implement `LandmarkKalmanFilter` in `src/smoother.py` that:
- Maintains one 4-state Kalman filter per landmark (state = [x, y, vx, vy])
- `update(landmarks_px: np.ndarray) -> np.ndarray` — returns smoothed landmark positions
- Uses `scipy.linalg` for the predict/update steps
- Is initialized lazily on first detection

> This is optional but strongly recommended for jittery webcam conditions.

### 4.3 — Integration

- Wire `LandmarkKalmanFilter` into `HandDetector.detect()` as an optional post-processor
- Wire `PressSmoother` into `main.py` between `FretMapper.map()` and the overlay draw call

### Acceptance Criteria — Phase 4
- [ ] Holding a chord steady for 0.5s reliably shows stable, non-flickering highlighted cells
- [ ] Chord transitions (change of press set) are detected within ~0.3s of the actual hand movement
- [ ] Brief single-frame false presses do not appear as stable chord outputs
- [ ] No performance regression — still 20+ FPS

---

## Phase 5 — Chord Recognition

**Objective:** Map a set of `(string, fret)` presses to a chord name using a lookup table, with enharmonic equivalents, inversions, and partial chord matching.

### 5.1 — Chord Dictionary (`src/chord_lookup.py`)

Build a `ChordLibrary` with:

**Data format** — define all standard open chords + barre chords as a dictionary:
```python
CHORD_DEFINITIONS = {
    "E major":  {2:2, 3:2, 4:1, 5:0, 6:0},  # string: fret (0 = open, -1 = muted)
    "A major":  {1:0, 2:2, 3:2, 4:2, 5:0, 6:-1},
    # ... all standard chords
}
```
- Include: all major and minor open chords (E, A, D, G, C, B, F), power chords, basic 7ths (G7, C7, D7, E7, A7), sus2, sus4 variants
- Store at minimum 30 chord shapes

**Matching algorithm** in `ChordLibrary.match(presses: list[FretPress]) -> ChordMatch | None`:**
1. Build a query dict `{string_idx: fret_idx}` from presses
2. For each chord in the library, compute a match score:
   - Exact match on all pressed strings: +2 per string
   - Pressed strings that differ from expected: -3 per string (heavy penalty)
   - Expected open strings (fret=0) that have a finger on them: -1 per string
   - Expected muted strings: neutral
3. Normalize score to [0, 1]; return best match if score > 0.7 threshold

**`ChordMatch` dataclass:**
```python
@dataclass
class ChordMatch:
    chord_name: str       # e.g. "G major"
    score: float          # 0-1 match quality
    missing_strings: list[int]   # strings the library expects but detector didn't find
    extra_presses: list[int]     # strings the detector found that the library doesn't expect
```

### 5.2 — HUD Overlay

Add to `overlay.py`: `draw_chord_hud(frame, chord_match: ChordMatch | None)`:
- Draw a semi-transparent dark panel in the top-left corner
- Show the chord name in large white text (e.g. `"G major"`)
- Show match score as a thin progress bar
- If no match: show `"—"` 
- Show individual detected presses as `"S1:F2, S2:F3, ..."` in smaller text below

### 5.3 — Barre Chord Support

Add transposed shapes: implement `transpose_chord(base_shape: dict, capo: int) -> dict` that shifts all fret positions by `capo` positions. Use this to generate all 12 transpositions of barre chord templates (E-shape barre, A-shape barre).

### Acceptance Criteria — Phase 5
- [ ] G major, C major, D major, E major, A major, Em, Am, Dm all recognized correctly when held cleanly
- [ ] Partial grip (e.g. missing one finger) scores < 0.7 and shows `"—"` not a wrong chord
- [ ] Barre F major recognized correctly
- [ ] HUD renders without blocking the fretboard view
- [ ] Chord name updates within one debounce window (~0.3s) of chord change

---

## Phase 6 — Performance Optimization & Robustness

**Objective:** Make the system reliable under real-world conditions: varied lighting, fast hand movement, multiple guitar types, different camera positions.

### 6.1 — Adaptive Preprocessing

In `src/capture.py`, add a `Preprocessor` class:
- **CLAHE** (Contrast Limited Adaptive Histogram Equalization) on the L channel of LAB space to normalize lighting on the fretboard region specifically
- HSV-based skin detection mask to help MediaPipe on dark or heavily shadowed hands
- Configurable: on/off per technique, with default auto-mode that checks frame brightness histogram

### 6.2 — ROI-Based Processing

In `main.py` pipeline:
- Once the fretboard calibration is loaded, only run full MediaPipe inference on the fretboard ROI crop (not the entire frame)
- This reduces input resolution to MediaPipe, increasing FPS significantly for lower-end hardware
- Fall back to full frame if hand is not initially found within the ROI

### 6.3 — Configuration System

Create `config/settings.py` with a `Settings` Pydantic model:
```python
class Settings(BaseModel):
    webcam_index: int = 0
    target_fps: int = 30
    display_resolution: tuple[int, int] = (1280, 720)
    mediapipe_complexity: int = 1
    smoother_buffer_size: int = 8
    smoother_threshold: int = 5
    chord_match_threshold: float = 0.7
    enable_kalman: bool = True
    enable_clahe: bool = True
    enable_pip_preview: bool = True
    calibration_path: str = "config/calibration.json"
```
- Load from `config/settings.json` if it exists, else use defaults
- Expose a `--config` CLI argument in `main.py` using `argparse`

### 6.4 — Logging & Diagnostics

- Add structured logging via Python's `logging` module throughout all classes
- Add a `--debug` CLI flag that renders extra diagnostic info on-screen:
  - Landmark confidence values per fingertip
  - Smoother buffer fill level (as a small bar in the corner)
  - FPS counter
  - Raw (unsmoothed) press detections in yellow alongside stable presses in green

### Acceptance Criteria — Phase 6
- [ ] System maintains 20+ FPS on a CPU-only machine (no GPU)
- [ ] Detection is stable under office lighting, natural daylight, and dimmer conditions
- [ ] `--debug` flag shows all diagnostic overlays without errors
- [ ] Settings JSON loads correctly and overrides defaults

---

## Phase 7 — Testing Suite & Documentation

**Objective:** Ensure the system is reliable, well-documented, and can be confidently modified.

### 7.1 — Comprehensive Test Suite

**`tests/test_fretboard.py`**
- Test `warp_point` round-trip (warp → unwarp should recover original point within 2px)
- Test `point_to_cell` at grid boundaries (corner cells, between-cell gaps)
- Test grid generation produces the correct number of cells (`n_strings × n_frets`)

**`tests/test_mapper.py`**
- Parameterized tests: 10 synthetic `HandResult` fixtures with known expected `(string, fret)` outputs
- Test that confidence < 0.4 presses are filtered out
- Test the press offset heuristic shifts the point in the expected direction

**`tests/test_smoother.py`**
- Test voting: a press appearing 6/8 frames is kept; one appearing 3/8 is not
- Test debounce: chord change only emitted after 3 consecutive different frames
- Test Kalman filter: noisy landmark input converges to a stable output within 10 frames

**`tests/test_chord_lookup.py`**
- Test exact match: known chord shape → correct name at score ≥ 0.9
- Test partial match: chord missing one finger → score < 0.7
- Test no false positive: random/invalid press pattern → `None` result
- Test all 8 open major/minor chords match correctly

### 7.2 — README

Write a complete `README.md` covering:
- Project description and demo GIF placeholder
- Requirements (Python version, webcam specs, recommended camera angle)
- Installation steps (`git clone`, `pip install`, `python calibration/calibrate.py`, `python main.py`)
- Camera setup guide: recommended angle (slightly above, pointing down at fretboard at ~30° angle), distance from neck (~30–50cm), lighting tips
- Controls: keyboard shortcuts within the running app (`q` = quit, `r` = recalibrate, `d` = toggle debug, `s` = save screenshot)
- Architecture overview with a diagram (ASCII)
- Troubleshooting: no hand detected, wrong chord names, low FPS

### 7.3 — Keyboard Controls in `main.py`

Implement the following in the main loop:
| Key | Action |
|-----|--------|
| `q` | Quit |
| `r` | Re-run calibration tool inline |
| `d` | Toggle debug overlay |
| `s` | Save current frame + detected data to `screenshots/` with timestamp |
| `p` | Pause / unpause |
| `+` / `-` | Increase / decrease smoother threshold |

### Acceptance Criteria — Phase 7
- [ ] `pytest tests/` passes with 0 failures and 0 errors
- [ ] Test coverage ≥ 70% across `src/` modules
- [ ] README renders correctly on GitHub (valid Markdown)
- [ ] All keyboard controls work in the live app

---

## Phase 8 — Optional Extensions (choose based on interest)

These are independent and can be implemented in any order after Phase 7.

### Extension A — MIDI Output
- Install `python-rtmidi`
- Map detected chord changes to MIDI note-on/note-off events
- Output to a virtual MIDI port so the system can control a DAW (GarageBand, Ableton)
- Files: `src/midi_output.py`

### Extension B — Custom Fret Detector (Deep Learning)
- Collect 500+ labeled images of fretboards with fret positions annotated
- Fine-tune a lightweight object detection model (YOLOv8-nano) to detect fret positions directly from the warped fretboard crop
- Replace the calibration-based grid with the ML-based detector
- Files: `training/`, `src/fret_detector_ml.py`

### Extension C — Session Recorder
- Record a session's detected chords with timestamps to a JSON log file
- Build a simple HTML/JS viewer that plays back the chord timeline
- Files: `src/session_recorder.py`, `viewer/index.html`

### Extension D — Chord Progression Mode
- Track chord sequences over time
- Match recorded sequences against a library of common chord progressions (I-IV-V, ii-V-I, etc.)
- Display the detected key and progression name in the HUD
- Files: `src/progression_tracker.py`

### Extension E — Multi-Camera Support
- Add support for a second camera providing a side-angle view
- Fuse detections from both cameras to resolve occlusion (finger hidden from one angle is visible from the other)
- Files: `src/stereo_fusion.py`

---

## Implementation Notes for the Agentic Tool

> These notes are for the AI agent executing this plan.

1. **Phase gate:** Never begin a phase until all acceptance criteria of the previous phase are passing. Run the criteria checks explicitly before proceeding.

2. **Test fixtures first:** For each phase with tests, create the fixture images/data before writing the implementation. This forces a specification of expected behavior before code is written.

3. **No external API calls:** All inference must run locally. Do not introduce any cloud CV API (Google Vision, AWS Rekognition, etc.).

4. **Preserve backward compatibility:** Later phases add to — not replace — earlier implementations. If a class signature must change, deprecate the old method and add the new one alongside it.

5. **Performance budget:** After each phase, run a 30-second webcam session and log average FPS. If FPS drops below 20, investigate and fix before moving on.

6. **Hardcoded values are technical debt:** Any numeric constant that isn't immediately obvious must be either (a) sourced from the `Settings` config object or (b) defined as a named constant with a comment explaining its origin.

7. **The calibration file is the source of truth:** Never infer fretboard position from a heuristic at runtime if `config/calibration.json` exists. Always prefer the calibrated data.