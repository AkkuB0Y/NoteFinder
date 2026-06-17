# Guitar Fret Detection (notefindercv)

A real-time computer vision system that ingests a webcam feed of a guitarist's fretting hand and outputs the (string, fret) position of each pressed finger, plus the chord name when applicable.

## Requirements

- Python 3.11+
- Webcam (built-in or USB)
- macOS, Linux, or Windows

## Installation

```bash
cd notefindercv
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run the baseline webcam preview (Phase 0):

```bash
python main.py
```

- A mirrored live feed opens in a window.
- FPS is printed to the terminal every 30 frames.
- Press `q` to quit.

Optional: pass a video file path instead of the default webcam:

```bash
python main.py --source path/to/video.mp4
```

## Project Structure

```
notefindercv/
├── README.md
├── requirements.txt
├── config/
│   └── calibration.json          # Saved fretboard calibration (Phase 2+)
├── src/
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
│   └── fixtures/                 # Static test images
└── main.py                       # Entry point
```

## Development Phases

This project is built incrementally. See `plan.md` for the full implementation blueprint.

| Phase | Status |
|-------|--------|
| 0 — Scaffolding & webcam pipeline | Current |
| 1 — Hand landmark detection | Planned |
| 2 — Fretboard calibration | Planned |
| 3+ | See plan.md |

## License

MIT (or your preferred license)
