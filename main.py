"""Entry point for the guitar fret detection webcam pipeline."""

from __future__ import annotations

import argparse
import time

import cv2

from src.capture import VideoCapture

WINDOW_NAME = "Guitar Fret CV"
FPS_SAMPLE_FRAMES = 30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Guitar fret detection — webcam preview")
    parser.add_argument(
        "--source",
        default=0,
        help="Webcam index (default: 0) or path to a video file",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal flip (mirror mode)",
    )
    return parser.parse_args()


def _parse_source(source: str | int) -> int | str:
    if isinstance(source, int):
        return source
    try:
        return int(source)
    except ValueError:
        return source


def main() -> None:
    args = parse_args()
    source = _parse_source(args.source)

    frame_count = 0
    fps_start = time.perf_counter()

    try:
        with VideoCapture(source=source, mirror=not args.no_mirror) as capture:
            while True:
                success, frame = capture.read()
                if not success or frame is None:
                    print("Failed to read frame; exiting.")
                    break

                cv2.imshow(WINDOW_NAME, frame)
                frame_count += 1

                if frame_count % FPS_SAMPLE_FRAMES == 0:
                    elapsed = time.perf_counter() - fps_start
                    fps = FPS_SAMPLE_FRAMES / elapsed if elapsed > 0 else 0.0
                    print(f"FPS: {fps:.1f}")
                    fps_start = time.perf_counter()

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
