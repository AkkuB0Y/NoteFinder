"""Video capture abstraction for webcam and file sources."""

from __future__ import annotations

from typing import Union

import cv2
import numpy as np

Source = Union[int, str]


class VideoCapture:
    """Wraps OpenCV capture with mirror, resize, and context-manager support."""

    def __init__(
        self,
        source: Source = 0,
        *,
        mirror: bool = True,
        resolution: tuple[int, int] = (1280, 720),
    ) -> None:
        self._source = source
        self._mirror = mirror
        self._resolution = resolution
        self._cap: cv2.VideoCapture | None = None

    def _ensure_open(self) -> cv2.VideoCapture:
        if self._cap is None or not self._cap.isOpened():
            self._cap = cv2.VideoCapture(self._source)
            if not self._cap.isOpened():
                raise RuntimeError(f"Failed to open video source: {self._source!r}")
        return self._cap

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read the next frame, optionally mirrored and resized."""
        cap = self._ensure_open()
        success, frame = cap.read()
        if not success or frame is None:
            return False, None

        if self._mirror:
            frame = cv2.flip(frame, 1)

        width, height = self._resolution
        if frame.shape[1] != width or frame.shape[0] != height:
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)

        return True, frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> VideoCapture:
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
