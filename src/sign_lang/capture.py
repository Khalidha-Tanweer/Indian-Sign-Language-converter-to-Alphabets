"""Stage 1: Frame capture wrapper (live webcam or recorded video file)."""

from __future__ import annotations

import time
from typing import Iterator, Optional, Union

from .types import Frame


class FrameCapture:
    """Wraps OpenCV VideoCapture with monotonic timestamps and clean teardown.

    Important for ISL two-handed recognition: horizontal flipping (`mirror=True`)
    changes apparent Left/Right handedness reported by MediaPipe. Keep `mirror`
    consistent between data collection/training and live inference. Default is
    `False` for faithful handedness and dataset capture.
    """

    def __init__(
        self,
        source: Union[int, str] = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        mirror: bool = False,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self.mirror = mirror
        self._cap = None
        self._frame_index = 0
        self._start_ns = 0

    def open(self) -> None:
        import cv2

        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self.source!r}")
        if isinstance(self.source, int):
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._frame_index = 0
        self._start_ns = time.monotonic_ns()

    def read(self) -> Optional[Frame]:
        import cv2

        if self._cap is None:
            raise RuntimeError("FrameCapture.open() must be called before read()")
        ok, img = self._cap.read()
        if not ok or img is None:
            return None
        if self.mirror:
            img = cv2.flip(img, 1)
        ts_ms = (time.monotonic_ns() - self._start_ns) // 1_000_000
        frame = Frame(image_bgr=img, timestamp_ms=ts_ms, frame_index=self._frame_index)
        self._frame_index += 1
        return frame

    def frames(self) -> Iterator[Frame]:
        while True:
            frame = self.read()
            if frame is None:
                break
            yield frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "FrameCapture":
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
