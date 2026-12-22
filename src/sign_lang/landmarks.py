"""Stage 2: One-hand and two-hand landmark extraction via MediaPipe Tasks."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from .types import Frame, HandLandmarks, HandObservation

# Official MediaPipe Tasks HandLandmarker model bundle:
# https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
DEFAULT_MODEL_PATH = Path("models/hand_landmarker.task")


class MediaPipeHandExtractor:
    """Wraps MediaPipe Tasks HandLandmarker supporting 1 or 2 hands.

    Default `num_hands=2` because Indian Sign Language includes both one-handed
    and two-handed gestures. Uses VIDEO mode for streaming frames and IMAGE mode
    for standalone dataset images via `open_image_mode()` / `detect_image()`.

    Note: Official MediaPipe PyPI wheels currently target Python <= 3.12.
    Imports are lazy so camera-free stages and tests run on any Python version.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        num_hands: int = 2,
        min_detection_confidence: float = 0.55,
        min_tracking_confidence: float = 0.55,
        mode: str = "video",  # "video" or "image"
    ) -> None:
        if num_hands not in (1, 2):
            raise ValueError(f"num_hands must be 1 or 2, got {num_hands}")
        if mode not in ("video", "image"):
            raise ValueError(f"mode must be 'video' or 'image', got {mode!r}")
        self.model_path = Path(model_path)
        self.num_hands = num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.mode = mode
        self._detector = None
        self._last_ts_ms = -1

    def open(self) -> None:
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"HandLandmarker model not found at {self.model_path}. Download "
                "hand_landmarker.task from MediaPipe's official model host."
            )

        running_mode = (
            vision.RunningMode.VIDEO
            if self.mode == "video"
            else vision.RunningMode.IMAGE
        )
        base_options = python.BaseOptions(model_asset_path=str(self.model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=running_mode,
            num_hands=self.num_hands,
            min_hand_detection_confidence=self.min_detection_confidence,
            min_hand_presence_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )
        self._detector = vision.HandLandmarker.create_from_options(options)
        self._last_ts_ms = -1

    def _parse_result(self, result, ts_ms: int) -> HandObservation:
        if not result.hand_landmarks:
            return HandObservation(timestamp_ms=ts_ms, hands=())

        parsed: list[HandLandmarks] = []
        world_list = getattr(result, "hand_world_landmarks", None) or []
        handed_list = getattr(result, "handedness", None) or []

        for idx, lm_set in enumerate(result.hand_landmarks):
            pts = np.array([[lm.x, lm.y, lm.z] for lm in lm_set], dtype=np.float32)

            world_pts: Optional[np.ndarray] = None
            if idx < len(world_list) and world_list[idx]:
                world_pts = np.array(
                    [[lm.x, lm.y, lm.z] for lm in world_list[idx]],
                    dtype=np.float32,
                )

            handedness = "Right"
            score = 0.0
            if idx < len(handed_list) and handed_list[idx]:
                cat = handed_list[idx][0]
                handedness = cat.category_name or "Right"
                score = float(cat.score or 0.0)

            parsed.append(
                HandLandmarks(
                    landmarks=pts,
                    handedness=handedness,
                    detection_score=score,
                    world_landmarks=world_pts,
                )
            )

        return HandObservation(timestamp_ms=ts_ms, hands=tuple(parsed))

    def detect(self, frame: Frame) -> HandObservation:
        import cv2
        import mediapipe as mp

        if self._detector is None:
            raise RuntimeError("MediaPipeHandExtractor.open() must be called first")
        if self.mode != "video":
            raise RuntimeError("Use detect_image() when mode='image'")

        ts_ms = max(frame.timestamp_ms, self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms

        rgb = cv2.cvtColor(frame.image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect_for_video(mp_image, ts_ms)
        return self._parse_result(result, ts_ms)

    def detect_image(self, image_bgr: np.ndarray, timestamp_ms: int = 0) -> HandObservation:
        import cv2
        import mediapipe as mp

        if self._detector is None:
            raise RuntimeError("MediaPipeHandExtractor.open() must be called first")
        if self.mode != "image":
            raise RuntimeError("Use detect() when mode='video'")

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect(mp_image)
        return self._parse_result(result, timestamp_ms)

    def close(self) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    def __enter__(self) -> "MediaPipeHandExtractor":
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# Standard 21-point hand skeleton connections for UI rendering
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def compute_bounding_box(
    landmarks: Optional[np.ndarray],
    width: int,
    height: int,
    pad: int = 16,
) -> Optional[tuple[int, int, int, int]]:
    """Return clamped pixel bounding box (x1, y1, x2, y2) for one hand."""
    if landmarks is None or landmarks.shape != (21, 3):
        return None
    xs = landmarks[:, 0] * width
    ys = landmarks[:, 1] * height
    x1 = max(0, int(np.floor(xs.min())) - pad)
    y1 = max(0, int(np.floor(ys.min())) - pad)
    x2 = min(width - 1, int(np.ceil(xs.max())) + pad)
    y2 = min(height - 1, int(np.ceil(ys.max())) + pad)
    return (x1, y1, x2, y2)
