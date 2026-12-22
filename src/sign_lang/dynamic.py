"""Separate recognition pathway scaffold for dynamic (movement-based) ISL gestures.

IMPORTANT STATUS:
  - Temporal sequence buffering (`DynamicSequenceBuffer`) and pathway routing
    (`DualPathwayRouter`) are structurally implemented and unit-tested.
  - Dynamic gesture CLASSIFICATION (`DynamicGestureClassifier`) is NOT yet
    implemented or validated on real ISL video data. `UnimplementedDynamicClassifier`
    explicitly reports `implemented=False` / `status="not_implemented_untested"`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np

from .features import build_sequence_tensor
from .types import DynamicPrediction, GesturePathway, SequenceWindow


@dataclass
class DynamicConfig:
    """Configuration for the temporal landmark sequence buffer."""

    sequence_length: int = 30  # target frame count (e.g., ~1.0 s at 30 FPS)
    min_frames_to_predict: int = 12
    append_deltas: bool = True  # append frame-to-frame feature velocity channels
    motion_trigger_velocity: float = 0.06  # threshold for AUTO pathway routing


class DynamicSequenceBuffer:
    """Maintains a rolling temporal buffer of frame feature vectors for dynamic signs."""

    def __init__(self, config: Optional[DynamicConfig] = None) -> None:
        self.cfg = config or DynamicConfig()
        self._timestamps: deque[int] = deque(maxlen=self.cfg.sequence_length)
        self._features: deque[np.ndarray] = deque(maxlen=self.cfg.sequence_length)
        self._hand_counts: deque[int] = deque(maxlen=self.cfg.sequence_length)

    def reset(self) -> None:
        self._timestamps.clear()
        self._features.clear()
        self._hand_counts.clear()

    def __len__(self) -> int:
        return len(self._features)

    def append(self, timestamp_ms: int, features: np.ndarray, num_hands: int) -> None:
        self._timestamps.append(timestamp_ms)
        self._features.append(np.asarray(features, dtype=np.float32).copy())
        self._hand_counts.append(num_hands)

    def ready(self) -> bool:
        return len(self._features) >= self.cfg.min_frames_to_predict

    def build_window(self) -> Optional[SequenceWindow]:
        """Return a padded (T, D) SequenceWindow ready for sequence models."""
        if not self._features:
            return None
        tensor, mask = build_sequence_tensor(
            list(self._features),
            target_length=self.cfg.sequence_length,
            append_deltas=self.cfg.append_deltas,
        )
        return SequenceWindow(
            timestamps_ms=tuple(self._timestamps),
            features=tensor,
            valid_mask=mask,
            hand_counts=tuple(self._hand_counts),
        )


class DynamicGestureClassifier(Protocol):
    """Protocol for future trained dynamic sequence models (1D-CNN, GRU, BiLSTM, Transformer)."""

    classes: tuple[str, ...]
    implemented: bool

    def predict_sequence(self, window: SequenceWindow) -> DynamicPrediction:
        ...


class UnimplementedDynamicClassifier:
    """Explicit placeholder until a dynamic ISL model is trained and validated."""

    def __init__(self, classes: tuple[str, ...] = ()) -> None:
        self.classes = classes
        self.implemented = False

    def predict_sequence(self, window: SequenceWindow) -> DynamicPrediction:
        ts = window.timestamps_ms[-1] if window.timestamps_ms else 0
        return DynamicPrediction(
            timestamp_ms=ts,
            label=None,
            confidence=0.0,
            implemented=False,
            status="not_implemented_untested",
            pathway=GesturePathway.DYNAMIC,
        )


class DualPathwayRouter:
    """Routes incoming frames to STATIC vs. DYNAMIC pathways cleanly.

    Modes:
      - STATIC: only static classifier runs (dynamic buffer stays idle).
      - DYNAMIC: buffers temporal sequence windows; returns dynamic scaffold output
        until a trained/tested DynamicGestureClassifier is attached.
      - AUTO: always feeds the dynamic sequence buffer while using motion velocity
        to indicate whether the current segment looks static or dynamic.
    """

    def __init__(
        self,
        pathway: GesturePathway = GesturePathway.STATIC,
        dynamic_config: Optional[DynamicConfig] = None,
        dynamic_classifier: Optional[DynamicGestureClassifier] = None,
    ) -> None:
        self.pathway = pathway
        self.dynamic_buffer = DynamicSequenceBuffer(config=dynamic_config)
        self.dynamic_classifier: DynamicGestureClassifier = (
            dynamic_classifier or UnimplementedDynamicClassifier()
        )

    def reset(self) -> None:
        self.dynamic_buffer.reset()

    def set_pathway(self, pathway: GesturePathway) -> None:
        self.pathway = pathway
        self.dynamic_buffer.reset()

    def select_active_pathway(self, velocity: float) -> GesturePathway:
        if self.pathway == GesturePathway.STATIC:
            return GesturePathway.STATIC
        if self.pathway == GesturePathway.DYNAMIC:
            return GesturePathway.DYNAMIC
        # AUTO mode: distinguish stationary handshape vs. active movement
        if velocity >= self.dynamic_buffer.cfg.motion_trigger_velocity:
            return GesturePathway.DYNAMIC
        return GesturePathway.STATIC

    def update_dynamic(
        self,
        timestamp_ms: int,
        features: np.ndarray,
        num_hands: int,
        present: bool,
    ) -> Optional[DynamicPrediction]:
        if not present:
            self.dynamic_buffer.reset()
            return None
        if self.pathway == GesturePathway.STATIC:
            return None
        self.dynamic_buffer.append(timestamp_ms, features, num_hands)
        if not self.dynamic_buffer.ready():
            return None
        window = self.dynamic_buffer.build_window()
        if window is None:
            return None
        return self.dynamic_classifier.predict_sequence(window)
