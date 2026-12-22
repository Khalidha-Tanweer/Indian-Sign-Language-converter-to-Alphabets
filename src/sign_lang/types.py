"""Shared data contracts between pipeline stages for ISL recognition.

Supports:
  - One-hand and two-hand observations (preserving handedness, position, and orientation)
  - Separate static-frame and dynamic-sequence recognition pathways
  - Alphabet classification initially and future word-level recognition
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class AppMode(str, Enum):
    """Active interpretation granularity.

    In addition to LETTER, WORD, and SENTENCE modes, IDLE provides a standby
    mode so the user can pause recognition or adjust the camera without output.
    """

    IDLE = "idle"
    LETTER = "letter"
    WORD = "word"
    SENTENCE = "sentence"


class SegmentState(str, Enum):
    """State of the temporal static-gesture segmenter."""

    NO_HAND = "no_hand"
    TRANSITION = "transition"
    HOLDING = "holding"
    EMITTED = "emitted"


class GesturePathway(str, Enum):
    """Distinguishes static handshape recognition from motion-based recognition."""

    STATIC = "static"
    DYNAMIC = "dynamic"
    AUTO = "auto"


@dataclass(frozen=True)
class Frame:
    """Single video frame captured from a webcam or recorded video."""

    image_bgr: np.ndarray
    timestamp_ms: int
    frame_index: int


@dataclass(frozen=True)
class HandLandmarks:
    """Detected landmarks for a single hand, preserving handedness and 3D coords."""

    landmarks: np.ndarray  # shape (21, 3), normalized image coordinates [x, y, z]
    handedness: str  # "Left" or "Right" as reported by MediaPipe
    detection_score: float = 0.0
    world_landmarks: Optional[np.ndarray] = None  # optional shape (21, 3) metric coords


@dataclass(frozen=True)
class HandObservation:
    """Stage 2 output: zero, one, or two detected hands for one frame."""

    timestamp_ms: int
    hands: tuple[HandLandmarks, ...] = ()

    @property
    def present(self) -> bool:
        return len(self.hands) > 0

    @property
    def num_hands(self) -> int:
        return len(self.hands)

    @property
    def left_hand(self) -> Optional[HandLandmarks]:
        for hand in self.hands:
            if hand.handedness.lower().startswith("l"):
                return hand
        return None

    @property
    def right_hand(self) -> Optional[HandLandmarks]:
        for hand in self.hands:
            if hand.handedness.lower().startswith("r"):
                return hand
        return None


@dataclass(frozen=True)
class Prediction:
    """Stage 3 output: per-frame class probability distribution (static pathway)."""

    timestamp_ms: int
    label: Optional[str]  # None when rejected as uncertain or unknown
    confidence: float
    margin: float  # top1_prob - top2_prob
    probs: np.ndarray  # shape (num_classes,)
    classes: tuple[str, ...]
    raw_top_label: str = ""
    pathway: GesturePathway = GesturePathway.STATIC


@dataclass(frozen=True)
class SequenceWindow:
    """Prepared temporal landmark-feature window for dynamic/word recognition."""

    timestamps_ms: tuple[int, ...]
    features: np.ndarray  # shape (T, D) float32
    valid_mask: np.ndarray  # shape (T,) bool
    hand_counts: tuple[int, ...]


@dataclass(frozen=True)
class DynamicPrediction:
    """Output contract for dynamic sequence classifiers (scaffold until tested)."""

    timestamp_ms: int
    label: Optional[str]
    confidence: float
    implemented: bool = False
    status: str = "not_implemented_untested"
    pathway: GesturePathway = GesturePathway.DYNAMIC


@dataclass(frozen=True)
class TemporalEvent:
    """Stage 4 output: smoothed frame state and optional committed symbol."""

    timestamp_ms: int
    state: SegmentState
    emitted_letter: Optional[str]  # non-None only on the frame a symbol commits
    candidate_label: Optional[str]
    candidate_confidence: float
    hold_progress: float  # [0.0, 1.0] toward static emission threshold
    velocity: float  # multi-hand landmark displacement per frame
    hand_absent_ms: int  # continuous duration with no hand detected
    num_hands: int = 0
    active_pathway: GesturePathway = GesturePathway.STATIC


@dataclass
class TranscriptState:
    """Stage 5 output: user-facing text state for the active mode."""

    mode: AppMode = AppMode.LETTER
    last_letter: str = ""
    current_word: str = ""
    current_word_suggestion: str = ""
    sentence_words: list[str] = field(default_factory=list)
    completed_sentences: list[str] = field(default_factory=list)
    last_committed_word: str = ""
    last_committed_sentence: str = ""
    raw_history: list[str] = field(default_factory=list)
