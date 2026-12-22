"""Stage 4: Static-pathway temporal smoothing, multi-hand motion gate, and segmentation.

Note: `SignSegmenter` handles the STATIC gesture pathway (held handshapes).
Dynamic / movement-based ISL gestures should be routed through
`sign_lang.dynamic.DynamicSequenceBuffer` and a trained sequence classifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .types import GesturePathway, HandObservation, Prediction, SegmentState, TemporalEvent


@dataclass
class TemporalConfig:
    """Timing and gating thresholds (in milliseconds so behavior is FPS-independent)."""

    ema_alpha: float = 0.35
    min_confidence: float = 0.70
    min_margin: float = 0.20

    # Multi-hand landmark velocity gate (mean L2 displacement across active hands)
    hold_velocity_max: float = 0.045
    transition_velocity_min: float = 0.075

    hold_duration_ms: int = 400
    release_duration_ms: int = 160

    allow_hold_repeat: bool = False
    repeat_interval_ms: int = 900

    dropout_grace_ms: int = 120


class ProbabilitySmoother:
    """Exponential moving average (EMA) smoother over class probabilities."""

    def __init__(self, alpha: float = 0.35) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self._ema: Optional[np.ndarray] = None
        self._classes: Optional[tuple[str, ...]] = None

    def reset(self) -> None:
        self._ema = None

    def update(
        self, probs: np.ndarray, classes: tuple[str, ...]
    ) -> tuple[Optional[str], float, float]:
        p = np.asarray(probs, dtype=np.float32)
        if self._ema is None or self._classes != classes or self._ema.shape != p.shape:
            self._ema = p.copy()
            self._classes = classes
        else:
            self._ema = self.alpha * p + (1.0 - self.alpha) * self._ema

        if self._ema.size == 0:
            return None, 0.0, 0.0

        order = np.argsort(self._ema)
        top1_idx = int(order[-1])
        top1_prob = float(self._ema[top1_idx])
        top2_prob = float(self._ema[order[-2]]) if self._ema.size > 1 else 0.0
        return classes[top1_idx], top1_prob, top1_prob - top2_prob


class MultiHandVelocityTracker:
    """Tracks displacement velocity across 1 or 2 hand slots (position + shape)."""

    def __init__(self) -> None:
        self._prev_slots: Optional[list[Optional[np.ndarray]]] = None

    def reset(self) -> None:
        self._prev_slots = None

    def update(self, slot_landmarks: Optional[Sequence[Optional[np.ndarray]]]) -> float:
        if slot_landmarks is None:
            self._prev_slots = None
            return 0.0

        current = [
            None if arr is None else np.asarray(arr, dtype=np.float32).copy()
            for arr in slot_landmarks
        ]
        if self._prev_slots is None or len(self._prev_slots) != len(current):
            self._prev_slots = current
            return 0.0

        slot_velocities: list[float] = []
        for prev, cur in zip(self._prev_slots, current):
            if prev is not None and cur is not None and prev.shape == cur.shape:
                slot_velocities.append(float(np.mean(np.linalg.norm(cur - prev, axis=1))))

        self._prev_slots = current
        return max(slot_velocities) if slot_velocities else 0.0


class SignSegmenter:
    """Converts continuous per-frame static predictions into debounced symbols."""

    def __init__(self, config: Optional[TemporalConfig] = None) -> None:
        self.cfg = config or TemporalConfig()
        self.smoother = ProbabilitySmoother(alpha=self.cfg.ema_alpha)
        self.velocity_tracker = MultiHandVelocityTracker()
        self.reset()

    def reset(self) -> None:
        self.smoother.reset()
        self.velocity_tracker.reset()
        self.state = SegmentState.NO_HAND
        self._candidate: Optional[str] = None
        self._candidate_start_ms: Optional[int] = None
        self._emitted_label: Optional[str] = None
        self._last_emit_ms: Optional[int] = None
        self._release_start_ms: Optional[int] = None
        self._no_hand_start_ms: Optional[int] = None

    def update(
        self,
        observation: HandObservation,
        prediction: Optional[Prediction],
        slot_landmarks: Optional[Sequence[Optional[np.ndarray]]] = None,
        active_pathway: GesturePathway = GesturePathway.STATIC,
    ) -> TemporalEvent:
        ts = observation.timestamp_ms

        if not observation.present:
            if self._no_hand_start_ms is None:
                self._no_hand_start_ms = ts
            hand_absent_ms = ts - self._no_hand_start_ms

            if hand_absent_ms >= self.cfg.dropout_grace_ms:
                self.smoother.reset()
                self.velocity_tracker.reset()
                self.state = SegmentState.NO_HAND
                self._candidate = None
                self._candidate_start_ms = None
                self._emitted_label = None
                self._release_start_ms = None

            return TemporalEvent(
                timestamp_ms=ts,
                state=self.state,
                emitted_letter=None,
                candidate_label=None,
                candidate_confidence=0.0,
                hold_progress=0.0,
                velocity=0.0,
                hand_absent_ms=hand_absent_ms,
                num_hands=0,
                active_pathway=active_pathway,
            )

        self._no_hand_start_ms = None
        velocity = self.velocity_tracker.update(slot_landmarks)

        if prediction is None or prediction.probs.size == 0:
            self.state = SegmentState.TRANSITION
            self._candidate = None
            self._candidate_start_ms = None
            return TemporalEvent(
                timestamp_ms=ts,
                state=self.state,
                emitted_letter=None,
                candidate_label=None,
                candidate_confidence=0.0,
                hold_progress=0.0,
                velocity=velocity,
                hand_absent_ms=0,
                num_hands=observation.num_hands,
                active_pathway=active_pathway,
            )

        smooth_label, smooth_conf, smooth_margin = self.smoother.update(
            prediction.probs, prediction.classes
        )
        confident = (
            smooth_label is not None
            and smooth_conf >= self.cfg.min_confidence
            and smooth_margin >= self.cfg.min_margin
        )
        still = velocity <= self.cfg.hold_velocity_max
        moving = velocity >= self.cfg.transition_velocity_min

        emitted: Optional[str] = None
        hold_progress = 0.0

        if self.state == SegmentState.EMITTED:
            is_releasing = moving or not confident or smooth_label != self._emitted_label
            if is_releasing:
                if self._release_start_ms is None:
                    self._release_start_ms = ts
                if ts - self._release_start_ms >= self.cfg.release_duration_ms:
                    self.state = SegmentState.TRANSITION
                    self._emitted_label = None
                    self._release_start_ms = None
                    self._candidate = None
                    self._candidate_start_ms = None
            else:
                self._release_start_ms = None
                if (
                    self.cfg.allow_hold_repeat
                    and self._last_emit_ms is not None
                    and ts - self._last_emit_ms >= self.cfg.repeat_interval_ms
                    and smooth_label == self._emitted_label
                ):
                    emitted = smooth_label
                    self._last_emit_ms = ts
                return TemporalEvent(
                    timestamp_ms=ts,
                    state=self.state,
                    emitted_letter=emitted,
                    candidate_label=smooth_label,
                    candidate_confidence=smooth_conf,
                    hold_progress=1.0,
                    velocity=velocity,
                    hand_absent_ms=0,
                    num_hands=observation.num_hands,
                    active_pathway=active_pathway,
                )

        if confident and still:
            if smooth_label != self._candidate:
                self._candidate = smooth_label
                self._candidate_start_ms = ts
                self.state = SegmentState.HOLDING
            elif self._candidate_start_ms is None:
                self._candidate_start_ms = ts
                self.state = SegmentState.HOLDING

            if self._candidate_start_ms is None:
                self._candidate_start_ms = ts
            held_ms = ts - self._candidate_start_ms
            hold_progress = min(1.0, held_ms / max(1, self.cfg.hold_duration_ms))

            if held_ms >= self.cfg.hold_duration_ms:
                emitted = smooth_label
                self._emitted_label = smooth_label
                self._last_emit_ms = ts
                self._release_start_ms = None
                self.state = SegmentState.EMITTED
                hold_progress = 1.0
        elif moving or not confident:
            self.state = SegmentState.TRANSITION
            self._candidate = None
            self._candidate_start_ms = None

        return TemporalEvent(
            timestamp_ms=ts,
            state=self.state,
            emitted_letter=emitted,
            candidate_label=self._candidate if confident else smooth_label,
            candidate_confidence=smooth_conf,
            hold_progress=hold_progress,
            velocity=velocity,
            hand_absent_ms=0,
            num_hands=observation.num_hands,
            active_pathway=active_pathway,
        )
