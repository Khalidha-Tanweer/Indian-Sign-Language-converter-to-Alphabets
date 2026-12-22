"""Stage 6: OpenCV HUD overlay supporting 1- and 2-hand ISL rendering and mode controls."""

from __future__ import annotations

from typing import Optional

from .landmarks import HAND_CONNECTIONS, compute_bounding_box
from .types import (
    AppMode,
    DynamicPrediction,
    GesturePathway,
    HandObservation,
    Prediction,
    SegmentState,
    TemporalEvent,
    TranscriptState,
)

MODE_KEYMAP: dict[int, AppMode] = {
    ord("0"): AppMode.IDLE,
    ord("1"): AppMode.LETTER,
    ord("2"): AppMode.WORD,
    ord("3"): AppMode.SENTENCE,
}

MODE_TABS: tuple[tuple[AppMode, str], ...] = (
    (AppMode.IDLE, "0: IDLE"),
    (AppMode.LETTER, "1: LETTER"),
    (AppMode.WORD, "2: WORD"),
    (AppMode.SENTENCE, "3: SENTENCE"),
)

STATE_COLORS_BGR: dict[SegmentState, tuple[int, int, int]] = {
    SegmentState.NO_HAND: (120, 120, 120),
    SegmentState.TRANSITION: (0, 165, 255),
    SegmentState.HOLDING: (0, 215, 255),
    SegmentState.EMITTED: (80, 210, 80),
}

HANDEDNESS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "left": (255, 190, 70),   # cyan-blue
    "right": (90, 225, 130),  # green
}


def render_hud(
    image_bgr,
    observation: HandObservation,
    prediction: Optional[Prediction],
    event: TemporalEvent,
    transcript: TranscriptState,
    fps: float = 0.0,
    dynamic_prediction: Optional[DynamicPrediction] = None,
):
    """Draw 1 or 2 hand skeletons, pathway status, mode tabs, hold bar, and transcript."""
    import cv2

    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]

    # 1. Render all detected hands (1 or 2) with handedness-coded colors
    for hand in observation.hands:
        pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in hand.landmarks]
        key = "left" if hand.handedness.lower().startswith("l") else "right"
        skel_color = HANDEDNESS_COLORS_BGR[key]
        for a, b in HAND_CONNECTIONS:
            cv2.line(canvas, pts[a], pts[b], skel_color, 2, cv2.LINE_AA)
        for px, py in pts:
            cv2.circle(canvas, (px, py), 4, (255, 255, 255), -1, cv2.LINE_AA)

        bbox = compute_bounding_box(hand.landmarks, w, h)
        if bbox is not None:
            color = STATE_COLORS_BGR[event.state]
            cv2.rectangle(canvas, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            cv2.putText(
                canvas,
                f"{hand.handedness[0]} ({hand.detection_score:.2f})",
                (bbox[0], max(16, bbox[1] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                skel_color,
                1,
                cv2.LINE_AA,
            )

    # 2. Top bar: 4 mode tabs + FPS
    cv2.rectangle(canvas, (0, 0), (w, 46), (24, 24, 28), -1)
    tab_x = 10
    for mode, label in MODE_TABS:
        active = transcript.mode == mode
        bg = (60, 145, 245) if active else (52, 52, 60)
        cv2.rectangle(canvas, (tab_x, 8), (tab_x + 126, 38), bg, -1)
        cv2.putText(
            canvas,
            label,
            (tab_x + 10, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1 if not active else 2,
            cv2.LINE_AA,
        )
        tab_x += 134

    cv2.putText(
        canvas,
        f"{fps:.0f} FPS",
        (w - 78, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )

    # 3. Status, hand count, pathway badge, and hold-progress bar
    state_color = STATE_COLORS_BGR[event.state]
    cand = event.candidate_label or "-"
    conf_pct = int(event.candidate_confidence * 100)
    pathway_label = event.active_pathway.value.upper()
    if event.active_pathway == GesturePathway.DYNAMIC and (
        dynamic_prediction is None or not dynamic_prediction.implemented
    ):
        pathway_label += " (scaffold)"

    status_text = (
        f"ISL | HANDS: {event.num_hands} | {pathway_label} | "
        f"{event.state.value.upper()}  cand: {cand} ({conf_pct}%)  vel: {event.velocity:.3f}"
    )
    cv2.putText(
        canvas, status_text, (14, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.50, state_color, 2, cv2.LINE_AA
    )
    bar_w = 220
    cv2.rectangle(canvas, (14, 80), (14 + bar_w, 92), (60, 60, 60), -1)
    fill_w = int(bar_w * max(0.0, min(1.0, event.hold_progress)))
    if fill_w > 0:
        cv2.rectangle(canvas, (14, 80), (14 + fill_w, 92), state_color, -1)

    if prediction is not None and prediction.raw_top_label:
        cv2.putText(
            canvas,
            f"raw(static): {prediction.raw_top_label} ({prediction.confidence:.2f})",
            (14, 114),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (210, 210, 210),
            1,
            cv2.LINE_AA,
        )

    # 4. Bottom transcript panel
    panel_top = h - 98
    cv2.rectangle(canvas, (0, panel_top), (w, h), (20, 20, 24), -1)

    if transcript.mode == AppMode.IDLE:
        line1 = "PAUSED (IDLE) - Press 1:Letter  2:Word  3:Sentence"
        line2 = "Output suppressed until you select a recognition mode."
    elif transcript.mode == AppMode.LETTER:
        line1 = f"LETTER: {transcript.last_letter or '-'}"
        recent = " ".join(transcript.raw_history[-16:])
        line2 = f"Recent: {recent}"
    elif transcript.mode == AppMode.WORD:
        sug = transcript.current_word_suggestion
        raw_w = transcript.current_word or "-"
        line1 = f"WORD: {raw_w}" + (f"   (suggest: {sug})" if sug and sug != raw_w else "")
        line2 = f"Last committed: {transcript.last_committed_word or '-'}   [Space=commit  Bksp=del]"
    else:
        draft = " ".join(transcript.sentence_words)
        if transcript.current_word:
            draft = (draft + " " if draft else "") + f"[{transcript.current_word}]"
        line1 = f"SENTENCE: {draft or '-'}"
        line2 = f"Last: {transcript.last_committed_sentence or '-'}   [Space=word  Enter=sent]"

    cv2.putText(
        canvas, line1, (14, panel_top + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA
    )
    cv2.putText(
        canvas, line2, (14, panel_top + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 200, 210), 1, cv2.LINE_AA
    )
    cv2.putText(
        canvas,
        "Keys: 0/1/2/3=Mode  Space=Word  Enter=Sentence  Bksp=Undo  C=Clear  Q=Quit",
        (14, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (140, 145, 155),
        1,
        cv2.LINE_AA,
    )
    return canvas
