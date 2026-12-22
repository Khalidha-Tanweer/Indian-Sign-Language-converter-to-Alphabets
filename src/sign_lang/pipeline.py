"""End-to-end real-time ISL pipeline orchestrating Stages 1 through 6.

Supports 1-hand and 2-hand landmark extraction, configurable feature extraction,
and separate static vs. dynamic gesture pathways. Dynamic classification remains
a scaffold until a real dynamic ISL dataset is collected and trained/tested.
"""

from __future__ import annotations

import argparse
import time
from typing import Optional

from .assembler import AssemblerConfig, TranscriptAssembler
from .capture import FrameCapture
from .classifier import LandmarkClassifier, SklearnLandmarkClassifier
from .dynamic import DualPathwayRouter, DynamicConfig, DynamicGestureClassifier
from .features import (
    FeatureConfig,
    extract_observation_features,
    observation_to_slot_landmarks,
)
from .landmarks import DEFAULT_MODEL_PATH, MediaPipeHandExtractor
from .temporal import SignSegmenter, TemporalConfig
from .types import (
    AppMode,
    DynamicPrediction,
    GesturePathway,
    HandObservation,
    Prediction,
    TemporalEvent,
    TranscriptState,
)
from .ui import MODE_KEYMAP, render_hud


class SignLanguageCore:
    """Camera-free core pipeline (Stages 2b -> 3 -> 4 -> 5) for live use & testing."""

    def __init__(
        self,
        classifier: LandmarkClassifier,
        feature_config: Optional[FeatureConfig] = None,
        temporal_config: Optional[TemporalConfig] = None,
        assembler_config: Optional[AssemblerConfig] = None,
        dynamic_config: Optional[DynamicConfig] = None,
        dynamic_classifier: Optional[DynamicGestureClassifier] = None,
        pathway: GesturePathway = GesturePathway.STATIC,
        initial_mode: AppMode = AppMode.LETTER,
    ) -> None:
        self.classifier = classifier
        self.feature_config = feature_config or FeatureConfig()
        self.segmenter = SignSegmenter(config=temporal_config)
        self.assembler = TranscriptAssembler(config=assembler_config)
        self.router = DualPathwayRouter(
            pathway=pathway,
            dynamic_config=dynamic_config,
            dynamic_classifier=dynamic_classifier,
        )
        self.last_dynamic_prediction: Optional[DynamicPrediction] = None
        self.set_mode(initial_mode, clear_buffers=True)

    def set_mode(self, mode: AppMode, clear_buffers: bool = True) -> TranscriptState:
        self.segmenter.reset()
        self.router.reset()
        self.last_dynamic_prediction = None
        return self.assembler.set_mode(mode, clear_buffers=clear_buffers)

    def process_observation(
        self, observation: HandObservation
    ) -> tuple[Optional[Prediction], TemporalEvent, TranscriptState]:
        slot_landmarks = None
        prediction: Optional[Prediction] = None
        features = None

        if observation.present:
            slot_landmarks = observation_to_slot_landmarks(
                observation,
                max_hands=self.feature_config.max_hands,
                scale_normalize=self.feature_config.scale_normalize,
            )
            features = extract_observation_features(
                observation, config=self.feature_config
            )

            if self.assembler.state.mode != AppMode.IDLE:
                # Dynamic pathway receives continuous frame features whenever enabled
                self.last_dynamic_prediction = self.router.update_dynamic(
                    timestamp_ms=observation.timestamp_ms,
                    features=features,
                    num_hands=observation.num_hands,
                    present=True,
                )
                # Static pathway runs when pathway is STATIC or AUTO
                if self.router.pathway != GesturePathway.DYNAMIC:
                    prediction = self.classifier.predict(features, observation.timestamp_ms)
        else:
            self.last_dynamic_prediction = self.router.update_dynamic(
                timestamp_ms=observation.timestamp_ms,
                features=extract_observation_features(observation, config=self.feature_config),
                num_hands=0,
                present=False,
            )

        # Peek active pathway based on previous/current motion
        active_pathway = (
            GesturePathway.DYNAMIC
            if self.router.pathway == GesturePathway.DYNAMIC
            else self.router.pathway
        )

        event = self.segmenter.update(
            observation=observation,
            prediction=prediction,
            slot_landmarks=slot_landmarks,
            active_pathway=active_pathway,
        )
        if self.router.pathway == GesturePathway.AUTO:
            active_pathway = self.router.select_active_pathway(event.velocity)
            event = TemporalEvent(
                timestamp_ms=event.timestamp_ms,
                state=event.state,
                emitted_letter=event.emitted_letter,
                candidate_label=event.candidate_label,
                candidate_confidence=event.candidate_confidence,
                hold_progress=event.hold_progress,
                velocity=event.velocity,
                hand_absent_ms=event.hand_absent_ms,
                num_hands=event.num_hands,
                active_pathway=active_pathway,
            )

        transcript = self.assembler.update(event)
        return prediction, event, transcript


def run_live(
    classifier_path: str,
    hand_model_path: str = str(DEFAULT_MODEL_PATH),
    camera_index: int = 0,
    initial_mode: AppMode = AppMode.LETTER,
    pathway: GesturePathway = GesturePathway.STATIC,
    mirror: bool = False,
) -> None:
    """Run live webcam ISL recognition loop with OpenCV HUD."""
    import cv2

    clf = SklearnLandmarkClassifier.load(classifier_path)
    core = SignLanguageCore(
        classifier=clf,
        feature_config=clf.feature_config,
        pathway=pathway,
        initial_mode=initial_mode,
    )

    prev_t = time.monotonic()
    fps = 0.0

    with FrameCapture(source=camera_index, mirror=mirror) as cap, MediaPipeHandExtractor(
        model_path=hand_model_path,
        num_hands=clf.feature_config.max_hands,
    ) as extractor:
        for frame in cap.frames():
            obs = extractor.detect(frame)
            pred, event, transcript = core.process_observation(obs)

            now = time.monotonic()
            dt = max(1e-6, now - prev_t)
            prev_t = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

            hud = render_hud(
                frame.image_bgr,
                obs,
                pred,
                event,
                transcript,
                fps=fps,
                dynamic_prediction=core.last_dynamic_prediction,
            )
            cv2.imshow("ISL Alphabet Translator", hud)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key in MODE_KEYMAP:
                core.set_mode(MODE_KEYMAP[key])
            elif key == ord(" "):
                core.assembler.commit_word()
            elif key in (13, 10):
                core.assembler.commit_sentence()
            elif key in (8, 127):
                core.assembler.backspace()
            elif key == ord("c"):
                core.assembler.clear()

    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time ISL alphabet recognizer")
    parser.add_argument("--model", required=True, help="Path to trained joblib static classifier")
    parser.add_argument(
        "--hand-model",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to MediaPipe hand_landmarker.task bundle",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument(
        "--mode",
        choices=[m.value for m in AppMode],
        default=AppMode.LETTER.value,
        help="Initial recognition mode",
    )
    parser.add_argument(
        "--pathway",
        choices=[p.value for p in GesturePathway],
        default=GesturePathway.STATIC.value,
        help="Recognition pathway ('static', 'dynamic' scaffold, or 'auto')",
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="Mirror webcam frames horizontally (must match training orientation!)",
    )
    args = parser.parse_args()
    run_live(
        classifier_path=args.model,
        hand_model_path=args.hand_model,
        camera_index=args.camera,
        initial_mode=AppMode(args.mode),
        pathway=GesturePathway(args.pathway),
        mirror=args.mirror,
    )


if __name__ == "__main__":
    main()
