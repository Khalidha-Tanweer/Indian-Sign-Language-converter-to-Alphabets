"""Unit and simulated-stream tests for the corrected ISL pipeline.

Covers:
  - 1-hand and 2-hand feature extraction (handedness, position, orientation, inter-hand)
  - Configurable FeatureConfig dimensions and temporal sequence tensor packing
  - Configurable ISL dataset loader (original label preservation, manifest, leakage checks)
  - Separate static vs. dynamic pathways (dynamic stub explicitly unimplemented)
  - Multi-hand velocity gating, double-letter debouncing, word/sentence/idle modes
  - Full evaluation metrics: confusion matrix, accuracy, precision, recall, F1, CER, WER
"""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sign_lang.assembler import AssemblerConfig, TranscriptAssembler
from sign_lang.dataset import DatasetConfig, ISLDatasetLoader
from sign_lang.dynamic import DualPathwayRouter, DynamicConfig, UnimplementedDynamicClassifier
from sign_lang.evaluate import (
    character_error_rate,
    compute_confusion_matrix,
    evaluate_classification,
    evaluate_sentence_batch,
    evaluate_word_batch,
    word_error_rate,
)
from sign_lang.features import (
    MIDDLE_MCP,
    WRIST,
    FeatureConfig,
    augment_landmarks,
    build_sequence_tensor,
    extract_observation_features,
    normalize_landmarks,
)
from sign_lang.pipeline import SignLanguageCore
from sign_lang.temporal import TemporalConfig
from sign_lang.types import AppMode, GesturePathway, HandLandmarks, HandObservation, Prediction


def make_hand_pts(scale: float = 1.0, offset=(0.5, 0.5, 0.0), mirror_x: bool = False) -> np.ndarray:
    """Create deterministic synthetic (21, 3) landmarks for unit testing geometry."""
    pts = np.zeros((21, 3), dtype=np.float32)
    for i in range(1, 21):
        finger = (i - 1) // 4
        joint = (i - 1) % 4 + 1
        pts[i] = [(finger - 2) * 0.04, -joint * 0.06, -0.005 * joint]
    pts[MIDDLE_MCP] = [0.0, -0.15, 0.0]
    if mirror_x:
        pts[:, 0] = -pts[:, 0]
    return pts * scale + np.asarray(offset, dtype=np.float32)


def make_obs(
    ts_ms: int,
    include_left: bool = False,
    include_right: bool = True,
    left_offset=(0.35, 0.5, 0.0),
    right_offset=(0.65, 0.5, 0.0),
) -> HandObservation:
    hands: list[HandLandmarks] = []
    if include_left:
        hands.append(
            HandLandmarks(
                landmarks=make_hand_pts(offset=left_offset, mirror_x=True),
                handedness="Left",
                detection_score=0.95,
            )
        )
    if include_right:
        hands.append(
            HandLandmarks(
                landmarks=make_hand_pts(offset=right_offset),
                handedness="Right",
                detection_score=0.96,
            )
        )
    return HandObservation(timestamp_ms=ts_ms, hands=tuple(hands))


def make_prediction(label: str, confidence: float, classes: tuple[str, ...], ts_ms: int) -> Prediction:
    n = len(classes)
    rem = (1.0 - confidence) / max(1, n - 1)
    probs = np.full(n, rem, dtype=np.float32)
    probs[classes.index(label)] = confidence
    return Prediction(
        timestamp_ms=ts_ms,
        label=label,
        confidence=confidence,
        margin=confidence - rem,
        probs=probs,
        classes=classes,
        raw_top_label=label,
    )


class MockSequenceClassifier:
    def __init__(self, classes: tuple[str, ...]) -> None:
        self.classes = classes
        self.current_label = classes[0]
        self.current_conf = 0.95

    def predict(self, features: np.ndarray, timestamp_ms: int) -> Prediction:
        return make_prediction(self.current_label, self.current_conf, self.classes, timestamp_ms)


class TestISLFeatures(unittest.TestCase):
    def test_handedness_preserved_by_default(self) -> None:
        left_pts = make_hand_pts(offset=(0.3, 0.5, 0.0), mirror_x=True)
        right_pts = make_hand_pts(offset=(0.3, 0.5, 0.0), mirror_x=False)
        nl = normalize_landmarks(left_pts, handedness="Left")  # mirror_left_to_right=False
        nr = normalize_landmarks(right_pts, handedness="Right")
        np.testing.assert_allclose(nl[WRIST], [0.0, 0.0, 0.0], atol=1e-6)
        self.assertFalse(np.allclose(nl, nr))

    def test_one_hand_and_two_hand_feature_configs(self) -> None:
        cfg_2h = FeatureConfig(max_hands=2)
        cfg_1h = FeatureConfig(max_hands=1)
        cfg_minimal = FeatureConfig(
            max_hands=1,
            include_geometry=False,
            include_position=False,
            include_orientation=False,
            include_presence_mask=False,
        )

        obs_2h = make_obs(0, include_left=True, include_right=True)
        obs_1h = make_obs(0, include_left=False, include_right=True)
        obs_0h = HandObservation(timestamp_ms=0, hands=())

        v_2h = extract_observation_features(obs_2h, cfg_2h)
        v_1h_in_2h = extract_observation_features(obs_1h, cfg_2h)
        v_0h = extract_observation_features(obs_0h, cfg_2h)

        self.assertEqual(v_2h.shape, (cfg_2h.total_dim(),))
        self.assertEqual(v_1h_in_2h.shape, (cfg_2h.total_dim(),))
        self.assertEqual(extract_observation_features(obs_1h, cfg_1h).shape, (cfg_1h.total_dim(),))
        self.assertEqual(extract_observation_features(obs_1h, cfg_minimal).shape, (63,))
        # Hand position change changes feature vector when include_position=True
        obs_shifted = make_obs(0, include_left=False, include_right=True, right_offset=(0.2, 0.8, 0.0))
        self.assertFalse(np.allclose(v_1h_in_2h, extract_observation_features(obs_shifted, cfg_2h)))
        # Two-hand observation differs from one-hand observation (left slot + inter-hand cues)
        self.assertFalse(np.allclose(v_2h, v_1h_in_2h))
        np.testing.assert_allclose(v_0h, 0.0)

    def test_sequence_tensor_and_augmentation(self) -> None:
        cfg = FeatureConfig(max_hands=2)
        frames = [extract_observation_features(make_obs(i * 33, True, True), cfg) for i in range(5)]
        seq, mask = build_sequence_tensor(frames, target_length=10, append_deltas=True)
        self.assertEqual(seq.shape, (10, cfg.total_dim() * 2))
        self.assertEqual(int(mask.sum()), 5)

        rng = np.random.default_rng(7)
        pts = normalize_landmarks(make_hand_pts())
        self.assertFalse(np.allclose(pts, augment_landmarks(pts, rng)))


class TestISLDatasetAndDynamicPathway(unittest.TestCase):
    def test_folder_loader_preserves_original_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Use arbitrary labels to verify zero hardcoded alphabet filtering
            for lbl in ("label_alpha", "J", "Z", "custom_sign"):
                d = root / lbl
                d.mkdir()
                (d / "sample1.jpg").write_bytes(b"")

            cfg = DatasetConfig(
                name="test_layout",
                root_dir=str(root),
                media_type="image",
                task="alphabet",
            )
            loader = ISLDatasetLoader(cfg)
            records = loader.load_records()
            summary = loader.summarize(records)
            self.assertEqual(set(summary.classes), {"J", "Z", "custom_sign", "label_alpha"})
            self.assertEqual(summary.original_to_mapped["J"], "J")
            self.assertEqual(summary.original_to_mapped["Z"], "Z")

    def test_manifest_loader_detects_signer_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["path", "label", "signer_id", "split", "gesture_type"])
                w.writerow(["a.mp4", "CLASS_1", "s01", "train", "dynamic"])
                w.writerow(["b.mp4", "CLASS_1", "s01", "test", "dynamic"])
            cfg = DatasetConfig(manifest_path=str(manifest), media_type="video", task="word")
            loader = ISLDatasetLoader(cfg)
            recs = loader.load_records()
            warnings = loader.check_split_leakage(recs)
            self.assertTrue(any("s01" in msg for msg in warnings))
            self.assertEqual(recs[0].gesture_type, "dynamic")

    def test_dynamic_pathway_explicitly_unimplemented(self) -> None:
        router = DualPathwayRouter(
            pathway=GesturePathway.DYNAMIC,
            dynamic_config=DynamicConfig(sequence_length=8, min_frames_to_predict=3),
            dynamic_classifier=UnimplementedDynamicClassifier(),
        )
        cfg = FeatureConfig(max_hands=2)
        pred = None
        for i in range(4):
            f = extract_observation_features(make_obs(i * 33, True, True), cfg)
            pred = router.update_dynamic(i * 33, f, num_hands=2, present=True)
        self.assertIsNotNone(pred)
        self.assertFalse(pred.implemented)
        self.assertEqual(pred.status, "not_implemented_untested")
        self.assertIsNone(pred.label)


class TestTemporalAndModes(unittest.TestCase):
    def _run_hold(self, core, clf, label, start_ms, duration_ms, step_ms=40, two_hand=True):
        clf.current_label = label
        clf.current_conf = 0.95
        emitted: list[str] = []
        for ts in range(start_ms, start_ms + duration_ms, step_ms):
            obs = make_obs(ts, include_left=two_hand, include_right=True)
            _, ev, _ = core.process_observation(obs)
            if ev.emitted_letter is not None:
                emitted.append(ev.emitted_letter)
        return emitted

    def _run_motion(self, core, clf, start_ms, duration_ms, step_ms=40):
        clf.current_label = "B"
        clf.current_conf = 0.90
        emitted: list[str] = []
        for idx, ts in enumerate(range(start_ms, start_ms + duration_ms, step_ms)):
            offset_y = 0.30 if (idx % 2 == 0) else 0.70
            obs = make_obs(ts, include_left=True, include_right=True, right_offset=(0.65, offset_y, 0.0))
            _, ev, _ = core.process_observation(obs)
            if ev.emitted_letter is not None:
                emitted.append(ev.emitted_letter)
        return emitted

    def _run_no_hand(self, core, start_ms, duration_ms, step_ms=100):
        for ts in range(start_ms, start_ms + duration_ms, step_ms):
            core.process_observation(HandObservation(timestamp_ms=ts, hands=()))

    def test_letter_word_sentence_and_idle_modes(self) -> None:
        classes = ("H", "E", "L", "O", "I", "K", "B")
        clf = MockSequenceClassifier(classes)
        core = SignLanguageCore(
            classifier=clf,
            feature_config=FeatureConfig(max_hands=2),
            temporal_config=TemporalConfig(hold_duration_ms=200, release_duration_ms=120, ema_alpha=0.6),
            assembler_config=AssemblerConfig(word_gap_ms=700, sentence_gap_ms=1500, enable_word_suggestion=False),
            initial_mode=AppMode.LETTER,
        )
        # Letter mode debounces held two-hand sign and blocks motion phantoms
        self.assertEqual(self._run_hold(core, clf, "H", 0, 800), ["H"])
        self.assertEqual(self._run_motion(core, clf, 800, 320), [])

        # Word mode supports double letters + pause commit
        core.set_mode(AppMode.WORD)
        t = 1200
        for ch in ("H", "E", "L", "L", "O"):
            self._run_hold(core, clf, ch, t, 360)
            t += 360
            self._run_motion(core, clf, t, 200)
            t += 200
        self.assertEqual(core.assembler.state.current_word, "HELLO")
        self._run_no_hand(core, t, 900)
        self.assertEqual(core.assembler.state.last_committed_word, "HELLO")

        # Sentence mode commits multiple words
        core.set_mode(AppMode.SENTENCE)
        t += 900
        for word in ("HI", "OK"):
            for ch in word:
                self._run_hold(core, clf, ch, t, 360)
                t += 360
                self._run_motion(core, clf, t, 200)
                t += 200
            self._run_no_hand(core, t, 900)
            t += 900
        self._run_no_hand(core, t, 1700)
        self.assertEqual(core.assembler.state.last_committed_sentence, "Hi ok.")

        # Idle suppresses output
        core.set_mode(AppMode.IDLE)
        self.assertEqual(self._run_hold(core, clf, "H", t + 2000, 600), [])
        self.assertEqual(core.assembler.state.last_letter, "")

    def test_spell_check_preserves_raw_history(self) -> None:
        assembler = TranscriptAssembler(AssemblerConfig(enable_word_suggestion=True))
        assembler.set_mode(AppMode.WORD)
        assembler.state.current_word = "HELO"
        self.assertEqual(assembler.commit_word(), "HELLO")
        self.assertEqual(assembler.state.raw_history, ["HELO"])


class TestEvaluationMetrics(unittest.TestCase):
    def test_confusion_matrix_precision_recall_f1_cer_wer(self) -> None:
        labels, mat = compute_confusion_matrix(["A", "A", "B", "C"], ["A", "B", "B", "C"])
        self.assertEqual(labels, ["A", "B", "C"])
        self.assertEqual(mat, [[1, 1, 0], [0, 1, 0], [0, 0, 1]])

        rep = evaluate_classification(["A", "A", "B", "C"], ["A", "B", "B", "C"])
        self.assertAlmostEqual(rep["accuracy"], 0.75)
        self.assertAlmostEqual(rep["per_class"]["A"]["precision"], 1.0)
        self.assertAlmostEqual(rep["per_class"]["A"]["recall"], 0.5)
        self.assertAlmostEqual(rep["per_class"]["B"]["precision"], 0.5)
        self.assertAlmostEqual(rep["per_class"]["B"]["recall"], 1.0)
        self.assertIn("macro_precision", rep)
        self.assertIn("macro_recall", rep)
        self.assertIn("macro_f1", rep)
        self.assertIn("weighted_f1", rep)

        ec = character_error_rate("HELLO", "HELO")
        self.assertEqual((ec.substitutions, ec.insertions, ec.deletions), (0, 0, 1))
        self.assertAlmostEqual(word_error_rate("I want water.", "I want paper").error_rate, 1 / 3)
        self.assertAlmostEqual(evaluate_word_batch([("HELLO", "HELLO"), ("WORD", "WORN")])["cer"], 1 / 9)
        self.assertAlmostEqual(
            evaluate_sentence_batch([("Hi friend", "Hi friend."), ("Thank you", "Thanks you")])["wer"],
            1 / 4,
        )


if __name__ == "__main__":
    unittest.main()
