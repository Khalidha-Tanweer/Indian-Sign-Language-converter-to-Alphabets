"""Stage 3: Modular frame-level classifier for the static ISL pathway.

Output classes are never hardcoded: they are learned directly from the
configured ISL dataset labels. Saved model bundles also store `feature_config`,
`task`, `gesture_pathway`, and optional `dataset_metadata` (source, licence,
class_mapping) so inference strictly matches training features and labels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Protocol

import numpy as np

from .features import FeatureConfig
from .types import GesturePathway, Prediction


class LandmarkClassifier(Protocol):
    """Protocol implemented by trainable and mock static classifiers."""

    classes: tuple[str, ...]

    def predict(self, features: np.ndarray, timestamp_ms: int) -> Prediction:
        ...


def build_prediction(
    probs: np.ndarray,
    classes: tuple[str, ...],
    timestamp_ms: int,
    min_confidence: float = 0.65,
    min_margin: float = 0.15,
    unknown_label: str = "OTHER",
) -> Prediction:
    """Convert raw probability vector into a gated Prediction dataclass."""
    p = np.asarray(probs, dtype=np.float32)
    order = np.argsort(p)
    top1_idx = int(order[-1])
    top1_prob = float(p[top1_idx])
    top2_prob = float(p[order[-2]]) if p.size > 1 else 0.0
    margin = top1_prob - top2_prob
    raw_top = classes[top1_idx]

    accepted = (
        raw_top != unknown_label
        and top1_prob >= min_confidence
        and margin >= min_margin
    )
    return Prediction(
        timestamp_ms=timestamp_ms,
        label=raw_top if accepted else None,
        confidence=top1_prob,
        margin=margin,
        probs=p,
        classes=classes,
        raw_top_label=raw_top,
        pathway=GesturePathway.STATIC,
    )


class SklearnLandmarkClassifier:
    """StandardScaler + MLP (or RBF-SVM) classifier with joblib persistence."""

    def __init__(
        self,
        model_type: str = "mlp",
        min_confidence: float = 0.65,
        min_margin: float = 0.15,
        feature_config: Optional[FeatureConfig] = None,
        task: str = "alphabet",
        dataset_metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.model_type = model_type
        self.min_confidence = min_confidence
        self.min_margin = min_margin
        self.feature_config = feature_config or FeatureConfig()
        self.task = task
        self.gesture_pathway = GesturePathway.STATIC.value
        self.dataset_metadata = dataset_metadata or {}
        self.pipeline = None
        self.classes: tuple[str, ...] = ()

    def build_estimator(self, random_state: int = 42):
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        if self.model_type == "mlp":
            from sklearn.neural_network import MLPClassifier

            clf = MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                alpha=1e-3,
                batch_size=64,
                learning_rate_init=1e-3,
                max_iter=200,
                early_stopping=True,
                n_iter_no_change=15,
                random_state=random_state,
            )
        elif self.model_type == "svm":
            from sklearn.svm import SVC

            clf = SVC(
                C=5.0,
                kernel="rbf",
                gamma="scale",
                probability=True,
                random_state=random_state,
            )
        else:
            raise ValueError(f"Unsupported model_type: {self.model_type!r}")

        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    def fit(self, X: np.ndarray, y: np.ndarray, random_state: int = 42) -> "SklearnLandmarkClassifier":
        if len(X) == 0 or len(y) == 0:
            raise ValueError("Cannot train classifier on an empty dataset")
        if len(set(str(v) for v in y)) < 2:
            raise ValueError("Training requires at least 2 distinct class labels")
        self.pipeline = self.build_estimator(random_state=random_state)
        self.pipeline.fit(X, y)
        self.classes = tuple(str(c) for c in self.pipeline.classes_)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Classifier is not trained or loaded")
        return self.pipeline.predict_proba(X).astype(np.float32)

    def predict(self, features: np.ndarray, timestamp_ms: int) -> Prediction:
        x = np.asarray(features, dtype=np.float32).reshape(1, -1)
        probs = self.predict_proba(x)[0]
        return build_prediction(
            probs=probs,
            classes=self.classes,
            timestamp_ms=timestamp_ms,
            min_confidence=self.min_confidence,
            min_margin=self.min_margin,
        )

    def save(self, path: str | Path) -> None:
        import joblib

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "classes": self.classes,
                "model_type": self.model_type,
                "min_confidence": self.min_confidence,
                "min_margin": self.min_margin,
                "feature_config": self.feature_config.to_dict(),
                "task": self.task,
                "gesture_pathway": self.gesture_pathway,
                "dataset_metadata": self.dataset_metadata,
            },
            target,
        )

    @classmethod
    def load(cls, path: str | Path) -> "SklearnLandmarkClassifier":
        import joblib

        bundle = joblib.load(path)
        feat_dict = bundle.get("feature_config")
        feat_cfg = FeatureConfig.from_dict(feat_dict) if feat_dict else FeatureConfig()
        obj = cls(
            model_type=bundle["model_type"],
            min_confidence=bundle["min_confidence"],
            min_margin=bundle["min_margin"],
            feature_config=feat_cfg,
            task=bundle.get("task", "alphabet"),
            dataset_metadata=bundle.get("dataset_metadata", {}),
        )
        obj.pipeline = bundle["pipeline"]
        obj.classes = tuple(bundle["classes"])
        return obj
