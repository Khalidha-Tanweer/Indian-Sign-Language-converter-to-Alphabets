"""Configurable dataset loader for labelled ISL images, videos, and landmarks.

Design rules:
  - Preserves exact original class labels from the dataset (no hardcoded alphabet).
  - Supports both image datasets (static/frame-based) and video datasets
    (dynamic alphabet signs and future word-level recognition).
  - Tracks dataset source, licence, citation, task ("alphabet" or "word"),
    signer/session metadata, and explicit train/val/test split assignments.
  - Never fabricates samples, labels, or licences.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from .features import FeatureConfig

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})


@dataclass
class DatasetConfig:
    """Metadata and schema describing an ISL dataset on disk."""

    name: str = "UNSPECIFIED"
    language: str = "ISL"
    task: str = "alphabet"  # "alphabet" initially; "word" for future extension
    source_url: str = "UNSPECIFIED"
    licence: str = "UNSPECIFIED"
    citation: str = ""
    root_dir: str = ""
    media_type: str = "image"  # "image", "video", or "landmark_csv"
    manifest_path: Optional[str] = None
    hand_model_path: str = "models/hand_landmarker.task"
    # Explicit mapping from original dataset folder/label -> target model label.
    # When empty, original labels are preserved verbatim (identity mapping).
    class_mapping: dict[str, str] = field(default_factory=dict)
    # Optional per-class gesture type tag: "static" or "dynamic" (defaults to "unspecified")
    gesture_types: dict[str, str] = field(default_factory=dict)
    # Optional explicit list of classes to include; empty means include all discovered classes
    include_classes: list[str] = field(default_factory=list)
    feature_config: FeatureConfig = field(default_factory=FeatureConfig)
    notes: str = ""

    def map_label(self, original_label: str) -> str:
        """Map an original dataset label using class_mapping (identity by default)."""
        return self.class_mapping.get(original_label, original_label)

    def get_gesture_type(self, original_label: str) -> str:
        mapped = self.map_label(original_label)
        return self.gesture_types.get(original_label, self.gesture_types.get(mapped, "unspecified"))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["feature_config"] = self.feature_config.to_dict()
        return d

    def save_json(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load_json(cls, path: str | Path) -> "DatasetConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            raw = json.load(f)
        feat_raw = raw.pop("feature_config", None)
        feat_cfg = FeatureConfig.from_dict(feat_raw) if feat_raw else FeatureConfig()
        return cls(feature_config=feat_cfg, **raw)


@dataclass(frozen=True)
class DatasetRecord:
    """Single labelled media item (image or video clip) referencing a real file."""

    path: Path
    original_label: str
    label: str
    media_type: str  # "image" or "video"
    gesture_type: str = "unspecified"  # "static", "dynamic", or "unspecified"
    signer_id: str = "unknown"
    session_id: str = "unknown"
    split: str = ""  # optional: "train", "val", "test"


@dataclass(frozen=True)
class DatasetSummary:
    """Audit summary of discovered classes and split/signer distribution."""

    total_samples: int
    classes: tuple[str, ...]
    original_to_mapped: dict[str, str]
    counts_by_class: dict[str, int]
    counts_by_split: dict[str, int]
    signers: tuple[str, ...]
    gesture_type_counts: dict[str, int]


class ISLDatasetLoader:
    """Loads labelled ISL image or video datasets from folders or CSV manifests.

    Supported layouts:
      1. Folder-per-class: `root_dir/<original_label>/*.(jpg|png|mp4|...)`
         Preserves every folder name verbatim unless `class_mapping` overrides it.
      2. CSV manifest: columns `path`, `label` (required), plus optional
         `original_label`, `signer_id`, `session_id`, `split`, `gesture_type`, `media_type`.
    """

    def __init__(self, config: DatasetConfig) -> None:
        self.config = config
        if config.media_type not in ("image", "video", "landmark_csv"):
            raise ValueError(f"Unsupported media_type: {config.media_type!r}")
        if config.task not in ("alphabet", "word"):
            raise ValueError(f"Unsupported task: {config.task!r}")

    def load_records(self) -> list[DatasetRecord]:
        if self.config.manifest_path:
            return self._load_from_manifest(Path(self.config.manifest_path))
        if self.config.media_type == "landmark_csv":
            raise ValueError("landmark_csv datasets should be loaded via load_landmark_csv()")
        if not self.config.root_dir:
            raise ValueError("DatasetConfig requires either root_dir or manifest_path")
        return self._load_from_folders(Path(self.config.root_dir))

    def _allowed(self, original_label: str, mapped_label: str) -> bool:
        if not self.config.include_classes:
            return True
        allowed_set = set(self.config.include_classes)
        return original_label in allowed_set or mapped_label in allowed_set

    def _load_from_folders(self, root: Path) -> list[DatasetRecord]:
        if not root.exists():
            raise FileNotFoundError(f"Dataset root directory not found: {root}")

        valid_exts = IMAGE_EXTENSIONS if self.config.media_type == "image" else VIDEO_EXTENSIONS
        records: list[DatasetRecord] = []

        for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            original_label = class_dir.name
            mapped_label = self.config.map_label(original_label)
            if not self._allowed(original_label, mapped_label):
                continue

            gtype = self.config.get_gesture_type(original_label)
            for item in sorted(class_dir.rglob("*")):
                if item.is_file() and item.suffix.lower() in valid_exts:
                    records.append(
                        DatasetRecord(
                            path=item,
                            original_label=original_label,
                            label=mapped_label,
                            media_type=self.config.media_type,
                            gesture_type=gtype,
                        )
                    )
        return records

    def _load_from_manifest(self, manifest_path: Path) -> list[DatasetRecord]:
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest CSV not found: {manifest_path}")

        base_dir = Path(self.config.root_dir) if self.config.root_dir else manifest_path.parent
        records: list[DatasetRecord] = []

        with manifest_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "path" not in reader.fieldnames or "label" not in reader.fieldnames:
                raise ValueError("Manifest CSV must contain at least 'path' and 'label' columns")

            for row in reader:
                rel_path = row["path"].strip()
                if not rel_path:
                    continue
                original_label = (row.get("original_label") or row["label"]).strip()
                mapped_label = self.config.map_label(row["label"].strip())
                if not self._allowed(original_label, mapped_label):
                    continue

                full_path = Path(rel_path)
                if not full_path.is_absolute():
                    full_path = base_dir / full_path

                suffix = full_path.suffix.lower()
                inferred_type = (
                    "video" if suffix in VIDEO_EXTENSIONS else "image"
                )
                media_type = (row.get("media_type") or inferred_type).strip().lower()
                gtype = (row.get("gesture_type") or self.config.get_gesture_type(original_label)).strip().lower()

                records.append(
                    DatasetRecord(
                        path=full_path,
                        original_label=original_label,
                        label=mapped_label,
                        media_type=media_type,
                        gesture_type=gtype,
                        signer_id=(row.get("signer_id") or "unknown").strip(),
                        session_id=(row.get("session_id") or "unknown").strip(),
                        split=(row.get("split") or "").strip().lower(),
                    )
                )
        return records

    @staticmethod
    def summarize(records: list[DatasetRecord]) -> DatasetSummary:
        counts_by_class: dict[str, int] = {}
        counts_by_split: dict[str, int] = {}
        gesture_counts: dict[str, int] = {}
        original_to_mapped: dict[str, str] = {}
        signers: set[str] = set()

        for rec in records:
            counts_by_class[rec.label] = counts_by_class.get(rec.label, 0) + 1
            split_key = rec.split if rec.split else "unassigned"
            counts_by_split[split_key] = counts_by_split.get(split_key, 0) + 1
            gesture_counts[rec.gesture_type] = gesture_counts.get(rec.gesture_type, 0) + 1
            original_to_mapped[rec.original_label] = rec.label
            signers.add(rec.signer_id)

        return DatasetSummary(
            total_samples=len(records),
            classes=tuple(sorted(counts_by_class.keys())),
            original_to_mapped=dict(sorted(original_to_mapped.items())),
            counts_by_class=dict(sorted(counts_by_class.items())),
            counts_by_split=dict(sorted(counts_by_split.items())),
            signers=tuple(sorted(signers)),
            gesture_type_counts=dict(sorted(gesture_counts.items())),
        )

    @staticmethod
    def check_split_leakage(records: list[DatasetRecord]) -> list[str]:
        """Detect exact file-path or signer overlap across explicit train/val/test splits."""
        warnings: list[str] = []
        split_signers: dict[str, set[str]] = {}
        split_paths: dict[str, set[str]] = {}

        for rec in records:
            sp = rec.split.lower()
            if sp not in ("train", "val", "test"):
                continue
            split_paths.setdefault(sp, set()).add(str(rec.path))
            if rec.signer_id and rec.signer_id != "unknown":
                split_signers.setdefault(sp, set()).add(rec.signer_id)

        splits = sorted(split_paths.keys())
        for i in range(len(splits)):
            for j in range(i + 1, len(splits)):
                a, b = splits[i], splits[j]
                path_overlap = split_paths[a] & split_paths[b]
                if path_overlap:
                    warnings.append(
                        f"File leakage between '{a}' and '{b}': {len(path_overlap)} overlapping paths"
                    )
                signer_overlap = split_signers.get(a, set()) & split_signers.get(b, set())
                if signer_overlap:
                    warnings.append(
                        f"Signer leakage between '{a}' and '{b}': {sorted(signer_overlap)}"
                    )
        return warnings


def load_landmark_csv(path: str | Path) -> dict[str, Any]:
    """Load extracted landmark feature CSV preserving original labels and metadata.

    Required header prefix:
      label, original_label, signer_id, session_id, split, gesture_type, num_hands, f0, ...
    Also accepts legacy 4-column prefix:
      label, signer_id, session_id, handedness, f0, ...
    """
    import numpy as np

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Landmark CSV not found: {csv_path}")

    xs: list[list[float]] = []
    labels: list[str] = []
    original_labels: list[str] = []
    signers: list[str] = []
    sessions: list[str] = []
    splits: list[str] = []
    gesture_types: list[str] = []

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            raise ValueError(f"Landmark CSV is empty: {csv_path}")

        feat_indices = [i for i, col in enumerate(header) if col.startswith("f") and col[1:].isdigit()]
        if not feat_indices:
            raise ValueError("Landmark CSV does not contain numeric feature columns (f0, f1, ...)")

        col_idx = {name: i for i, name in enumerate(header)}
        if "label" not in col_idx:
            raise ValueError("Landmark CSV must contain a 'label' column")

        for row in reader:
            if not row:
                continue
            lbl = row[col_idx["label"]].strip()
            labels.append(lbl)
            orig = row[col_idx["original_label"]].strip() if "original_label" in col_idx else lbl
            original_labels.append(orig)
            signers.append(row[col_idx["signer_id"]].strip() if "signer_id" in col_idx else "unknown")
            sessions.append(row[col_idx["session_id"]].strip() if "session_id" in col_idx else "unknown")
            splits.append(row[col_idx["split"]].strip().lower() if "split" in col_idx else "")
            gesture_types.append(
                row[col_idx["gesture_type"]].strip().lower() if "gesture_type" in col_idx else "unspecified"
            )
            xs.append([float(row[i]) for i in feat_indices])

    if not xs:
        raise ValueError(f"Landmark CSV contains no data rows: {csv_path}")

    return {
        "X": np.asarray(xs, dtype=np.float32),
        "y": np.asarray(labels),
        "original_labels": np.asarray(original_labels),
        "signer_id": np.asarray(signers),
        "session_id": np.asarray(sessions),
        "split": np.asarray(splits),
        "gesture_type": np.asarray(gesture_types),
        "feature_dim": len(feat_indices),
    }


def load_video_frames(video_path: str | Path, max_frames: Optional[int] = None, stride: int = 1):
    """Yield (timestamp_ms, frame_bgr) tuples from a labelled ISL video file."""
    import cv2

    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_idx = 0
    yielded = 0
    try:
        while True:
            ok, img = cap.read()
            if not ok or img is None:
                break
            if frame_idx % max(1, stride) == 0:
                ts_ms = int((frame_idx / fps) * 1000.0)
                yield ts_ms, img
                yielded += 1
                if max_frames is not None and yielded >= max_frames:
                    break
            frame_idx += 1
    finally:
        cap.release()
