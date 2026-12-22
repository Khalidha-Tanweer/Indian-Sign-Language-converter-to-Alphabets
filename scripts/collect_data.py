"""Collect labelled 1- or 2-hand ISL landmark samples from a webcam or dataset.

No sign-language classes are hardcoded: pass `--labels` explicitly or supply
a `--dataset-config` JSON file created from `configs/isl_dataset.template.json`.

Static mode (`--gesture-type static`):
    Appends rows to CSV:
    label, original_label, signer_id, session_id, split, gesture_type, num_hands, f0, ...

Dynamic / sequence mode (`--gesture-type dynamic`):
    Saves variable-length landmark feature clips to an NPZ archive so movement-
    based ISL alphabet/word models can be trained later without mixing static
    and dynamic representations.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sign_lang.capture import FrameCapture
from sign_lang.dataset import DatasetConfig
from sign_lang.features import FeatureConfig, extract_observation_features
from sign_lang.landmarks import DEFAULT_MODEL_PATH, HAND_CONNECTIONS, MediaPipeHandExtractor


def _resolve_labels_and_config(args: argparse.Namespace) -> tuple[list[str], FeatureConfig, DatasetConfig]:
    if args.dataset_config:
        ds_cfg = DatasetConfig.load_json(args.dataset_config)
        feat_cfg = ds_cfg.feature_config
        if args.labels:
            labels = [x.strip() for x in args.labels.split(",") if x.strip()]
        elif ds_cfg.include_classes:
            labels = list(ds_cfg.include_classes)
        elif ds_cfg.class_mapping:
            labels = sorted(set(ds_cfg.class_mapping.keys()))
        else:
            raise ValueError(
                "No labels found. Pass --labels or populate include_classes/class_mapping in --dataset-config."
            )
    else:
        if not args.labels:
            raise ValueError(
                "ISL classes are not hardcoded. Provide --labels or --dataset-config."
            )
        labels = [x.strip() for x in args.labels.split(",") if x.strip()]
        feat_cfg = FeatureConfig(
            max_hands=args.max_hands,
            mirror_left_to_right=False,
        )
        ds_cfg = DatasetConfig(
            language="ISL",
            task=args.task,
            feature_config=feat_cfg,
        )
    return labels, feat_cfg, ds_cfg


def collect_static(
    output_csv: Path,
    signer_id: str,
    session_id: str,
    split: str,
    labels: list[str],
    samples_per_label: int,
    hand_model: Path,
    camera_index: int,
    feature_config: FeatureConfig,
    ds_cfg: DatasetConfig,
    mirror: bool,
) -> None:
    import cv2

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    feat_dim = feature_config.total_dim()
    write_header = not output_csv.exists()

    # Save sidecar feature config so training matches extraction verbatim
    sidecar = output_csv.with_suffix(".config.json")
    with sidecar.open("w", encoding="utf-8") as sf:
        json.dump(ds_cfg.to_dict(), sf, indent=2, ensure_ascii=False)

    with output_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            header = [
                "label",
                "original_label",
                "signer_id",
                "session_id",
                "split",
                "gesture_type",
                "num_hands",
            ] + [f"f{i}" for i in range(feat_dim)]
            writer.writerow(header)

        with FrameCapture(source=camera_index, mirror=mirror) as cap, MediaPipeHandExtractor(
            model_path=hand_model,
            num_hands=feature_config.max_hands,
        ) as extractor:
            for original_label in labels:
                mapped_label = ds_cfg.map_label(original_label)
                while True:
                    frame = cap.read()
                    if frame is None:
                        return
                    obs = extractor.detect(frame)
                    view = frame.image_bgr.copy()
                    h, w = view.shape[:2]
                    for hand in obs.hands:
                        pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in hand.landmarks]
                        for a, b in HAND_CONNECTIONS:
                            cv2.line(view, pts[a], pts[b], (255, 210, 80), 2)
                    cv2.putText(
                        view,
                        f"ISL NEXT: '{original_label}' (hands={obs.num_hands}) | SPACE=record  S=skip  Q=quit",
                        (12, 32),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (255, 255, 255),
                        2,
                    )
                    cv2.imshow("Collect ISL Landmarks (Static)", view)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        cv2.destroyAllWindows()
                        return
                    if key == ord("s"):
                        count = -1
                        break
                    if key == ord(" "):
                        count = 0
                        break
                if count == -1:
                    continue

                last_saved = 0.0
                while count < samples_per_label:
                    frame = cap.read()
                    if frame is None:
                        return
                    obs = extractor.detect(frame)
                    view = frame.image_bgr.copy()
                    h, w = view.shape[:2]

                    now = time.monotonic()
                    if obs.present and (now - last_saved) >= 0.05:
                        feats = extract_observation_features(obs, config=feature_config)
                        writer.writerow(
                            [
                                mapped_label,
                                original_label,
                                signer_id,
                                session_id,
                                split,
                                "static",
                                obs.num_hands,
                            ]
                            + [f"{v:.6f}" for v in feats.tolist()]
                        )
                        count += 1
                        last_saved = now

                    for hand in obs.hands:
                        pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in hand.landmarks]
                        for a, b in HAND_CONNECTIONS:
                            cv2.line(view, pts[a], pts[b], (80, 220, 80), 2)

                    cv2.putText(
                        view,
                        f"RECORDING '{original_label}': {count}/{samples_per_label} (hands={obs.num_hands})",
                        (12, 32),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (80, 220, 80),
                        2,
                    )
                    cv2.imshow("Collect ISL Landmarks (Static)", view)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        cv2.destroyAllWindows()
                        return
                f.flush()
    cv2.destroyAllWindows()
    print(f"Saved static ISL samples to {output_csv} (config sidecar: {sidecar})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect labelled ISL hand-landmark data")
    parser.add_argument("--out", default="data/isl_landmarks.csv", help="Output CSV path")
    parser.add_argument("--signer", required=True, help="Unique signer ID (e.g. s01)")
    parser.add_argument("--session", default="session1", help="Lighting/session tag")
    parser.add_argument("--split", default="", choices=["", "train", "val", "test"])
    parser.add_argument("--task", default="alphabet", choices=["alphabet", "word"])
    parser.add_argument("--dataset-config", default=None, help="Path to ISL dataset JSON config")
    parser.add_argument("--labels", default="", help="Comma-separated exact ISL labels to record")
    parser.add_argument("--max-hands", type=int, choices=[1, 2], default=2)
    parser.add_argument("--samples", type=int, default=150, help="Samples per label")
    parser.add_argument("--hand-model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--mirror", action="store_true", help="Flip camera frames horizontally")
    args = parser.parse_args()

    labels, feat_cfg, ds_cfg = _resolve_labels_and_config(args)
    collect_static(
        output_csv=Path(args.out),
        signer_id=args.signer,
        session_id=args.session,
        split=args.split,
        labels=labels,
        samples_per_label=args.samples,
        hand_model=Path(args.hand_model),
        camera_index=args.camera,
        feature_config=feat_cfg,
        ds_cfg=ds_cfg,
        mirror=args.mirror,
    )


if __name__ == "__main__":
    main()
