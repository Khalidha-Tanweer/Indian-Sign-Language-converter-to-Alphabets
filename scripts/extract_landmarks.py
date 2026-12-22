"""Extract 1-/2-hand MediaPipe landmarks from a verified ISL dataset manifest.

Reads `configs/isl_dataset.json` (or --config), processes ONLY rows flagged as
usable (`split in {"train", "val", "test"}`), preserves original labels and
leak-free split assignments, and saves:
  - Feature CSV compatible with `sign_lang.dataset.load_landmark_csv()`
  - Matching `.config.json` sidecar
  - JSON extraction & hand-detection audit report (0/1/2-hand rates per class)
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sign_lang.dataset import DatasetConfig
from sign_lang.features import extract_observation_features
from sign_lang.landmarks import MediaPipeHandExtractor


def extract_from_manifest(
    config_path: Path,
    out_csv: Path,
    report_path: Path,
    min_detection_confidence: float = 0.55,
    log_every: int = 1000,
) -> dict:
    import cv2

    ds_cfg = DatasetConfig.load_json(config_path)
    feat_cfg = ds_cfg.feature_config
    if not ds_cfg.manifest_path:
        raise ValueError("DatasetConfig must specify manifest_path")

    manifest_path = Path(ds_cfg.manifest_path)
    root_dir = Path(ds_cfg.root_dir) if ds_cfg.root_dir else manifest_path.parent
    hand_model = Path(ds_cfg.hand_model_path)

    # Load usable rows only (zero corrupt, zero reference, zero duplicate leakage)
    usable_rows: list[dict[str, str]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("split", "").strip().lower() in ("train", "val", "test"):
                usable_rows.append(row)

    if not usable_rows:
        raise ValueError(f"No usable train/val/test rows found in {manifest_path}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    # Sidecar config so train.py automatically validates exact feature dimension
    sidecar_path = out_csv.with_suffix(".config.json")
    ds_cfg.save_json(sidecar_path)

    feat_dim = feat_cfg.total_dim()
    header = [
        "label",
        "original_label",
        "signer_id",
        "session_id",
        "split",
        "gesture_type",
        "num_hands",
        "path",
    ] + [f"f{i}" for i in range(feat_dim)]

    stats_by_class: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    stats_by_split: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    read_failures: list[str] = []
    missed_samples: dict[str, list[str]] = collections.defaultdict(list)
    total = len(usable_rows)
    extracted = 0
    missed = 0
    start_t = time.monotonic()

    with out_csv.open("w", newline="", encoding="utf-8") as fout, MediaPipeHandExtractor(
        model_path=hand_model,
        num_hands=feat_cfg.max_hands,
        min_detection_confidence=min_detection_confidence,
        mode="image",
    ) as extractor:
        writer = csv.writer(fout)
        writer.writerow(header)

        for idx, row in enumerate(usable_rows, start=1):
            rel_path = row["path"].strip()
            full_path = root_dir / rel_path
            label = row["label"].strip()
            orig_label = row.get("original_label", label).strip()
            split = row["split"].strip().lower()
            signer_id = row.get("signer_id", "unknown").strip()
            session_id = row.get("session_id", "unknown").strip()
            gesture_type = row.get("gesture_type", "unspecified").strip().lower()

            img = cv2.imread(str(full_path))
            if img is None:
                read_failures.append(rel_path)
                stats_by_class[label]["read_fail"] += 1
                stats_by_split[split]["read_fail"] += 1
                continue

            obs = extractor.detect_image(img, timestamp_ms=idx)
            stats_by_class[label]["total"] += 1
            stats_by_split[split]["total"] += 1
            stats_by_class[label][f"hands_{obs.num_hands}"] += 1
            stats_by_split[split][f"hands_{obs.num_hands}"] += 1

            if not obs.present:
                missed += 1
                if len(missed_samples[label]) < 5:
                    missed_samples[label].append(rel_path)
                continue

            feats = extract_observation_features(obs, config=feat_cfg)
            writer.writerow(
                [label, orig_label, signer_id, session_id, split, gesture_type, obs.num_hands, rel_path]
                + [f"{v:.6f}" for v in feats.tolist()]
            )
            extracted += 1

            if idx % log_every == 0 or idx == total:
                elapsed = time.monotonic() - start_t
                rate = idx / max(1e-6, elapsed)
                eta = (total - idx) / max(1e-6, rate)
                print(
                    f"[{idx}/{total}] extracted={extracted} missed={missed} "
                    f"rate={rate:.1f} img/s elapsed={elapsed:.1f}s eta={eta:.1f}s",
                    flush=True,
                )

    elapsed = time.monotonic() - start_t
    report = {
        "config": str(config_path),
        "manifest": str(manifest_path),
        "out_csv": str(out_csv),
        "hand_model_path": str(hand_model),
        "min_detection_confidence": min_detection_confidence,
        "feature_dim": feat_dim,
        "max_hands": feat_cfg.max_hands,
        "mirror_left_to_right": feat_cfg.mirror_left_to_right,
        "total_usable_input": total,
        "extracted_with_hands": extracted,
        "missed_zero_hands": missed,
        "read_failures_count": len(read_failures),
        "read_failures_sample": read_failures[:20],
        "overall_detection_rate": extracted / max(1, total - len(read_failures)),
        "elapsed_seconds": round(elapsed, 2),
        "by_split": {k: dict(sorted(v.items())) for k, v in sorted(stats_by_split.items())},
        "by_class": {k: dict(sorted(v.items())) for k, v in sorted(stats_by_class.items())},
        "missed_samples_by_class": {k: v for k, v in sorted(missed_samples.items())},
    }
    with report_path.open("w", encoding="utf-8") as rf:
        json.dump(report, rf, indent=2, ensure_ascii=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract MediaPipe landmarks from ISL manifest")
    parser.add_argument("--config", default="configs/isl_dataset.json")
    parser.add_argument("--out", default="data/realsign_landmarks.csv")
    parser.add_argument("--report", default="reports/realsign_extraction_report.json")
    parser.add_argument("--min-det-conf", type=float, default=0.55)
    parser.add_argument("--log-every", type=int, default=1000)
    args = parser.parse_args()

    rep = extract_from_manifest(
        config_path=Path(args.config),
        out_csv=Path(args.out),
        report_path=Path(args.report),
        min_detection_confidence=args.min_det_conf,
        log_every=args.log_every,
    )
    print(
        f"\nDONE: extracted={rep['extracted_with_hands']}/{rep['total_usable_input']} "
        f"(detection_rate={rep['overall_detection_rate']:.4f}, missed={rep['missed_zero_hands']}, "
        f"read_failures={rep['read_failures_count']}) in {rep['elapsed_seconds']}s"
    )
    print(f"Report saved to {args.report}")


if __name__ == "__main__":
    main()
