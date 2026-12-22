"""Train & evaluate the static ISL landmark classifier without data leakage.

Split strategy:
  1. If the CSV provides explicit `train` / `val` / `test` labels in the `split`
     column, uses them verbatim and checks for file/signer overlap warnings.
  2. Otherwise, uses `GroupKFold` grouped by `signer_id` so the same signer's
     frames never leak between training and evaluation folds.

Reports:
  - Confusion matrix
  - Accuracy
  - Precision, Recall, and F1-score (per-class, macro, and weighted)

Never generates or trains on random/fabricated data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sign_lang.classifier import SklearnLandmarkClassifier
from sign_lang.dataset import DatasetConfig, load_landmark_csv
from sign_lang.evaluate import evaluate_classification
from sign_lang.features import FeatureConfig


def _print_report(title: str, report: dict) -> None:
    print(f"\n=== {title} ===")
    print(f"Samples: {report['samples']} | Classes: {len(report['labels'])}")
    print(f"Accuracy:          {report['accuracy']:.4f}")
    print(f"Macro Precision:   {report['macro_precision']:.4f}")
    print(f"Macro Recall:      {report['macro_recall']:.4f}")
    print(f"Macro F1-score:    {report['macro_f1']:.4f}")
    print(f"Weighted F1-score: {report['weighted_f1']:.4f}")
    print("Per-class metrics (precision / recall / f1 / support):")
    for lbl in report["labels"]:
        m = report["per_class"][lbl]
        print(
            f"  {lbl:>8s}: P={m['precision']:.3f}  R={m['recall']:.3f}  "
            f"F1={m['f1']:.3f}  n={m['support']}"
        )
    print(f"Top confusions: {report['top_confusions']}")
    print("Confusion matrix (rows=true, cols=pred):")
    header = "          " + " ".join(f"{lbl:>5s}" for lbl in report["labels"])
    print(header)
    for lbl, row in zip(report["labels"], report["confusion_matrix"]):
        print(f"  {lbl:>6s}: " + " ".join(f"{v:5d}" for v in row))


def _check_group_overlap(splits: np.ndarray, groups: np.ndarray) -> list[str]:
    warnings: list[str] = []
    by_split: dict[str, set[str]] = {}
    for sp, grp in zip(splits.tolist(), groups.tolist()):
        if sp in ("train", "val", "test") and grp and grp != "unknown":
            by_split.setdefault(sp, set()).add(grp)
    names = sorted(by_split.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlap = by_split[a] & by_split[b]
            if overlap:
                warnings.append(f"Signer leakage between '{a}' and '{b}': {sorted(overlap)}")
    return warnings


def main() -> None:
    parser = argparse.ArgumentParser(description="Train static ISL landmark classifier")
    parser.add_argument("--data", required=True, help="Real ISL landmark CSV path")
    parser.add_argument("--dataset-config", default=None, help="Optional dataset JSON config")
    parser.add_argument("--out", default="models/isl_static_mlp.joblib", help="Output model path")
    parser.add_argument("--report-out", default=None, help="Optional JSON evaluation report path")
    parser.add_argument("--model-type", choices=["mlp", "svm"], default="mlp")
    parser.add_argument("--min-confidence", type=float, default=0.65)
    parser.add_argument("--min-margin", type=float, default=0.15)
    args = parser.parse_args()

    bundle = load_landmark_csv(args.data)
    X: np.ndarray = bundle["X"]
    y: np.ndarray = bundle["y"]
    groups: np.ndarray = bundle["signer_id"]
    splits: np.ndarray = bundle["split"]

    # Load matching FeatureConfig & dataset provenance metadata
    ds_cfg: DatasetConfig | None = None
    if args.dataset_config:
        ds_cfg = DatasetConfig.load_json(args.dataset_config)
        feat_cfg = ds_cfg.feature_config
    else:
        sidecar = Path(args.data).with_suffix(".config.json")
        if sidecar.exists():
            ds_cfg = DatasetConfig.load_json(sidecar)
            feat_cfg = ds_cfg.feature_config
        else:
            feat_cfg = FeatureConfig()

    if X.shape[1] != feat_cfg.total_dim():
        raise ValueError(
            f"Feature dimension mismatch: CSV has {X.shape[1]} features, "
            f"FeatureConfig expects {feat_cfg.total_dim()}. Pass matching --dataset-config."
        )

    dataset_metadata = {
        "name": ds_cfg.name if ds_cfg else "UNSPECIFIED",
        "language": "ISL",
        "source_url": ds_cfg.source_url if ds_cfg else "UNSPECIFIED",
        "licence": ds_cfg.licence if ds_cfg else "UNSPECIFIED",
        "class_mapping": ds_cfg.class_mapping if ds_cfg else {},
        "gesture_pathway": "static",
    }
    task = ds_cfg.task if ds_cfg else "alphabet"

    has_explicit_split = bool(set(splits.tolist()) & {"train", "val", "test"})
    report: dict | None = None

    if has_explicit_split:
        for warn in _check_group_overlap(splits, groups):
            print(f"WARNING: {warn}")

        tr_mask = splits == "train"
        ev_mask = (splits == "test") if np.any(splits == "test") else (splits == "val")
        ev_name = "test" if np.any(splits == "test") else "val"

        if not np.any(tr_mask) or not np.any(ev_mask):
            raise ValueError("Explicit split CSV must contain 'train' and at least one of 'val'/'test'")

        eval_clf = SklearnLandmarkClassifier(
            model_type=args.model_type,
            min_confidence=args.min_confidence,
            min_margin=args.min_margin,
            feature_config=feat_cfg,
            task=task,
            dataset_metadata=dataset_metadata,
        ).fit(X[tr_mask], y[tr_mask])
        preds = [eval_clf.classes[int(np.argmax(p))] for p in eval_clf.predict_proba(X[ev_mask])]
        report = evaluate_classification(y[ev_mask].tolist(), preds)
        _print_report(f"Explicit '{ev_name}' split evaluation", report)
    else:
        unique_groups = sorted(set(groups.tolist()))
        if len(unique_groups) >= 2:
            from sklearn.model_selection import GroupKFold

            n_splits = min(5, len(unique_groups))
            gkf = GroupKFold(n_splits=n_splits)
            oof_true: list[str] = []
            oof_pred: list[str] = []
            for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups), start=1):
                clf = SklearnLandmarkClassifier(
                    model_type=args.model_type,
                    min_confidence=args.min_confidence,
                    min_margin=args.min_margin,
                    feature_config=feat_cfg,
                    task=task,
                    dataset_metadata=dataset_metadata,
                ).fit(X[tr_idx], y[tr_idx], random_state=42 + fold)
                preds = [clf.classes[int(np.argmax(p))] for p in clf.predict_proba(X[va_idx])]
                oof_true.extend(y[va_idx].tolist())
                oof_pred.extend(preds)
                fold_rep = evaluate_classification(y[va_idx].tolist(), preds)
                print(
                    f"  Fold {fold} (held-out signer(s): {sorted(set(groups[va_idx]))}): "
                    f"acc={fold_rep['accuracy']:.3f}, macro_f1={fold_rep['macro_f1']:.3f}"
                )
            report = evaluate_classification(oof_true, oof_pred)
            _print_report("Out-of-fold unseen-signer evaluation (GroupKFold)", report)
        else:
            raise ValueError(
                "Only 1 signer group found and no explicit 'split' column provided. "
                "To avoid data leakage between train and test, collect >= 2 signers or "
                "provide leak-free explicit train/val/test assignments in the CSV."
            )

    if args.report_out and report is not None:
        rpath = Path(args.report_out)
        rpath.parent.mkdir(parents=True, exist_ok=True)
        with rpath.open("w", encoding="utf-8") as rf:
            json.dump(report, rf, indent=2, ensure_ascii=False)
        print(f"Saved evaluation report to {rpath}")

    final_clf = SklearnLandmarkClassifier(
        model_type=args.model_type,
        min_confidence=args.min_confidence,
        min_margin=args.min_margin,
        feature_config=feat_cfg,
        task=task,
        dataset_metadata=dataset_metadata,
    ).fit(X, y)
    final_clf.save(args.out)
    print(f"Saved final ISL static model to {args.out}")


if __name__ == "__main__":
    main()
