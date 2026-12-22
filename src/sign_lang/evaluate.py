"""Per-mode evaluation metrics: confusion matrix, precision/recall/F1, CER, and WER."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Optional, Sequence


@dataclass(frozen=True)
class EditCounts:
    """Levenshtein alignment breakdown for substitutions, insertions, and deletions."""

    substitutions: int
    insertions: int
    deletions: int
    reference_length: int

    @property
    def distance(self) -> int:
        return self.substitutions + self.insertions + self.deletions

    @property
    def error_rate(self) -> float:
        if self.reference_length == 0:
            return 0.0 if self.distance == 0 else 1.0
        return self.distance / self.reference_length


def levenshtein_alignment(reference: Sequence[str], hypothesis: Sequence[str]) -> EditCounts:
    """Compute Levenshtein edit distance with S/I/D counts via dynamic programming."""
    n, m = len(reference), len(hypothesis)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[""] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = "D"
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = "I"

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                back[i][j] = "M"
            else:
                sub = dp[i - 1][j - 1] + 1
                delete = dp[i - 1][j] + 1
                ins = dp[i][j - 1] + 1
                best = min(sub, delete, ins)
                dp[i][j] = best
                back[i][j] = "S" if best == sub else ("D" if best == delete else "I")

    s = ins = d = 0
    i, j = n, m
    while i > 0 or j > 0:
        op = back[i][j]
        if op == "M":
            i -= 1
            j -= 1
        elif op == "S":
            s += 1
            i -= 1
            j -= 1
        elif op == "D":
            d += 1
            i -= 1
        else:
            ins += 1
            j -= 1

    return EditCounts(substitutions=s, insertions=ins, deletions=d, reference_length=n)


def character_error_rate(reference: str, hypothesis: str) -> EditCounts:
    """Word-mode CER: edit rate over normalized characters."""
    ref = list(reference.strip().upper())
    hyp = list(hypothesis.strip().upper())
    return levenshtein_alignment(ref, hyp)


def word_error_rate(reference: str, hypothesis: str) -> EditCounts:
    """Sentence-mode WER: edit rate over whitespace-tokenized normalized words."""
    ref = [w.strip(".,!?;:").upper() for w in reference.split() if w.strip(".,!?;:")]
    hyp = [w.strip(".,!?;:").upper() for w in hypothesis.split() if w.strip(".,!?;:")]
    return levenshtein_alignment(ref, hyp)


def compute_confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Optional[Sequence[str]] = None,
) -> tuple[list[str], list[list[int]]]:
    """Return (ordered_labels, matrix) where rows=true and cols=predicted."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    ordered = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    index = {lbl: i for i, lbl in enumerate(ordered)}
    size = len(ordered)
    matrix = [[0] * size for _ in range(size)]
    for t, p in zip(y_true, y_pred):
        if t in index and p in index:
            matrix[index[t]][index[p]] += 1
    return ordered, matrix


def evaluate_classification(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Optional[Sequence[str]] = None,
) -> dict:
    """Compute confusion matrix, accuracy, precision, recall, and F1-score.

    Reports per-class metrics plus macro and weighted averages, and top confused pairs.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    total = len(y_true)
    if total == 0:
        return {
            "samples": 0,
            "labels": [],
            "confusion_matrix": [],
            "accuracy": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "weighted_precision": 0.0,
            "weighted_recall": 0.0,
            "weighted_f1": 0.0,
            "per_class": {},
            "top_confusions": [],
        }

    ordered, matrix = compute_confusion_matrix(y_true, y_pred, labels=labels)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)

    confusions: Counter[tuple[str, str]] = Counter()
    for t, p in zip(y_true, y_pred):
        if t != p:
            confusions[(t, p)] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    precs: list[float] = []
    recs: list[float] = []
    f1s: list[float] = []
    supports: list[int] = []

    for i, lbl in enumerate(ordered):
        tp = matrix[i][i]
        support = sum(matrix[i])
        pred_total = sum(matrix[r][i] for r in range(len(ordered)))
        prec = tp / pred_total if pred_total else 0.0
        rec = tp / support if support else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

        per_class[lbl] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": support,
        }
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)
        supports.append(support)

    n_cls = len(ordered)
    total_support = sum(supports) or 1

    return {
        "samples": total,
        "labels": ordered,
        "confusion_matrix": matrix,
        "accuracy": correct / total,
        "macro_precision": sum(precs) / n_cls,
        "macro_recall": sum(recs) / n_cls,
        "macro_f1": sum(f1s) / n_cls,
        "weighted_precision": sum(p * s for p, s in zip(precs, supports)) / total_support,
        "weighted_recall": sum(r * s for r, s in zip(recs, supports)) / total_support,
        "weighted_f1": sum(f * s for f, s in zip(f1s, supports)) / total_support,
        "per_class": per_class,
        "top_confusions": confusions.most_common(10),
    }


# Backward-compatible alias for letter-mode evaluation callers
evaluate_letter_predictions = evaluate_classification


def evaluate_word_batch(pairs: Sequence[tuple[str, str]]) -> dict:
    """Aggregate Word-mode metrics across (reference_word, predicted_word) trials."""
    if not pairs:
        return {"trials": 0, "exact_match": 0.0, "cer": 0.0}
    exact = 0
    s = ins = d = ref_len = 0
    for ref, hyp in pairs:
        if ref.strip().upper() == hyp.strip().upper():
            exact += 1
        ec = character_error_rate(ref, hyp)
        s += ec.substitutions
        ins += ec.insertions
        d += ec.deletions
        ref_len += ec.reference_length
    return {
        "trials": len(pairs),
        "exact_match": exact / len(pairs),
        "cer": (s + ins + d) / ref_len if ref_len else 0.0,
        "substitutions": s,
        "insertions": ins,
        "deletions": d,
    }


def evaluate_sentence_batch(pairs: Sequence[tuple[str, str]]) -> dict:
    """Aggregate Sentence-mode metrics across (reference_sentence, predicted_sentence) trials."""
    if not pairs:
        return {"trials": 0, "exact_match": 0.0, "wer": 0.0}
    exact = 0
    s = ins = d = ref_len = 0
    for ref, hyp in pairs:
        r_norm = " ".join(w.strip(".,!?;:").upper() for w in ref.split())
        h_norm = " ".join(w.strip(".,!?;:").upper() for w in hyp.split())
        if r_norm == h_norm:
            exact += 1
        ec = word_error_rate(ref, hyp)
        s += ec.substitutions
        ins += ec.insertions
        d += ec.deletions
        ref_len += ec.reference_length
    return {
        "trials": len(pairs),
        "exact_match": exact / len(pairs),
        "wer": (s + ins + d) / ref_len if ref_len else 0.0,
        "substitutions": s,
        "insertions": ins,
        "deletions": d,
    }
