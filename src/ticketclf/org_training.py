"""Train one workspace's queue and priority models from that organisation's own labelled tickets.

Same method as the research pipeline (`train.py`), sized for customer data:

1. Clean text (personal data scrubbed), drop very short texts, exact duplicates, and duplicates whose
   labels conflict. Every dropped row is counted in the training report, never silently.
2. Leave out classes with fewer than MIN_PER_CLASS examples (reported), so the split can stratify.
3. Group near-duplicates and split train / validation / test with the groups kept together, so a
   paraphrase of a test ticket is never in the training data.
4. Fit TF-IDF + logistic regression over a small grid; choose on validation macro F1.
5. Choose the human-review threshold on validation for the workspace's target accuracy.
6. Report test metrics once, with a majority-class baseline, per-class scores, the confusion matrix,
   calibration and latency. The model that ships is the one trained on the training split, i.e. the
   one these test numbers describe.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

from ticketclf.config import TARGETS
from ticketclf.data import drop_duplicates, near_duplicate_groups, split
from ticketclf.evaluate import choose_threshold, classification_metrics, expected_calibration_error, latency, per_class
from ticketclf.models import _logreg, _tfidf
from ticketclf.text import ticket_text

MIN_PER_CLASS = 10
MIN_ROWS = 100
MAX_ROWS = 100_000
GRID = [{"C": c, "class_weight": w} for c in (4.0, 16.0, 64.0) for w in (None, "balanced")]


class TrainingDataError(ValueError):
    """The labelled data cannot support a trustworthy model; the message says why."""


@dataclass
class PreparedTraining:
    data: pd.DataFrame
    report: dict


def prepare_labelled(df: pd.DataFrame) -> PreparedTraining:
    """`df` has columns subject, body, queue, priority (strings; subject may be empty)."""
    rows_in = len(df)
    work = pd.DataFrame(
        {
            "text": [ticket_text(s, b) for s, b in zip(df["subject"].fillna(""), df["body"].fillna(""), strict=True)],
            "queue": df["queue"].fillna("").astype(str).str.strip(),
            "priority": df["priority"].fillna("").astype(str).str.strip(),
        }
    )
    unlabelled = (work["queue"] == "") | (work["priority"] == "")
    work = work[~unlabelled]
    deduped, stats = drop_duplicates(work)
    excluded: dict[str, dict[str, int]] = {}
    keep = pd.Series(True, index=deduped.index)
    for t in TARGETS:
        counts = deduped[t].value_counts()
        rare = counts[counts < MIN_PER_CLASS]
        if len(rare):
            excluded[t] = {str(k): int(v) for k, v in rare.items()}
            keep &= ~deduped[t].isin(rare.index)
    data = deduped[keep].reset_index(drop=True)
    if len(data) > MAX_ROWS:
        data = data.sample(MAX_ROWS, random_state=42).reset_index(drop=True)
    report = {
        "rows_in": rows_in,
        "dropped_unlabelled": int(unlabelled.sum()),
        "dropped_too_short": int(len(work) - stats["after_length_filter"]),
        "dropped_exact_duplicates": stats["dropped_exact_duplicates"],
        "dropped_conflicting_duplicates": stats["dropped_conflicting_duplicates"],
        "excluded_rare_classes": excluded,
        "dropped_rare_class_rows": int((~keep).sum()),
        "rows_used": len(data),
        "min_per_class": MIN_PER_CLASS,
    }
    if len(data) < MIN_ROWS:
        raise TrainingDataError(
            f"{len(data)} usable labelled tickets after cleaning; at least {MIN_ROWS} are needed (classes need {MIN_PER_CLASS}+ examples each)."
        )
    for t in TARGETS:
        if data[t].nunique() < 2:
            raise TrainingDataError(f"'{t}' needs at least two classes with {MIN_PER_CLASS}+ examples each.")
    return PreparedTraining(data, report)


def _fit(x_train, y_train, x_val, y_val) -> tuple[Pipeline, dict, dict]:
    best = None
    for params in GRID:
        pipe = Pipeline([("tfidf", _tfidf()), ("clf", _logreg(params["C"], params["class_weight"]))])
        pipe.fit(x_train, y_train)
        m = classification_metrics(y_val, pipe.predict(x_val))
        if best is None or m["f1_macro"] > best[2]["f1_macro"] + 1e-9:
            best = (pipe, params, m)
    assert best is not None
    return best


def _round(d: dict) -> dict:
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()}


def _confidence_distribution(confidence: np.ndarray, bins: int = 10) -> dict[str, int | float]:
    hist, _ = np.histogram(confidence, bins=bins, range=(0, 1))
    total = float(len(confidence))
    mean_val = float(confidence.mean())
    median_val = float(np.median(confidence))
    result: dict[str, int | float] = {f"bin_{i}": int(c) for i, c in enumerate(hist)}
    result["total"] = total
    result["mean"] = mean_val
    result["median"] = median_val
    return result


def train_workspace_models(prepared: PreparedTraining, target_accuracy: dict[str, float]) -> tuple[dict, dict]:
    """Returns (bundle for `Predictor`, JSON-safe evaluation report)."""
    data = prepared.data
    started = datetime.now(UTC)
    groups = near_duplicate_groups(data["text"])
    train, val, test = split(data, groups)
    x_train, x_val, x_test = train["text"].tolist(), val["text"].tolist(), test["text"].tolist()
    targets: dict[str, dict] = {}
    metrics: dict[str, dict] = {}
    for t in TARGETS:
        y_train, y_val, y_test = train[t].to_numpy(), val[t].to_numpy(), test[t].to_numpy()
        pipe, params, val_m = _fit(x_train, y_train, x_val, y_val)
        labels = [str(c) for c in pipe.classes_]
        val_proba = pipe.predict_proba(x_val)
        val_conf = val_proba.max(axis=1)
        val_correct = pipe.classes_[val_proba.argmax(axis=1)] == y_val
        threshold = choose_threshold(val_conf, val_correct, target_accuracy[t])

        test_proba = pipe.predict_proba(x_test)
        test_pred = pipe.classes_[test_proba.argmax(axis=1)]
        test_conf = test_proba.max(axis=1)
        test_correct = test_pred == y_test
        auto = test_conf >= threshold
        majority = pd.Series(y_train).mode()[0]
        baseline = classification_metrics(y_test, np.full(len(y_test), majority))
        cm = confusion_matrix(y_test, test_pred, labels=labels)
        targets[t] = {"pipeline": pipe, "threshold": float(threshold)}
        metrics[t] = {
            "model": "tfidf_logreg",
            "params": params,
            "classes": labels,
            "class_counts_train": {str(k): int(v) for k, v in pd.Series(y_train).value_counts().items()},
            "validation": _round(val_m),
            "test": _round(classification_metrics(y_test, test_pred)),
            "baseline_majority_test": _round(baseline),
            # A model that does not beat "always predict the most common class" should not be activated.
            "beats_baseline": bool(classification_metrics(y_test, test_pred)["accuracy"] > baseline["accuracy"]),
            "per_class_test": per_class(y_test, test_pred, labels).to_dict(orient="records"),
            "confusion_matrix_test": {"labels": labels, "matrix": cm.tolist()},
            "calibration_ece_test": round(expected_calibration_error(test_conf, test_correct), 4),
            "review_threshold": round(float(threshold), 4),
            "target_accuracy": target_accuracy[t],
            "always_review": bool(threshold > 1),
            "test_share_without_review": round(float(auto.mean()), 4),
            "test_accuracy_without_review": round(float(test_correct[auto].mean()), 4) if auto.any() else None,
            "latency": _round(latency(pipe, x_test, single_n=min(100, len(x_test)))),
            "confidence_distribution": dict(
                **_confidence_distribution(test_conf, bins=10),
                mean=float(test_conf.mean()),
                median=float(__import__("numpy").median(test_conf)),
            ),
        }
    data_sha = hashlib.sha256("\n".join(data["text"] + "\t" + data["queue"] + "\t" + data["priority"]).encode()).hexdigest()
    version = f"{started:%Y%m%d-%H%M%S}-{data_sha[:6]}"
    report = {
        "version": version,
        "trained_at": started.isoformat(),
        "data": {**prepared.report, "split_sizes": {"train": len(train), "validation": len(val), "test": len(test)}, "sha256": data_sha},
        "targets": metrics,
    }
    bundle = {"targets": targets, "metadata": {"version": version, **{k: v for k, v in report.items() if k != "version"}}}
    return bundle, report
