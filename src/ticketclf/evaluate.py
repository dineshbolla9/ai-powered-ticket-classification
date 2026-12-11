"""Metrics, calibration, confidence thresholds, latency and plots."""

from __future__ import annotations

import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


def classification_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def per_class(y_true, y_pred, labels) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return pd.DataFrame({"class": labels, "precision": p, "recall": r, "f1": f, "support": s}).round(4)


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in itertools.pairwise(edges):
        m = (confidence > lo) & (confidence <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - confidence[m].mean())
    return float(ece)


def coverage_curve(confidence: np.ndarray, correct: np.ndarray) -> pd.DataFrame:
    """Accuracy of the predictions kept automatically, for each confidence threshold."""
    rows = []
    for t in np.round(np.arange(0.0, 1.0, 0.05), 2):
        keep = confidence >= t
        rows.append(
            {
                "threshold": float(t),
                "coverage": float(keep.mean()),
                "accuracy_auto": float(correct[keep].mean()) if keep.any() else np.nan,
                "accuracy_review": float(correct[~keep].mean()) if (~keep).any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def choose_threshold(confidence: np.ndarray, correct: np.ndarray, target_accuracy: float, min_coverage: float = 0.05) -> float:
    """Lowest threshold whose auto-accepted predictions reach the target accuracy (on validation data)."""
    for t in np.round(np.arange(0.0, 1.0, 0.01), 2):
        keep = confidence >= t
        if keep.mean() < min_coverage:
            break
        if correct[keep].mean() >= target_accuracy:
            return float(t)
    return 1.01  # target not reachable: every prediction goes to review


def latency(model, texts: list[str], single_n: int = 200) -> dict[str, float]:
    sample = texts[:single_n]
    model.predict_proba(sample[:5])  # warm-up (lazy model loading, caches)
    times = []
    for t in sample:
        start = time.perf_counter()
        model.predict_proba([t])
        times.append((time.perf_counter() - start) * 1000)
    start = time.perf_counter()
    model.predict_proba(texts)
    batch_s = time.perf_counter() - start
    return {
        "single_ms_p50": float(np.percentile(times, 50)),
        "single_ms_p95": float(np.percentile(times, 95)),
        "batch_tickets_per_s": float(len(texts) / batch_s),
    }


def plot_confusion(y_true, y_pred, labels, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    size = 3.2 + 0.55 * len(labels)
    fig, ax = plt.subplots(figsize=(size + 1.5, size))
    im = ax.imshow(row, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8, color="white" if row[i, j] > 0.5 else "#1f2937")
    ax.set_title(title, fontsize=11, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="share of actual class")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_coverage(curves: dict[str, pd.DataFrame], thresholds: dict[str, float], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"queue": "#257de0", "priority": "#f47230"}
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for target, df in curves.items():
        ax.plot(df["coverage"], df["accuracy_auto"], color=colors.get(target), lw=2, label=target)
        t = thresholds[target]
        if t <= 1:
            pt = df.iloc[(df["threshold"] - t).abs().argmin()]
            ax.scatter([pt["coverage"]], [pt["accuracy_auto"]], color=colors.get(target), s=50, zorder=3, edgecolor="white", linewidth=2)
    ax.set_xlabel("Share of tickets classified automatically (coverage)")
    ax.set_ylabel("Accuracy of those tickets")
    ax.set_xlim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    ax.set_title("Accuracy vs coverage on the test set (dots = chosen thresholds)", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
