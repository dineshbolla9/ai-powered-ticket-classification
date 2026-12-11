"""Train, compare and select models; write the model bundle and evaluation reports.

Methodology
- Hyperparameters and the model family are chosen on the validation split only.
- Selection rule (fixed before looking at test results): highest validation macro F1;
  a simpler candidate within SIMPLER_MODEL_MARGIN of the best is preferred.
- Review thresholds are chosen on validation predictions.
- The test split is used once, to report the final numbers of every candidate.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from ticketclf.config import DATASET_CITATION, TARGETS, Settings
from ticketclf.data import PreparedData
from ticketclf.evaluate import (
    choose_threshold,
    classification_metrics,
    coverage_curve,
    expected_calibration_error,
    latency,
    per_class,
    plot_confusion,
    plot_coverage,
)
from ticketclf.explain import top_terms
from ticketclf.models import Candidate, candidates

log = logging.getLogger(__name__)

SIMPLER_MODEL_MARGIN = 0.01
TARGET_AUTO_ACCURACY = {"queue": 0.85, "priority": 0.75}  # policy choice: priority is more subjective
BUNDLE_NAME = "ticket_classifier.joblib"


@dataclass
class FittedCandidate:
    candidate: Candidate
    params: dict
    pipeline: Pipeline
    val_metrics: dict
    val_proba: np.ndarray
    grid_results: list[dict]


def _fit_candidate(cand: Candidate, x_train: list[str], y_train, x_val: list[str], y_val, mlflow_log) -> FittedCandidate:
    template = cand.build(**cand.grid[0])
    features = Pipeline(template.steps[:-1]) if len(template.steps) > 1 else None
    if features is not None:
        features.fit(x_train, y_train)  # feature steps have no tuned hyperparameters: fit once
        f_train, f_val = features.transform(x_train), features.transform(x_val)
    else:
        f_train, f_val = x_train, x_val
    best: tuple[float, dict, object, dict, np.ndarray] | None = None
    grid_results = []
    for params in cand.grid:
        clf = cand.build(**params).steps[-1][1]
        clf.fit(f_train, y_train)
        pred = clf.predict(f_val)
        m = classification_metrics(y_val, pred)
        grid_results.append({"params": params, **m})
        mlflow_log(cand.name, params, m)
        if best is None or m["f1_macro"] > best[0]:
            best = (m["f1_macro"], params, clf, m, clf.predict_proba(f_val))
    assert best is not None
    _, params, clf, metrics, proba = best
    steps = (features.steps if features is not None else []) + [("clf", clf)]
    return FittedCandidate(cand, params, Pipeline(steps), metrics, proba, grid_results)


def select(fitted: list[FittedCandidate]) -> FittedCandidate:
    best = max(fitted, key=lambda f: f.val_metrics["f1_macro"])
    close = [f for f in fitted if f.val_metrics["f1_macro"] >= best.val_metrics["f1_macro"] - SIMPLER_MODEL_MARGIN]
    return min(close, key=lambda f: (f.candidate.complexity, -f.val_metrics["f1_macro"]))


class _MlflowLogger:
    def __init__(self, uri: str | None, experiment: str):
        self.enabled = uri is not None
        if self.enabled:
            import mlflow

            self.mlflow = mlflow
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment)

    def __call__(self, name: str, params: dict, metrics: dict) -> None:
        if self.enabled:
            with self.mlflow.start_run(run_name=name, nested=True):
                self.mlflow.log_params({"model": name, **{k: str(v) for k, v in params.items()}})
                self.mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})


def train_all(
    settings: Settings,
    data: PreparedData,
    include_transformer: bool = True,
    track_mlflow: bool = True,
    register_models: bool = True,
) -> dict:
    reports = settings.reports_dir
    figures = reports / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    logger = _MlflowLogger(settings.mlflow_uri if track_mlflow else None, "ticket-classification")

    x_train, x_val, x_test = (d["text"].tolist() for d in (data.train, data.val, data.test))
    bundle_targets: dict[str, dict] = {}
    summary: dict[str, dict] = {}
    curves, thresholds = {}, {}
    comparison_rows = []
    started = datetime.now(UTC)

    parent = logger.mlflow.start_run(run_name=f"train-{started:%Y%m%dT%H%M%S}") if logger.enabled else None
    try:
        for target in TARGETS:
            y_train, y_val, y_test = (d[target].to_numpy() for d in (data.train, data.val, data.test))
            labels = sorted(np.unique(np.concatenate([y_train, y_val, y_test])))
            fitted = []
            for cand in candidates(target, settings.embedding_model):
                if cand.needs_torch and not include_transformer:
                    continue
                log.info("fitting", extra={"target": target, "model": cand.name})
                fitted.append(_fit_candidate(cand, x_train, y_train, x_val, y_val, lambda n, p, m, t=target: logger(f"{t}/{n}", p, m)))

            chosen = select(fitted)
            for f in fitted:
                test_pred = f.pipeline.predict(x_test)
                test_m = classification_metrics(y_test, test_pred)
                lat = latency(f.pipeline, x_test)
                comparison_rows.append(
                    {
                        "target": target,
                        "model": f.candidate.name,
                        "selected": f is chosen,
                        "best_params": json.dumps(f.params),
                        **{f"val_{k}": round(v, 4) for k, v in f.val_metrics.items()},
                        **{f"test_{k}": round(v, 4) for k, v in test_m.items()},
                        **{k: round(v, 2) for k, v in lat.items()},
                    }
                )
                if f.candidate.name == "rules_baseline":
                    plot_confusion(y_test, test_pred, labels, f"{target}: rule baseline (test)", figures / f"confusion_{target}_rules.png")

            # thresholds from validation predictions of the chosen model
            val_conf = chosen.val_proba.max(axis=1)
            val_correct = chosen.pipeline.classes_[chosen.val_proba.argmax(axis=1)] == y_val
            threshold = choose_threshold(val_conf, val_correct, TARGET_AUTO_ACCURACY[target])
            thresholds[target] = threshold

            # final test evaluation of the chosen model
            proba = chosen.pipeline.predict_proba(x_test)
            pred = chosen.pipeline.classes_[proba.argmax(axis=1)]
            conf = proba.max(axis=1)
            correct = pred == y_test
            curves[target] = coverage_curve(conf, correct)
            keep = conf >= threshold
            test_metrics = classification_metrics(y_test, pred)
            summary[target] = {
                "model": chosen.candidate.name,
                "params": chosen.params,
                "validation": chosen.val_metrics,
                "test": test_metrics,
                "test_ece": expected_calibration_error(conf, correct),
                "review_threshold": threshold,
                "target_auto_accuracy": TARGET_AUTO_ACCURACY[target],
                "test_auto_coverage": float(keep.mean()),
                "test_auto_accuracy": float(correct[keep].mean()) if keep.any() else None,
                "majority_class_accuracy": float(pd.Series(y_test).value_counts(normalize=True).iloc[0]),
            }
            per_class(y_test, pred, labels).to_csv(reports / f"per_class_{target}.csv", index=False)
            plot_confusion(y_test, pred, labels, f"{target}: {chosen.candidate.name} (test)", figures / f"confusion_{target}.png")
            top_terms(chosen.pipeline).to_csv(reports / f"top_terms_{target}.csv", index=False)
            pd.DataFrame(chosen.grid_results).to_csv(reports / f"grid_{target}.csv", index=False)
            _subgroups(data.test, target, pred).to_csv(reports / f"subgroups_{target}.csv", index=False)
            _confusions(y_test, pred).to_csv(reports / f"top_confusions_{target}.csv", index=False)

            bundle_targets[target] = {
                "pipeline": chosen.pipeline,
                "model_name": chosen.candidate.name,
                "params": chosen.params,
                "classes": list(chosen.pipeline.classes_),
                "threshold": threshold,
            }
            if logger.enabled:
                mlf = logger.mlflow
                mlf.log_params({f"{target}_model": chosen.candidate.name, f"{target}_threshold": threshold})
                mlf.log_metrics({f"{target}_test_{k}": v for k, v in test_metrics.items()})
                if register_models:
                    mlf.sklearn.log_model(
                        sk_model=chosen.pipeline,
                        name=f"{target}_model",
                        registered_model_name=f"ticket-{target}-classifier",
                        serialization_format="pickle",
                    )
        plot_coverage(curves, thresholds, figures / "coverage_vs_accuracy.png")
        comparison = pd.DataFrame(comparison_rows)
        comparison.to_csv(reports / "model_comparison.csv", index=False)

        version = _version(data.report["source_file_sha256"], summary, started)
        metadata = {
            "version": version,
            "trained_at": started.isoformat(timespec="seconds"),
            "dataset": DATASET_CITATION,
            "dataset_sha256": data.report["source_file_sha256"],
            "split_sizes": data.report["split_sizes"],
            "summary": summary,
            "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
            "intended_use": "Decision support for routing English support tickets. Not for autonomous ticket handling.",
        }
        bundle = {"metadata": metadata, "targets": bundle_targets}
        joblib.dump(bundle, settings.models_dir / BUNDLE_NAME, compress=3)
        (settings.models_dir / "model_card.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
        (reports / "metrics.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
        for target, df in curves.items():
            df.to_csv(reports / f"coverage_{target}.csv", index=False)
        if logger.enabled:
            logger.mlflow.log_param("bundle_version", version)
            logger.mlflow.log_artifacts(str(reports), artifact_path="reports")
        log.info("training complete", extra={"version": version})
        return metadata
    finally:
        if parent is not None:
            logger.mlflow.end_run()


def _version(data_sha: str, summary: dict, started: datetime) -> str:
    h = hashlib.sha256((data_sha + json.dumps({t: [s["model"], s["params"]] for t, s in summary.items()}, sort_keys=True)).encode())
    return f"{started:%Y%m%d}-{h.hexdigest()[:8]}"


def _subgroups(test: pd.DataFrame, target: str, pred: np.ndarray) -> pd.DataFrame:
    """Accuracy by ticket type and by the other label: does the model work equally well for all groups?"""
    df = test.assign(correct=(pred == test[target].to_numpy()))
    other = "priority" if target == "queue" else "queue"
    rows = []
    for col in ("type", other):
        g = df.groupby(col)["correct"].agg(["mean", "size"]).reset_index()
        rows += [{"group_by": col, "group": r[col], "accuracy": round(r["mean"], 4), "tickets": int(r["size"])} for _, r in g.iterrows()]
    return pd.DataFrame(rows)


def _confusions(y_true, y_pred, n: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"actual": y_true, "predicted": y_pred})
    wrong = df[df.actual != df.predicted]
    return wrong.value_counts().head(n).rename("tickets").reset_index()


def load_bundle(path: Path) -> dict:
    return joblib.load(path)
