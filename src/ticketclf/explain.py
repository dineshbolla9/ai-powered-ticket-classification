"""Explanations: global top terms per class and per-ticket word contributions."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.pipeline import Pipeline


def _linear_weights(pipe: Pipeline) -> tuple[np.ndarray, np.ndarray] | None:
    """(class x feature weight matrix, classes) for TF-IDF + linear/NB pipelines, else None."""
    if "tfidf" not in pipe.named_steps:
        return None
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "coef_"):
        coef = clf.coef_
    elif hasattr(clf, "calibrated_classifiers_"):  # CalibratedClassifierCV(LinearSVC)
        coef = np.mean([c.estimator.coef_ for c in clf.calibrated_classifiers_], axis=0)
    elif hasattr(clf, "feature_log_prob_"):  # ComplementNB: lower weight = more indicative
        coef = -clf.feature_log_prob_
    else:
        return None
    classes = clf.classes_
    if coef.shape[0] == 1 and len(classes) == 2:  # binary case
        coef = np.vstack([-coef[0], coef[0]])
    return coef, classes


def top_terms(pipe: Pipeline, n: int = 15) -> pd.DataFrame:
    w = _linear_weights(pipe)
    if w is None:
        return pd.DataFrame(columns=["class", "rank", "term", "weight"])
    coef, classes = w
    vocab = pipe.named_steps["tfidf"].get_feature_names_out()
    rows = []
    for i, c in enumerate(classes):
        order = np.argsort(coef[i])[::-1][:n]
        rows += [{"class": c, "rank": r + 1, "term": vocab[j], "weight": round(float(coef[i, j]), 4)} for r, j in enumerate(order)]
    return pd.DataFrame(rows)


def word_contributions(pipe: Pipeline, text: str, label: str, n: int = 8) -> list[dict]:
    """Words pushing the prediction towards `label`.

    TF-IDF linear models: exact contribution = tf-idf value x class weight. Terms made only of common
    English words ("the", "for the") are left out of the list: they carry weight in the model but explain
    nothing to a reader. The prediction itself is unchanged.
    Other models (e.g. sentence embeddings): occlusion, i.e. the drop in the class
    probability when each word is removed.
    """
    w = _linear_weights(pipe)
    if w is not None and not hasattr(pipe.named_steps["clf"], "feature_log_prob_"):
        coef, classes = w
        k = list(classes).index(label)
        x = pipe.named_steps["tfidf"].transform([text]).tocoo()
        vocab = pipe.named_steps["tfidf"].get_feature_names_out()
        contrib = sorted(((vocab[j], float(v * coef[k, j])) for j, v in zip(x.col, x.data, strict=True)), key=lambda t: -t[1])
        shown = [(t, c) for t, c in contrib if c > 0 and not _only_stop_words(t)]
        return [{"term": t, "contribution": round(c, 4)} for t, c in shown[:n]]
    return _occlusion(pipe, text, label, n)


def _only_stop_words(term: str) -> bool:
    return all(w in ENGLISH_STOP_WORDS for w in term.split())


def _occlusion(pipe: Pipeline, text: str, label: str, n: int) -> list[dict]:
    words = re.findall(r"\w+", text)
    unique = list(dict.fromkeys(w.lower() for w in words if len(w) > 2 and w.lower() not in ENGLISH_STOP_WORDS))[:60]
    if not unique:
        return []
    k = list(pipe.classes_).index(label)
    variants = [re.sub(rf"\b{re.escape(u)}\b", " ", text, flags=re.IGNORECASE) for u in unique]
    probs = pipe.predict_proba([text, *variants])[:, k]
    drops = probs[0] - probs[1:]
    order = np.argsort(drops)[::-1][:n]
    return [{"term": unique[i], "contribution": round(float(drops[i]), 4)} for i in order if drops[i] > 0]
