"""Candidate models and their (small) hyperparameter grids.

Every candidate is a scikit-learn Pipeline that takes raw cleaned text, so the saved
artefact contains its own preprocessing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from ticketclf.config import SEED
from ticketclf.rules import priority_rules, queue_rules


class SentenceEmbedder(TransformerMixin, BaseEstimator):
    """Frozen sentence-transformer encoder as a scikit-learn transformer.

    The encoder weights are not pickled: only the model name is stored, and the weights
    are loaded from the Hugging Face cache on first use.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size

    def _encoder(self):
        if getattr(self, "_model", None) is None:
            import torch
            from sentence_transformers import SentenceTransformer

            device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
            self._model = SentenceTransformer(self.model_name, device=device)
        return self._model

    def fit(self, x, y=None):
        return self

    def __sklearn_is_fitted__(self) -> bool:  # frozen encoder: nothing to learn
        return True

    def transform(self, x) -> np.ndarray:
        return self._encoder().encode(list(x), batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_model", None)
        return state


def _logreg(C: float, class_weight: str | None) -> LogisticRegression:
    # The grid is expressed as C (inverse regularisation strength, the usual convention);
    # scikit-learn >= 1.10 takes alpha = 1 / C.
    return LogisticRegression(alpha=1.0 / C, class_weight=class_weight, max_iter=3000, random_state=SEED)


def _word_char() -> FeatureUnion:
    """Word 1-2-grams plus character 2-5-grams (robust to spelling variants and inflections)."""
    return FeatureUnion(
        [
            ("word", _tfidf()),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_df=0.9, sublinear_tf=True, max_features=200_000)),
        ]
    )


def _tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, strip_accents="unicode")


@dataclass
class Candidate:
    name: str
    family: str  # rules | linear | bayes | transformer
    complexity: int  # 0 = simplest; used to break near-ties in favour of simpler models
    build: Callable[..., Any]
    grid: list[dict] = field(default_factory=lambda: [{}])
    needs_torch: bool = False


def candidates(target: str, embedding_model: str) -> list[Candidate]:
    rules = queue_rules if target == "queue" else priority_rules
    return [
        Candidate("rules_baseline", "rules", 0, lambda: Pipeline([("clf", rules())])),
        Candidate(
            "tfidf_logreg",
            "linear",
            1,
            lambda C, class_weight: Pipeline([("tfidf", _tfidf()), ("clf", _logreg(C, class_weight))]),
            [{"C": c, "class_weight": w} for c in (1.0, 4.0, 16.0, 64.0, 256.0) for w in (None, "balanced")],
        ),
        Candidate(
            "tfidf_word_char_logreg",
            "linear",
            2,
            lambda C, class_weight: Pipeline([("tfidf", _word_char()), ("clf", _logreg(C, class_weight))]),
            [{"C": c, "class_weight": w} for c in (4.0, 16.0, 64.0, 256.0) for w in (None, "balanced")],
        ),
        Candidate(
            "tfidf_complement_nb",
            "bayes",
            1,
            lambda alpha: Pipeline([("tfidf", _tfidf()), ("clf", ComplementNB(alpha=alpha))]),
            [{"alpha": a} for a in (0.03, 0.1, 0.3, 1.0)],
        ),
        Candidate(
            "tfidf_linear_svm",
            "linear",
            2,
            lambda C, class_weight: Pipeline(
                [
                    ("tfidf", _tfidf()),
                    # calibration gives the probability estimates needed for confidence scores
                    ("clf", CalibratedClassifierCV(LinearSVC(C=C, class_weight=class_weight, random_state=SEED), cv=3)),
                ]
            ),
            [{"C": c, "class_weight": w} for c in (0.1, 0.5, 2.0, 8.0) for w in (None, "balanced")],
        ),
        Candidate(
            "minilm_embeddings_logreg",
            "transformer",
            3,
            lambda C, class_weight: Pipeline(
                [
                    ("embed", SentenceEmbedder(embedding_model)),
                    ("clf", _logreg(C, class_weight)),
                ]
            ),
            [{"C": c, "class_weight": w} for c in (1.0, 4.0, 16.0) for w in (None, "balanced")],
            needs_torch=True,
        ),
    ]
