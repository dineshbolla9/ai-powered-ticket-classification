"""Keyword rule baseline.

Written by hand from domain knowledge (not learned from the data) so that the ML models
have an honest point of comparison: "what would a sensible routing rule set achieve?".
The highest keyword count wins; ties and no-match fall back to the most common class.
"""

from __future__ import annotations

import re

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

QUEUE_KEYWORDS: dict[str, list[str]] = {
    "Technical Support": ["error", "bug", "crash", "not working", "issue", "software", "install", "configuration", "integration", "api"],
    "Product Support": ["product", "feature", "device", "model", "firmware", "compatib", "setup", "usage", "function"],
    "Customer Service": ["account", "complaint", "feedback", "service", "assist", "help", "inquiry", "order status", "delivery"],
    "IT Support": ["network", "vpn", "server", "laptop", "password", "login", "access", "email", "printer", "wifi", "security", "firewall"],
    "Billing and Payments": ["invoice", "billing", "payment", "charge", "refund", "subscription", "credit card", "price", "fee"],
    "Returns and Exchanges": ["return", "exchange", "replacement", "damaged", "defective", "wrong item", "rma"],
    "Service Outages and Maintenance": ["outage", "down", "downtime", "maintenance", "unavailable", "disruption", "interruption"],
    "Sales and Pre-Sales": ["quote", "pricing", "purchase", "demo", "trial", "licen", "sales", "buy", "plan"],
    "Human Resources": ["hr", "employee", "leave", "payroll", "recruit", "hiring", "onboarding", "benefit", "vacation", "training"],
    "General Inquiry": ["information", "question", "general", "details", "would like to know"],
}

PRIORITY_KEYWORDS: dict[str, list[str]] = {
    "high": ["urgent", "immediately", "asap", "critical", "outage", "down", "breach", "security", "data loss", "cannot access", "all users"],
    "low": ["question", "information", "when convenient", "feedback", "suggestion", "would like to know", "inquire", "curious"],
}


def _compile(keywords: dict[str, list[str]]) -> dict[str, list[re.Pattern[str]]]:
    return {label: [re.compile(r"\b" + re.escape(k), re.IGNORECASE) for k in words] for label, words in keywords.items()}


class KeywordClassifier(ClassifierMixin, BaseEstimator):
    """Scikit-learn compatible keyword scorer. `fit` only records the label set and default."""

    def __init__(self, keywords: dict[str, list[str]], default: str | None = None):
        self.keywords = keywords
        self.default = default

    def fit(self, texts, y):
        labels, counts = np.unique(np.asarray(y), return_counts=True)
        self.classes_ = labels
        self.default_ = self.default or str(labels[np.argmax(counts)])
        self._patterns = _compile(self.keywords)
        return self

    def _scores(self, texts) -> np.ndarray:
        idx = {c: i for i, c in enumerate(self.classes_)}
        out = np.zeros((len(texts), len(self.classes_)))
        for r, text in enumerate(texts):
            for label, patterns in self._patterns.items():
                if label in idx:
                    out[r, idx[label]] = sum(1 for p in patterns if p.search(text))
        return out

    def predict(self, texts) -> np.ndarray:
        s = self._scores(list(texts))
        best = s.argmax(axis=1)
        top = s.max(axis=1)
        tie = (s == top[:, None]).sum(axis=1) > 1
        pred = self.classes_[best].astype(object)
        pred[(top == 0) | tie] = self.default_
        return pred

    def predict_proba(self, texts) -> np.ndarray:
        s = self._scores(list(texts)) + 1e-9
        return s / s.sum(axis=1, keepdims=True)


def queue_rules() -> KeywordClassifier:
    return KeywordClassifier(QUEUE_KEYWORDS)


def priority_rules() -> KeywordClassifier:
    # "medium" is the default when neither urgent nor low-urgency words appear.
    return KeywordClassifier(PRIORITY_KEYWORDS, default="medium")
