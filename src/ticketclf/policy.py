"""Human-review policy.

The classifier is decision support: it suggests a queue and a priority. A person must
review the suggestion when the model is unsure, or when a wrong decision is costly.
"""

from __future__ import annotations

import re

SECURITY_PATTERN = re.compile(
    r"\b(breach|hack(ed|ing)?|phish\w*|malware|ransomware|virus|trojan|compromis\w*|unauthori[sz]ed|"
    r"data (leak|loss|exposure)|vulnerabilit\w*|exploit\w*|ddos|intrusion|stolen|fraud\w*|suspicious)\b",
    re.IGNORECASE,
)
SENSITIVE_QUEUES = {"Human Resources"}  # personnel matters: always handled by a person


def review_decision(
    text: str,
    queue: str,
    queue_confidence: float,
    priority: str,
    priority_confidence: float,
    queue_threshold: float,
    priority_threshold: float,
) -> dict:
    reasons: list[str] = []
    if SECURITY_PATTERN.search(text):
        reasons.append("security-related wording: route to a person and the security team")
    if priority == "high":
        reasons.append("predicted high priority: confirm impact before acting")
    if queue in SENSITIVE_QUEUES:
        reasons.append(f"sensitive queue ({queue})")
    for name, conf, thr in (("queue", queue_confidence, queue_threshold), ("priority", priority_confidence, priority_threshold)):
        if thr > 1:
            # no confidence level reached the target accuracy on validation data
            reasons.append(f"{name} predictions always need review (no confidence level met the accuracy target)")
        elif conf < thr:
            reasons.append(f"low {name} confidence ({conf:.0%}; suggestions below {thr:.0%} are reviewed)")
    return {
        "needs_review": bool(reasons),
        "review_reasons": reasons,
        "recommendation": "Human review required" if reasons else "Suggestion can be applied; spot-check periodically",
    }
