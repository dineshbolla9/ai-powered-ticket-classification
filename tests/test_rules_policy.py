import numpy as np

from ticketclf.evaluate import choose_threshold, classification_metrics, coverage_curve, expected_calibration_error
from ticketclf.policy import review_decision
from ticketclf.rules import priority_rules, queue_rules


def test_queue_rules():
    clf = queue_rules().fit(["x"], ["Technical Support"])
    clf.classes_ = np.array(sorted(["Billing and Payments", "IT Support", "Returns and Exchanges", "Technical Support"]))
    pred = clf.predict(["I was charged twice on my invoice", "The VPN and network are slow", "I want to return a damaged item", "hello"])
    assert list(pred) == ["Billing and Payments", "IT Support", "Returns and Exchanges", "Technical Support"]


def test_priority_rules_default_medium():
    clf = priority_rules().fit(["a", "b", "c"], ["high", "low", "medium"])
    assert list(clf.predict(["URGENT: production server down", "quick question about features", "printer jam"])) == ["high", "low", "medium"]


def _decide(text="printer jam", queue="IT Support", qc=0.9, priority="medium", pc=0.9):
    return review_decision(text, queue, qc, priority, pc, queue_threshold=0.6, priority_threshold=0.8)


def test_policy_confident_routine_ticket_needs_no_review():
    assert _decide()["needs_review"] is False


def test_policy_security_high_priority_hr_and_low_confidence_are_reviewed():
    assert any("security" in r for r in _decide(text="we think the account was compromised by phishing")["review_reasons"])
    assert any("high priority" in r for r in _decide(priority="high")["review_reasons"])
    assert any("sensitive" in r for r in _decide(queue="Human Resources")["review_reasons"])
    assert any("category confidence" in r for r in _decide(qc=0.3)["review_reasons"])
    assert any("priority confidence" in r for r in _decide(pc=0.5)["review_reasons"])


def test_metrics_and_thresholds():
    m = classification_metrics(["a", "a", "b", "b"], ["a", "b", "b", "b"])
    assert m["accuracy"] == 0.75 and round(m["f1_macro"], 3) == 0.733
    conf = np.array([0.95, 0.9, 0.8, 0.6, 0.55, 0.4])
    correct = np.array([1, 1, 1, 0, 1, 0], dtype=bool)
    assert choose_threshold(conf, correct, target_accuracy=1.0) == 0.61
    assert choose_threshold(conf, correct, target_accuracy=1.01) == 1.01  # unreachable -> review everything
    curve = coverage_curve(conf, correct)
    assert curve.iloc[0]["coverage"] == 1.0
    assert 0 <= expected_calibration_error(conf, correct) <= 1


def test_unreachable_threshold_gets_plain_reason():
    from ticketclf.policy import review_decision

    result = review_decision(
        text="Printer on floor 2 is out of toner",
        queue="Technical Support",
        queue_confidence=0.99,
        priority="low",
        priority_confidence=0.99,
        queue_threshold=0.9,
        priority_threshold=1.01,
    )
    reasons = " ".join(result["reasons"]) if "reasons" in result else str(result)
    assert "priority predictions always need review" in reasons
    assert "101%" not in reasons
