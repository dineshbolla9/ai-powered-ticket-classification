"""Checks on the real trained bundle in models/ (skipped until `ticketclf train` has run)."""

from pathlib import Path

import pytest

from ticketclf.service import Predictor
from ticketclf.train import BUNDLE_NAME

MODELS = Path(__file__).resolve().parents[1] / "models"
pytestmark = [pytest.mark.model, pytest.mark.skipif(not (MODELS / BUNDLE_NAME).exists(), reason="no trained model bundle")]


def test_saved_bundle_loads_and_reports_test_metrics():
    p = Predictor.load(MODELS)
    s = p.metadata["summary"]
    assert s["queue"]["test"]["f1_macro"] > 0.4 and s["priority"]["test"]["f1_macro"] > 0.4


@pytest.mark.parametrize(
    ("subject", "body", "queue"),
    [
        (
            "Invoice charged twice",
            "My credit card was billed twice for the same invoice this month. Please refund the duplicate payment.",
            "Billing and Payments",
        ),
        ("Return damaged item", "The blender I received is damaged. I would like to return it and get a replacement.", "Returns and Exchanges"),
    ],
)
def test_obvious_tickets(subject, body, queue):
    assert Predictor.load(MODELS).predict_one(body, subject)["predicted_queue"] == queue
