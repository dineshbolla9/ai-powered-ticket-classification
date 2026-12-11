import json

import joblib
import numpy as np
import pandas as pd
import pytest

from ticketclf.models import SentenceEmbedder
from ticketclf.service import Predictor
from ticketclf.train import BUNDLE_NAME, FittedCandidate, select


def test_training_writes_bundle_reports_and_card(trained):
    settings, meta = trained
    assert (settings.models_dir / BUNDLE_NAME).exists()
    card = json.loads((settings.models_dir / "model_card.json").read_text())
    assert card["version"] == meta["version"]
    comp = pd.read_csv(settings.reports_dir / "model_comparison.csv")
    assert set(comp["model"]) == {"rules_baseline", "tfidf_logreg", "tfidf_word_char_logreg", "tfidf_complement_nb", "tfidf_linear_svm"}
    assert comp.groupby("target")["selected"].sum().to_dict() == {"priority": 1, "queue": 1}
    for target in ("queue", "priority"):
        assert (settings.reports_dir / f"per_class_{target}.csv").exists()
        assert (settings.reports_dir / "figures" / f"confusion_{target}.png").exists()
        s = meta["summary"][target]
        assert 0 <= s["test"]["f1_macro"] <= 1 and 0 <= s["test_auto_coverage"] <= 1


def test_learned_models_beat_rules_on_validation(trained):
    settings, _ = trained
    comp = pd.read_csv(settings.reports_dir / "model_comparison.csv")
    for _, g in comp.groupby("target"):
        rules = g.loc[g.model == "rules_baseline", "val_f1_macro"].item()
        assert g.loc[g.model == "tfidf_logreg", "val_f1_macro"].item() > rules


def _fake(name, complexity, f1):
    from ticketclf.models import Candidate

    return FittedCandidate(Candidate(name, "x", complexity, lambda: None), {}, None, {"f1_macro": f1}, np.zeros((1, 1)), [])


def test_selection_prefers_simpler_model_within_margin():
    assert select([_fake("simple", 1, 0.640), _fake("complex", 3, 0.648)]).candidate.name == "simple"
    assert select([_fake("simple", 1, 0.600), _fake("complex", 3, 0.648)]).candidate.name == "complex"


def test_bundle_round_trip_and_prediction_schema(trained):
    settings, meta = trained
    p = Predictor.load(settings.models_dir)
    assert p.version == meta["version"]
    r = p.predict_one("I was charged twice for my subscription this month, please refund", subject="Double charge")
    assert set(r) >= {"predicted_queue", "queue_confidence", "predicted_priority", "priority_confidence", "needs_review", "review_reasons"}
    assert r["predicted_queue"] in p.bundle["targets"]["queue"]["classes"]
    assert 0 <= r["queue_confidence"] <= 1
    probs = p.class_probabilities("printer jam")
    assert abs(sum(probs["queue"].values()) - 1) < 1e-6


def test_security_ticket_is_always_flagged(trained):
    settings, _ = trained
    r = Predictor.load(settings.models_dir).predict_one("We received a phishing email and an account may be compromised")
    assert r["needs_review"] and any("security" in x for x in r["review_reasons"])


def test_batch_prediction_and_errors(trained):
    settings, _ = trained
    p = Predictor.load(settings.models_dir)
    out = p.predict_frame(pd.DataFrame({"Subject": ["VPN", None], "Body": ["VPN drops", "Refund my order"]}))
    assert len(out) == 2 and "predicted_queue" in out and out["review_reasons"].map(type).eq(str).all()
    with pytest.raises(ValueError, match="body"):
        p.predict_frame(pd.DataFrame({"notes": ["x"]}))


def test_missing_bundle_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="ticketclf train"):
        Predictor.load(tmp_path)


def test_corrupt_bundle_rejected(tmp_path):
    joblib.dump({"metadata": {}, "targets": {"queue": {}}}, tmp_path / BUNDLE_NAME)
    with pytest.raises(ValueError, match="missing"):
        Predictor.load(tmp_path)


def test_embedder_does_not_pickle_weights():
    e = SentenceEmbedder("some/model")
    e._model = object()
    assert "_model" not in e.__getstate__()
