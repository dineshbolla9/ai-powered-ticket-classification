import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(trained, monkeypatch):
    settings, _ = trained
    monkeypatch.setenv("TICKETCLF_MODELS_DIR", str(settings.models_dir))
    from ticketclf import api

    api.predictor.cache_clear()
    yield TestClient(api.app)
    api.predictor.cache_clear()


def test_health_and_model(client, trained):
    assert client.get("/health").json()["model_version"] == trained[1]["version"]
    info = client.get("/model").json()
    assert "Decision support" in info["intended_use"]


def test_predict(client):
    r = client.post("/predict", json={"subject": "Refund", "body": "I was billed twice, please refund the second charge"})
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_queue"] and isinstance(body["queue_evidence"], list)


@pytest.mark.parametrize("payload", [{"body": ""}, {"body": "x" * 6000}, {"subject": "only subject"}])
def test_predict_validation(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_batch_csv(client):
    csv = "subject,body\nVPN,VPN keeps dropping\nInvoice,Charged twice\n"
    r = client.post("/predict/batch", files={"file": ("t.csv", csv.encode(), "text/csv")})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    out = pd.read_csv(io.StringIO(r.text))
    assert len(out) == 2 and {"predicted_queue", "needs_review"} <= set(out.columns)


def test_batch_errors(client, monkeypatch):
    bad = client.post("/predict/batch", files={"file": ("t.csv", b"notes\nx\n", "text/csv")})
    assert bad.status_code == 422
    from ticketclf import api

    monkeypatch.setattr(api, "MAX_UPLOAD_MB", 0.0001)
    big = client.post("/predict/batch", files={"file": ("t.csv", b"body\n" + b"x" * 500, "text/csv")})
    assert big.status_code == 413


def test_streamlit_app_runs(trained, monkeypatch):
    from streamlit.testing.v1 import AppTest

    settings, _ = trained
    monkeypatch.setenv("TICKETCLF_MODELS_DIR", str(settings.models_dir))
    monkeypatch.setenv("TICKETCLF_REPORTS_DIR", str(settings.reports_dir))
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("Suggested queue" in m.label for m in at.metric)
