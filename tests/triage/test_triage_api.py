"""End-to-end API behaviour of the Ticket Triage web service (PostgreSQL, real training, real predictions)."""

from __future__ import annotations

import csv
import hashlib
import io
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from sqlalchemy import update

from tests.conftest import FIXTURE
from tests.triage.conftest import client_for, signup, token_from
from ticketclf.triage.models import Dataset
from ticketclf.triage.worker import purge_expired_originals

pytestmark = pytest.mark.asyncio


def labelled_bytes(n: int | None = None) -> bytes:
    """The committed sample (CC BY-NC 4.0, used here for non-commercial tests) with a customer's column names."""
    df = pd.read_csv(FIXTURE)
    df = df[df.language == "en"]
    if n:
        df = df.head(n)
    out = pd.DataFrame(
        {
            "Ticket ID": [f"T-{i}" for i in range(len(df))],
            "Title": df["subject"].fillna(""),
            "Description": df["body"],
            "Category": df["queue"],
            "Priority": df["priority"],
        }
    )
    return out.to_csv(index=False).encode()


def batch_bytes() -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Number", "Short description", "Details"])
    w.writerow(["INC1", "VPN keeps dropping", "Since the update the VPN client disconnects every few minutes."])
    w.writerow(["INC2", "Invoice question", "We were charged twice for the March subscription, please refund."])
    w.writerow(["INC3", "empty", ""])
    return buf.getvalue().encode()


async def new_org(acc, name="Acme Support") -> str:
    r = await acc.client.post("/api/orgs", json={"name": name})
    assert r.status_code == 201, r.text
    return r.json()["id"]


async def new_ws(acc, org) -> str:
    r = await acc.client.post(f"/api/orgs/{org}/workspaces", json={"name": "Service desk"})
    assert r.status_code == 201, r.text
    return r.json()["id"]


async def upload(acc, base, data: bytes, kind="labelled", name="history.csv"):
    return await acc.client.post(f"{base}/datasets", data={"kind": kind}, files={"file": (name, data, "text/csv")})


async def trained_workspace(acc, work):
    """Org + workspace with a trained, activated model."""
    org = await new_org(acc)
    ws = await new_ws(acc, org)
    base = f"/api/orgs/{org}/workspaces/{ws}"
    r = await upload(acc, base, labelled_bytes())
    assert r.status_code == 201, r.text
    ds = r.json()
    assert (await acc.client.put(f"{base}/datasets/{ds['id']}/mapping", json={"mapping": ds["mapping"]})).status_code == 200
    assert (await acc.client.post(f"{base}/models/train")).status_code == 202
    assert work() == 1
    model = (await acc.client.get(f"{base}/models")).json()[0]
    assert model["status"] == "ready", model
    assert (await acc.client.post(f"{base}/models/{model['id']}/activate")).status_code == 200
    return org, ws, base, model


async def test_full_flow_upload_train_activate_classify_review(alice, work, svc):
    org = await new_org(alice)
    ws = await new_ws(alice, org)
    base = f"/api/orgs/{org}/workspaces/{ws}"
    data = labelled_bytes()
    r = await upload(alice, base, data)
    assert r.status_code == 201, r.text
    ds = r.json()
    assert ds["sha256"] == hashlib.sha256(data).hexdigest()
    assert ds["rows_read"] == 900 and ds["mapping_confirmed"] is False
    assert ds["mapping"] == {"external_id": "Ticket ID", "subject": "Title", "body": "Description", "queue": "Category", "priority": "Priority"}
    original = svc.data_dir / "orgs" / org / ws / "uploads" / f"{ds['id'].replace('-', '')}.csv"
    assert original.read_bytes() == data  # stored unchanged
    assert oct(original.stat().st_mode & 0o777) == "0o440"

    # training needs a confirmed mapping
    preview = (await alice.client.get(f"{base}/datasets/{ds['id']}/preview")).json()
    assert preview["rows_total"] == 900 and sum(preview["label_counts"]["queue"].values()) == 900
    assert (await alice.client.post(f"{base}/models/train")).status_code == 202
    assert work() == 1
    failed = (await alice.client.get(f"{base}/models")).json()[0]
    assert failed["status"] == "failed" and "No labelled data" in failed["error"]

    assert (await alice.client.put(f"{base}/datasets/{ds['id']}/mapping", json={"mapping": ds["mapping"]})).status_code == 200
    assert (await alice.client.post(f"{base}/models/train")).status_code == 202
    assert work() == 1
    model = (await alice.client.get(f"{base}/models")).json()[0]
    assert model["status"] == "ready" and model["rows_used"] == 900 and model["is_active"] is False
    report = (await alice.client.get(f"{base}/models/{model['id']}")).json()["report"]
    q = report["targets"]["queue"]
    assert set(q["test"]) >= {"accuracy", "precision_macro", "recall_macro", "f1_macro"}
    assert len(q["confusion_matrix_test"]["matrix"]) == len(q["classes"]) == 10
    assert report["data"]["split_sizes"]["train"] > report["data"]["split_sizes"]["test"] > 0
    assert report["sources"]["datasets"][0]["rows"] == 900

    # nothing is classified until a person activates a model
    r = await alice.client.post(f"{base}/tickets", json={"subject": "VPN", "body": "VPN disconnects every hour since the update"})
    assert r.status_code == 201 and r.json()["status"] == "unclassified" and r.json()["predicted_queue"] is None
    pending_id = r.json()["id"]
    assert (await alice.client.post(f"{base}/models/{model['id']}/activate")).status_code == 200
    assert work() == 1  # classify_pending
    t = (await alice.client.get(f"{base}/tickets/{pending_id}")).json()["ticket"]
    assert t["status"] in {"needs_review", "suggested"} and t["predicted_queue"] in q["classes"]

    r = await alice.client.post(
        f"{base}/tickets", json={"subject": "Refund", "body": "I was charged twice for my subscription, please refund", "external_id": "CRM-9"}
    )
    t = r.json()
    assert r.status_code == 201 and t["source"] == "manual" and t["model_version"] == model["version"]
    assert 0 <= t["queue_confidence"] <= 1 and t["evidence"]["queue"]
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    assert not any(all(w in ENGLISH_STOP_WORDS for w in e["term"].split()) for e in t["evidence"]["queue"])
    assert t["status"] == ("needs_review" if t["review_reasons"] else "suggested")

    other = next(c for c in q["classes"] if c != t["predicted_queue"])
    r = await alice.client.post(f"{base}/tickets/{t['id']}/review", json={"queue": other, "priority": t["predicted_priority"]})
    assert r.status_code == 200 and r.json()["status"] == "confirmed" and r.json()["corrected"] is True

    detail = (await alice.client.get(f"{base}/tickets/{t['id']}")).json()
    assert detail["ticket"]["final_queue"] == other
    assert isinstance(detail["similar"], list)

    stats = (await alice.client.get(f"{base}/stats")).json()
    assert stats["total"] == 2 and stats["by_status"]["confirmed"] == 1
    assert len(stats["daily"]) == 30 and stats["daily"][-1]["tickets"] == 2 and sum(d["tickets"] for d in stats["daily"]) == 2
    row = stats["by_model"][0]
    assert row["reviewed"] == 1 and row["queue_agreement"] == 0.0

    labels = (await alice.client.get(f"{base}/labels")).json()
    assert other in labels["queue"]

    # confirmed tickets become training data for the next version
    assert (await alice.client.post(f"{base}/models/train")).status_code == 202
    assert work() == 1
    newest = (await alice.client.get(f"{base}/models")).json()[0]
    report2 = (await alice.client.get(f"{base}/models/{newest['id']}")).json()["report"]
    assert report2["sources"]["confirmed_tickets"] == 1


async def test_batch_classification_skips_and_reports_empty_rows(alice, work):
    org, ws, base, model = await trained_workspace(alice, work)
    r = await upload(alice, base, batch_bytes(), kind="batch", name="new.csv")
    ds = r.json()
    assert ds["mapping"] == {"external_id": "Number", "subject": "Short description", "body": "Details"}
    assert (await alice.client.post(f"{base}/datasets/{ds['id']}/classify")).status_code == 409  # mapping not confirmed
    assert (await alice.client.put(f"{base}/datasets/{ds['id']}/mapping", json={"mapping": ds["mapping"]})).status_code == 200
    assert (await alice.client.post(f"{base}/datasets/{ds['id']}/classify")).status_code == 202
    assert work() == 1
    job = (await alice.client.get(f"{base}/jobs")).json()[0]
    assert job["status"] == "succeeded" and job["detail"]["created"] == 2 and job["detail"]["skipped_rows"] == [4]
    listed = next(d for d in (await alice.client.get(f"{base}/datasets")).json() if d["id"] == ds["id"])
    assert listed["detail"] == "2 tickets classified; 1 row skipped because the text was empty."
    page = (await alice.client.get(f"{base}/tickets", params={"q": "VPN"})).json()
    assert page["total"] == 1 and page["items"][0]["external_id"] == "INC1" and page["items"][0]["source"] == "batch"
    assert (await alice.client.get(f"{base}/tickets", params={"q": "100%"})).json()["total"] == 0  # wildcard is literal
    by_status = {}
    for st in ("unclassified", "needs_review", "suggested", "confirmed"):
        r = await alice.client.get(f"{base}/tickets", params={"status": st, "page": 1, "page_size": 1})
        assert r.status_code == 200
        by_status[st] = r.json()["total"]
    assert sum(by_status.values()) == 2 and by_status["unclassified"] == 0
    assert (await alice.client.get(f"{base}/tickets", params={"status": "bogus"})).status_code == 422
    export = await alice.client.get(f"{base}/tickets/export.csv", params={"status": "needs_review"})
    assert export.status_code == 200 and len(export.text.strip().splitlines()) == 1 + by_status["needs_review"]
    assert (await alice.client.post(f"{base}/datasets/{ds['id']}/classify")).status_code == 409  # not twice


async def test_training_rejects_too_little_data_with_a_reason(alice, work):
    org = await new_org(alice)
    ws = await new_ws(alice, org)
    base = f"/api/orgs/{org}/workspaces/{ws}"
    ds = (await upload(alice, base, labelled_bytes(60))).json()
    await alice.client.put(f"{base}/datasets/{ds['id']}/mapping", json={"mapping": ds["mapping"]})
    await alice.client.post(f"{base}/models/train")
    work()
    model = (await alice.client.get(f"{base}/models")).json()[0]
    assert model["status"] == "failed" and "at least 100 are needed" in model["error"]
    assert (await alice.client.post(f"{base}/models/{model['id']}/activate")).status_code == 409


async def test_cross_tenant_access_is_not_found(alice, bob, work):
    org, ws, base, model = await trained_workspace(alice, work)
    t = (await alice.client.post(f"{base}/tickets", json={"body": "Password reset please"})).json()
    ds = (await alice.client.get(f"{base}/datasets")).json()[0]
    bob_org = await new_org(bob, "Other")
    for path in (
        base,
        f"{base}/tickets",
        f"{base}/tickets/{t['id']}",
        f"{base}/models/{model['id']}",
        f"{base}/datasets/{ds['id']}/preview",
        f"{base}/stats",
    ):
        assert (await bob.client.get(path)).status_code == 404, path
    # bob's own org id with alice's workspace id
    foreign = f"/api/orgs/{bob_org}/workspaces/{ws}"
    assert (await bob.client.get(f"{foreign}/tickets")).status_code == 404
    assert (await bob.client.post(f"{foreign}/tickets/{t['id']}/review", json={"queue": "x", "priority": "low"})).status_code == 404
    assert (await bob.client.post(f"{foreign}/models/{model['id']}/activate")).status_code == 404
    assert (await bob.client.delete(f"{foreign}/datasets/{ds['id']}")).status_code == 404


async def test_roles_and_api_keys(alice, app, work):
    org, ws, base, model = await trained_workspace(alice, work)
    r = await alice.client.post(f"/api/orgs/{org}/api-keys", json={"name": "helpdesk", "role": "analyst"})
    key = r.json()["key"]
    async with client_for(app) as integ:
        assert (await integ.post(f"{base}/tickets", json={"body": "Laptop will not boot"})).status_code == 401
        integ.headers["X-API-Key"] = key
        r = await integ.post(f"{base}/tickets", json={"body": "Laptop will not boot after update"})
        assert r.status_code == 201 and r.json()["source"] == "api"
        assert (await integ.post(f"{base}/models/{model['id']}/activate")).status_code == 403  # analyst cannot activate
        assert (await integ.delete(base)).status_code == 403

    r = await alice.client.post(f"/api/orgs/{org}/invitations", json={"email": "vic@example.com", "role": "viewer"})
    vic = await signup(app, "vic@example.com")
    token = token_from(app.state.core.emailer.outbox, "/invitations/accept?token=", "vic@example.com")
    assert (await vic.client.post("/api/invitations/accept", json={"token": token})).status_code == 200
    assert (await vic.client.get(f"{base}/tickets")).status_code == 200
    assert (await vic.client.post(f"{base}/tickets", json={"body": "x y z"})).status_code == 403
    assert (await vic.client.post(f"{base}/models/train")).status_code == 403
    tid = (await vic.client.get(f"{base}/tickets")).json()["items"][0]["id"]
    assert (await vic.client.post(f"{base}/tickets/{tid}/review", json={"queue": "a", "priority": "b"})).status_code == 403
    await vic.client.aclose()


async def test_upload_and_mapping_validation(alice):
    org = await new_org(alice)
    ws = await new_ws(alice, org)
    base = f"/api/orgs/{org}/workspaces/{ws}"
    assert (await upload(alice, base, b"a,b\n1,2\n", name="x.exe")).status_code == 400
    assert (await upload(alice, base, b"", name="x.csv")).status_code == 400
    assert (await upload(alice, base, b"x" * (1024 * 1024 + 1), name="big.csv")).status_code == 413
    assert (await upload(alice, base, b"\x00\x01\x02 not a spreadsheet", name="bad.xlsx")).status_code == 400
    ds = (await upload(alice, base, b"Description,Notes\nhello there,x\n")).json()
    r = await alice.client.put(f"{base}/datasets/{ds['id']}/mapping", json={"mapping": {"body": "Description"}})
    assert r.status_code == 422 and "queue" in r.json()["detail"]
    r = await alice.client.put(f"{base}/datasets/{ds['id']}/mapping", json={"mapping": {"body": "Missing", "queue": "Notes", "priority": "Notes"}})
    assert r.status_code == 422
    assert (await alice.client.post(f"{base}/tickets", json={"body": "   "})).status_code == 422


async def test_export_neutralises_formulas(alice, work):
    org, ws, base, model = await trained_workspace(alice, work)
    await alice.client.post(f"{base}/tickets", json={"subject": '=HYPERLINK("http://evil")', "body": "+cmd|' /C calc'!A0 printer jam"})
    r = await alice.client.get(f"{base}/tickets/export.csv")
    assert r.status_code == 200
    rows = list(csv.DictReader(io.StringIO(r.text)))
    assert rows[0]["subject"].startswith("'=") and rows[0]["body"].startswith("'+")


async def test_retention_and_deletion(alice, work, app, svc):
    org, ws, base, model = await trained_workspace(alice, work)
    ds = (await alice.client.get(f"{base}/datasets")).json()[0]
    path = svc.data_dir / "orgs" / org / ws / "uploads" / f"{ds['id'].replace('-', '')}.csv"
    assert path.exists()
    assert (await alice.client.patch(base, json={"retention_days": 30})).status_code == 200
    async with app.state.core.db.session_factory() as s:
        await s.execute(update(Dataset).values(created_at=datetime.now(UTC) - timedelta(days=31)))
        await s.commit()
    assert purge_expired_originals(app.state.core.db, svc) == 1
    assert not path.exists()
    assert (await alice.client.get(f"{base}/datasets/{ds['id']}/preview")).status_code == 410
    assert (await alice.client.post(f"{base}/tickets", json={"body": "still classifies after the original is gone"})).json()["predicted_queue"]

    org_dir = svc.data_dir / "orgs" / org
    assert (org_dir / ws / "models").exists()
    assert (await alice.client.delete(base)).status_code == 204
    assert not (org_dir / ws).exists()
    ws2 = await new_ws(alice, org)
    await upload(alice, f"/api/orgs/{org}/workspaces/{ws2}", batch_bytes(), kind="batch")
    assert (await alice.client.delete(f"/api/orgs/{org}")).status_code == 204
    assert not org_dir.exists()
