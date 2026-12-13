"""End-to-end test of the Ticket Triage web app in a real browser (Playwright, Chromium).

Runs against a running stack, e.g. `docker compose --profile service up -d --build`:

    E2E_BASE_URL=http://localhost:3100 E2E_MAILHOG_URL=http://localhost:8026 pytest tests/e2e

Skipped when E2E_BASE_URL is not set. Creates a throwaway account with a random password.
"""

from __future__ import annotations

import os
import quopri
import re
import secrets
import time
from pathlib import Path

import httpx
import pytest

BASE = os.getenv("E2E_BASE_URL", "").rstrip("/")
MAILHOG = os.getenv("E2E_MAILHOG_URL", "http://localhost:8026").rstrip("/")
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_tickets.csv"

pytestmark = pytest.mark.skipif(not BASE, reason="set E2E_BASE_URL to run the browser tests")


def verification_link(email: str) -> str:
    local = email.split("@")[0]
    for _ in range(30):
        for m in httpx.get(f"{MAILHOG}/api/v2/messages").json()["items"]:
            if local in str(m["To"]):
                body = quopri.decodestring(m["Content"]["Body"]).decode()
                return re.search(r"https?://\S+/verify\?token=[\w\-\.]+", body).group(0)
        time.sleep(1)
    raise AssertionError("verification e-mail did not arrive")


@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


@pytest.fixture
def page(browser):
    ctx = browser.new_context(base_url=BASE, accept_downloads=True, viewport={"width": 1280, "height": 900})
    pg = ctx.new_page()
    errors: list[str] = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    yield pg
    ctx.close()
    assert not errors, f"JavaScript errors in the page: {errors}"


def test_signed_out_visitor_is_sent_to_sign_in(page):
    page.goto("/app")
    page.wait_for_url(re.compile(r"/login"))
    assert page.get_by_role("heading", name="Sign in").is_visible()


def test_full_workflow_from_sign_up_to_export(page):
    from playwright.sync_api import expect

    email, password = f"e2e-{secrets.token_hex(4)}@example.com", secrets.token_urlsafe(18)

    # sign up and verify by e-mail
    page.goto("/register")
    page.get_by_label("Full name").fill("E2E Tester")
    page.get_by_label("Work email").fill(email)
    page.get_by_label("Password").fill(password)
    page.get_by_role("button", name="Create account").click()
    expect(page.get_by_role("heading", name="Check your email")).to_be_visible()
    link = verification_link(email)
    page.goto(link[link.index("/verify") :])  # same app, whatever host the e-mail names
    expect(page.get_by_role("heading", name="Email verified")).to_be_visible()

    # sign in, organisation, workspace
    page.goto("/login")
    page.get_by_label("Email").fill(email)
    page.get_by_label("Password").fill(password)
    page.get_by_role("button", name="Sign in").click()
    expect(page.get_by_role("heading", name="New organisation")).to_be_visible()
    page.get_by_label("Name").fill("E2E Support")
    page.get_by_role("button", name="Create organisation").click()
    expect(page.get_by_role("heading", name="E2E Support")).to_be_visible()
    page.get_by_label("Name").fill("Service desk")
    page.get_by_role("button", name="Create workspace").click()
    expect(page.get_by_role("heading", name="Service desk")).to_be_visible()
    expect(page.get_by_text("No model is active")).to_be_visible()

    # upload labelled history and confirm the suggested mapping
    page.locator("#file").set_input_files(FIXTURE)
    page.get_by_role("button", name="Upload").click()
    expect(page.get_by_role("button", name="Confirm mapping")).to_be_visible()
    expect(page.locator("#m-queue")).to_have_value("queue")
    expect(page.get_by_role("heading", name="Queue values in the file")).to_be_visible()
    page.get_by_role("button", name="Confirm mapping").click()
    expect(page.get_by_text("Mapping confirmed.")).to_be_visible()

    # train, read the evaluation, activate (the page asks for confirmation)
    page.get_by_role("tab", name="Models").click()
    page.get_by_role("button", name="Train a new version").click()
    expect(page.get_by_role("heading", name=re.compile("^Evaluation of"))).to_be_visible(timeout=180_000)
    expect(page.get_by_text("Baseline: always predict the most common queue")).to_be_visible()
    page.once("dialog", lambda d: d.accept())
    page.get_by_role("button", name="Activate this version").click()
    expect(page.get_by_text(re.compile(r"^active since"))).to_be_visible()

    # add a ticket, read the suggestion, correct and confirm it
    page.get_by_role("tab", name="Tickets").click()
    page.get_by_role("button", name="Add a ticket").click()
    page.locator("#sub").fill("Charged twice for the March invoice")
    page.locator("#body").fill("Our card was billed twice for the March subscription invoice. Please refund the duplicate payment.")
    page.get_by_role("button", name="Add and classify").click()
    expect(page.get_by_role("heading", name="Confirm or correct")).to_be_visible()
    expect(page.get_by_text(re.compile("^Words that pointed to"))).to_be_visible()
    page.locator("#rq").fill("Billing and Payments")
    page.locator("#rp").fill("medium")
    page.get_by_role("button", name="Confirm", exact=True).click()
    expect(page.get_by_role("heading", name="Change the decision")).to_be_visible()

    # export what is shown
    page.get_by_label("Status").select_option("confirmed")
    with page.expect_download() as dl:
        page.get_by_role("link", name="Export CSV").click()
    csv = Path(dl.value.path()).read_text()
    assert "Charged twice for the March invoice" in csv and "Billing and Payments" in csv

    # insights reflect the review
    page.get_by_role("tab", name="Insights").click()
    expect(page.get_by_role("heading", name="How often people kept the suggestion")).to_be_visible()
    expect(page.locator(".tile", has_text="Confirmed").locator(".value")).to_have_text("1")

    # the workspace can be deleted by typing its name
    page.get_by_role("tab", name="Settings").click()
    page.get_by_label("Type the workspace name to confirm").fill("Service desk")
    page.get_by_role("button", name="Delete workspace").click()
    expect(page.get_by_text("No workspaces yet.")).to_be_visible()
