"""Capture screenshots of the running UI and API docs for the README.

Usage:
    streamlit run app/streamlit_app.py --server.port 8503   # terminal 1
    uvicorn ticketclf.api:app --port 8001                    # terminal 2
    playwright install chromium                              # once
    python scripts/capture_screenshots.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ui", default="http://localhost:8503")
    parser.add_argument("--api", default="http://localhost:8001")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1.5)
        page.goto(args.ui, wait_until="networkidle")
        page.get_by_text("Suggested queue").first.wait_for(timeout=90_000)
        page.wait_for_timeout(2500)
        page.screenshot(path=str(OUT / "01_single_ticket.png"))

        # a security-related ticket shows the human-review path
        page.get_by_label("Subject").fill("Suspicious login email")
        page.get_by_label("Description").fill(
            "Several staff received an email asking them to confirm their password on an unknown website. "
            "One colleague clicked the link; we think the account may be compromised."
        )
        page.get_by_role("button", name="Classify").click()
        page.wait_for_timeout(3500)
        page.screenshot(path=str(OUT / "02_security_review.png"))

        page.get_by_role("tab", name="Batch CSV").click()
        page.locator("input[type=file]").set_input_files(str(ROOT / "examples" / "sample_batch.csv"))
        page.get_by_text("Need review").first.wait_for(timeout=30_000)
        page.wait_for_timeout(2500)
        page.screenshot(path=str(OUT / "03_batch.png"))

        page.get_by_role("tab", name="Model evaluation").click()
        page.wait_for_timeout(3000)
        page.screenshot(path=str(OUT / "04_evaluation.png"), full_page=True)

        page.get_by_role("tab", name="Responsible use").click()
        page.wait_for_timeout(1500)
        page.screenshot(path=str(OUT / "05_responsible_use.png"))

        page.goto(f"{args.api}/docs", wait_until="networkidle")
        page.wait_for_timeout(2000)
        page.screenshot(path=str(OUT / "06_api_docs.png"))
        browser.close()
        print("saved to", OUT)


if __name__ == "__main__":
    main()
