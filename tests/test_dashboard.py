"""Chromium checks for the local CareerPilot indexed dashboard."""

import csv
import sys

import pytest
from playwright.sync_api import expect

pytestmark = pytest.mark.skipif(
    sys.platform != "win32", reason="Windows process cleanup"
)


def unlock(page, secret: str) -> None:
    page.get_by_label("Dashboard secret").fill(secret)
    page.get_by_role("button", name="Unlock dashboard").click()
    expect(page.get_by_role("heading", name="Overview")).to_be_visible()


def test_invalid_dashboard_secret_does_not_unlock(dashboard_page):
    page, secret = dashboard_page
    page.get_by_label("Dashboard secret").fill("incorrect")
    page.get_by_role("button", name="Unlock dashboard").click()
    expect(page.get_by_text("Incorrect dashboard secret.")).to_be_visible()
    expect(page.get_by_role("heading", name="Overview")).to_have_count(0)
    unlock(page, secret)
    expect(page.get_by_text("Python required.")).to_be_visible()


def test_dashboard_search_filters_indexed_job(dashboard_page):
    page, secret = dashboard_page
    unlock(page, secret)
    search = page.get_by_label("Search company, title or location")
    search.fill("EXAMPLE")
    search.press("Enter")
    expect(page.get_by_text("Python required.")).to_be_visible()
    search.fill("no-such-employer")
    search.press("Enter")
    expect(
        page.get_by_text("No jobs match the current search and status filter.")
    ).to_be_visible()
    expect(page.get_by_label("Select a job")).to_have_count(0)
    search.clear()
    search.press("Enter")
    expect(page.get_by_text("Python required.")).to_be_visible()


def test_report_downloads_in_local_browser(dashboard_page):
    page, secret = dashboard_page
    unlock(page, secret)
    for period in ("daily", "weekly"):
        with page.expect_download() as downloaded:
            page.get_by_role("button", name=f"Download {period} CSV").click()
        download = downloaded.value
        assert download.suggested_filename.startswith(period)
        rows = list(
            csv.DictReader(
                download.path().read_text(encoding="utf-8-sig").splitlines()
            )
        )
        assert any(row["status"] == "discovered" for row in rows)
