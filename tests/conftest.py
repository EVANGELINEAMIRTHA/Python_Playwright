"""Synthetic data and isolated dashboard for the browser tests."""

import os
import secrets
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

from src.database.connection import create_database
from src.database.index import index_files
from src.discovery.job_sources import DiscoveredJob
from src.extraction.job_descriptions import JobDescriptionStore
from src.profile.models import CandidateProfile
from src.profile.repository import ProfileRepository

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def dashboard_server(tmp_path: Path):
    with sync_playwright() as playwright:
        if not Path(playwright.chromium.executable_path).exists():
            pytest.skip("Playwright Chromium is not installed")
    store = JobDescriptionStore(tmp_path / "jobs")
    repository = ProfileRepository(tmp_path / "profile.json")
    repository.path.write_text(CandidateProfile().model_dump_json(), encoding="utf-8")
    factory = create_database(tmp_path / "app.sqlite3")
    job = DiscoveredJob.model_validate(
        {
            "source": "greenhouse",
            "source_instance": "example",
            "source_job_id": "1",
            "company": "Example",
            "title": "Engineer",
            "location": "Remote",
            "job_url": "https://example.invalid/1",
            "source_url": "https://example.invalid",
            "retrieved_at": datetime.now(UTC),
            "source_updated_at": None,
            "requisition_id": None,
            "description_source": "Python required.",
            "description_text": None,
        }
    )
    store.create(job)
    index_files(factory, store, repository)
    factory.kw["bind"].dispose()

    script = tmp_path / "dashboard_test_app.py"
    script.write_text(
        "import runpy\n"
        "from pathlib import Path\n"
        "import src.database.connection as db\n"
        "import src.database.index\n"
        "import src.extraction.job_descriptions as jobs\n"
        "import src.profile.repository as profiles\n"
        "if not hasattr(db, '_original_factory'):\n"
        "    db._original_factory = db.create_database\n"
        "    jobs._original_store = jobs.JobDescriptionStore\n"
        "    profiles._original_repository = profiles.ProfileRepository\n"
        "db.create_database = lambda: "
        f"db._original_factory(Path({str(tmp_path / 'app.sqlite3')!r}))\n"
        "jobs.JobDescriptionStore = lambda: "
        f"jobs._original_store(Path({str(store.root)!r}))\n"
        "profiles.ProfileRepository = lambda: "
        f"profiles._original_repository(Path({str(repository.path)!r}))\n"
        f"runpy.run_path({str(PROJECT_ROOT / 'dashboard' / 'app.py')!r})\n",
        encoding="utf-8",
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    secret = secrets.token_urlsafe(32)
    environment = os.environ.copy()
    environment["CAREERPILOT_DASHBOARD_SECRET"] = secret
    environment["CAREERPILOT_LANGFUSE_ENABLED"] = "0"
    environment["PYTHONPATH"] = str(PROJECT_ROOT)
    log_path = tmp_path / "server.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(script),
                "--server.address",
                "127.0.0.1",
                "--server.port",
                str(port),
                "--server.headless",
                "true",
                "--browser.gatherUsageStats",
                "false",
            ],
            cwd=PROJECT_ROOT,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            url = f"http://127.0.0.1:{port}"
            for _ in range(100):
                if process.poll() is not None:
                    pytest.fail(f"Dashboard exited: {log_path.read_text()}")
                try:
                    with urllib.request.urlopen(f"{url}/_stcore/health", timeout=1):
                        break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(0.1)
            else:
                pytest.fail(f"Dashboard did not start: {log_path.read_text()}")
            yield url, secret
        finally:
            if process.poll() is None:
                subprocess.run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-Command",
                        f"Stop-Process -Id {process.pid}",
                    ],
                    check=True,
                )
            process.wait(timeout=10)


@pytest.fixture
def dashboard_page(dashboard_server):
    url, secret = dashboard_server
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.goto(url)
            yield page, secret
        finally:
            browser.close()
