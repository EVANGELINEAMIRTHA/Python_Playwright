"""Connectors for job feeds that publish a documented public API."""

import ssl
from collections.abc import Mapping
from datetime import datetime, timezone
from html import unescape
from typing import Any

import httpx
from bs4 import BeautifulSoup

from src.discovery.job_sources import (
    DiscoveredJob,
    JobSourceError,
    SourceRateLimited,
)

_MAX_BYTES = 10 * 1024 * 1024
_USER_AGENT = "CareerPilotAI/0.1"


def _plain_text(value: str | None) -> str | None:
    if not value:
        return None
    text = BeautifulSoup(unescape(value), "html.parser").get_text(
        separator="\n", strip=True
    )
    return text or None


def _datetime(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        normalized = value.strip()
        if normalized.endswith("Z"):
            normalized = normalized[:-1] + "+00:00"
        parsed = datetime.fromisoformat(normalized)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    except ValueError:
        return None


def _request(
    client: httpx.Client,
    url: str,
    params: Mapping[str, str | int | float | bool | None],
) -> bytes:
    try:
        with client.stream(
            "GET", url, params=params, follow_redirects=False
        ) as response:
            if response.status_code == 429:
                raise SourceRateLimited(response.headers.get("Retry-After"))
            if not response.is_success:
                raise JobSourceError(
                    f"Public job feed returned HTTP {response.status_code}"
                )
            chunks: list[bytes] = []
            size = 0
            for chunk in response.iter_bytes():
                size += len(chunk)
                if size > _MAX_BYTES:
                    raise JobSourceError("Public job feed exceeded the size limit")
                chunks.append(chunk)
            return b"".join(chunks)
    except httpx.HTTPError as exc:
        raise JobSourceError("Public job feed request failed") from exc


class ArbeitnowSource:
    source_name = "Arbeitnow"

    def __init__(self, *, client: httpx.Client | None = None) -> None:
        self.client = client
        self.last_scan_complete = False

    def fetch_jobs(self) -> list[DiscoveredJob]:
        self.last_scan_complete = False
        url = "https://www.arbeitnow.com/api/job-board-api"
        if self.client is not None:
            data = _request(self.client, url, {})
        else:
            with httpx.Client(
                timeout=20,
                trust_env=False,
                follow_redirects=False,
                verify=ssl.create_default_context(),
                headers={"User-Agent": _USER_AGENT},
            ) as client:
                data = _request(client, url, {})
        payload = httpx.Response(200, content=data).json()
        rows = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            raise JobSourceError("Arbeitnow returned an invalid response")
        jobs: list[DiscoveredJob] = []
        seen: set[str] = set()
        retrieved = datetime.now(timezone.utc)
        for row in rows:
            if not isinstance(row, dict):
                continue
            slug = str(row.get("slug") or "").strip()
            title = str(row.get("title") or "").strip()
            company = str(row.get("company_name") or "").strip()
            job_url = str(row.get("url") or "").strip()
            if not slug or not title or not company or not job_url:
                continue
            if slug in seen:
                raise JobSourceError("Arbeitnow returned duplicate listing IDs")
            seen.add(slug)
            location = str(row.get("location") or "").strip() or None
            remote = row.get("remote")
            if isinstance(remote, bool) and remote and location:
                location = f"Remote, {location}"
            elif isinstance(remote, bool) and remote:
                location = "Remote"
            description = row.get("description")
            source_text = description if isinstance(description, str) else None
            jobs.append(
                DiscoveredJob(
                    source="Arbeitnow",
                    source_instance="arbeitnow",
                    source_job_id=slug,
                    company=company,
                    title=title,
                    location=location,
                    job_url=job_url,
                    source_url=job_url,
                    retrieved_at=retrieved,
                    source_updated_at=None,
                    requisition_id=slug,
                    posted_at=_datetime(row.get("created_at")),
                    description_source=source_text,
                    description_text=_plain_text(source_text),
                )
            )
        self.last_scan_complete = True
        return jobs


class JobicySource:
    source_name = "Jobicy"

    def __init__(self, *, client: httpx.Client | None = None) -> None:
        self.client = client
        self.last_scan_complete = False

    def fetch_jobs(self) -> list[DiscoveredJob]:
        self.last_scan_complete = False
        url = "https://jobicy.com/api/jobs"
        params: dict[str, str | int] = {
            "count": 100,
            "tag": "sdet,playwright,selenium,qa automation",
        }
        if self.client is not None:
            data = _request(self.client, url, params)
        else:
            with httpx.Client(
                timeout=20,
                trust_env=False,
                follow_redirects=False,
                verify=ssl.create_default_context(),
                headers={"User-Agent": _USER_AGENT},
            ) as client:
                data = _request(client, url, params)
        payload = httpx.Response(200, content=data).json()
        rows = payload.get("jobs") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            raise JobSourceError("Jobicy returned an invalid response")
        jobs: list[DiscoveredJob] = []
        seen: set[str] = set()
        retrieved = datetime.now(timezone.utc)
        for row in rows:
            if not isinstance(row, dict):
                continue
            job_id = str(row.get("id") or "").strip()
            title = str(row.get("jobTitle") or row.get("title") or "").strip()
            company = str(row.get("companyName") or row.get("company") or "").strip()
            job_url = str(
                row.get("url") or row.get("jobUrl") or row.get("job_url") or ""
            ).strip()
            if not job_id or not title or not company or not job_url:
                continue
            if job_id in seen:
                raise JobSourceError("Jobicy returned duplicate listing IDs")
            seen.add(job_id)
            location = row.get("jobGeo") or row.get("location")
            location_text = str(location).strip() if location else None
            description = row.get("jobDescription") or row.get("description")
            source_text = description if isinstance(description, str) else None
            jobs.append(
                DiscoveredJob(
                    source="Jobicy",
                    source_instance="jobicy",
                    source_job_id=job_id,
                    company=company,
                    title=title,
                    location=location_text,
                    job_url=job_url,
                    source_url=job_url,
                    retrieved_at=retrieved,
                    source_updated_at=None,
                    requisition_id=job_id,
                    posted_at=_datetime(
                        row.get("pubDate") or row.get("publicationDate")
                    ),
                    description_source=source_text,
                    description_text=_plain_text(source_text),
                )
            )
        self.last_scan_complete = True
        return jobs


class HimalayasSource:
    source_name = "Himalayas"

    def __init__(
        self,
        *,
        keywords: tuple[str, ...] = ("SDET", "QA automation", "Playwright"),
        client: httpx.Client | None = None,
    ) -> None:
        self.keywords = keywords
        self.client = client
        self.last_scan_complete = False

    def fetch_jobs(self) -> list[DiscoveredJob]:
        self.last_scan_complete = False
        url = "https://himalayas.app/jobs/api/search"
        jobs: list[DiscoveredJob] = []
        seen: set[str] = set()
        retrieved = datetime.now(timezone.utc)
        for keyword in self.keywords:
            params: dict[str, Any] = {
                "q": keyword,
                "country": "IN",
                "ai_training": "hide",
                "page": 1,
            }
            if self.client is not None:
                data = _request(self.client, url, params)
            else:
                with httpx.Client(
                    timeout=20,
                    trust_env=False,
                    follow_redirects=False,
                    verify=ssl.create_default_context(),
                    headers={"User-Agent": _USER_AGENT},
                ) as client:
                    data = _request(client, url, params)
            payload = httpx.Response(200, content=data).json()
            rows = payload.get("jobs") if isinstance(payload, dict) else None
            if not isinstance(rows, list):
                raise JobSourceError("Himalayas returned an invalid response")
            for row in rows:
                if not isinstance(row, dict):
                    continue
                guid = str(row.get("guid") or "").strip()
                title = str(row.get("title") or "").strip()
                company = str(row.get("companyName") or "").strip()
                job_url = str(row.get("applicationLink") or "").strip()
                if not guid or not title or not company or not job_url:
                    continue
                if guid in seen:
                    continue
                seen.add(guid)
                restrictions = row.get("locationRestrictions")
                location = (
                    ", ".join(str(item) for item in restrictions)
                    if isinstance(restrictions, list) and restrictions
                    else "Remote"
                )
                pub_date = row.get("pubDate")
                posted = (
                    datetime.fromtimestamp(pub_date, timezone.utc)
                    if isinstance(pub_date, (int, float))
                    else None
                )
                description = row.get("description")
                source_text = description if isinstance(description, str) else None
                jobs.append(
                    DiscoveredJob(
                        source="Himalayas",
                        source_instance="himalayas",
                        source_job_id=guid,
                        company=company,
                        title=title,
                        location=location,
                        job_url=job_url,
                        source_url=job_url,
                        retrieved_at=retrieved,
                        source_updated_at=None,
                        requisition_id=guid,
                        posted_at=posted,
                        description_source=source_text,
                        description_text=_plain_text(source_text),
                    )
                )
        self.last_scan_complete = True
        return jobs
