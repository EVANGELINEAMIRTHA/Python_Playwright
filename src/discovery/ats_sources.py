import logging
import math
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from typing import Annotated

import httpx
from bs4 import BeautifulSoup
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError

from src.discovery.job_sources import (
    DiscoveredJob,
    IncompleteListing,
    JobSourceError,
    NonEmptyText,
    SourceRateLimited,
)
from src.utils.metrics import timed_operation

logger = logging.getLogger(__name__)
_BOARD_TOKEN = re.compile(r"[A-Za-z0-9_-]+\Z")
_HTML_TAG = re.compile(r"</?[A-Za-z][^>]*>")
_MAX_RESPONSE_BYTES = 10 * 1024 * 1024
_MIN_INTERVAL_SECONDS = 60.0
_MAX_ATTEMPTS = 3
_MAX_RETRY_WAIT_SECONDS = 300.0
_TRANSIENT_HTTP_STATUSES = {500, 502, 503, 504}


def _retry_delay(value: str | None) -> float:
    if value is None:
        return _MIN_INTERVAL_SECONDS
    if value.isascii() and value.isdigit():
        return float(value)
    try:
        date = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        return _MIN_INTERVAL_SECONDS
    if date.tzinfo is None:
        return _MIN_INTERVAL_SECONDS
    return max(0.0, (date - datetime.now(timezone.utc)).total_seconds())


@timed_operation("jd_extraction")
def _description_text(content: str | None) -> str | None:
    if not content:
        return None
    html = content if _HTML_TAG.search(content) else unescape(content)
    return BeautifulSoup(html, "html.parser").get_text(separator="\n", strip=True)


class _Location(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None


class _GreenhouseJob(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: Annotated[int, Field(strict=True, gt=0)]
    title: NonEmptyText
    absolute_url: str | None = None
    location: _Location | None = None
    updated_at: AwareDatetime | None = None
    first_published: AwareDatetime | None = None
    requisition_id: str | None = None
    content: str | None = None


class _Meta(BaseModel):
    model_config = ConfigDict(extra="ignore")

    total: Annotated[int, Field(strict=True, ge=0)]


class _GreenhouseResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    jobs: list[_GreenhouseJob]
    meta: _Meta | None = None


class _TransientSourceError(JobSourceError):
    def __init__(self, message: str, retry_after: str | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class PartialGreenhouseScan(JobSourceError):
    def __init__(
        self,
        jobs: list[DiscoveredJob],
        incomplete: list[IncompleteListing] | None = None,
    ) -> None:
        message = "Greenhouse returned an incomplete listing response"
        if incomplete:
            message += ": missing employer or job URL"
        super().__init__(message)
        self.jobs = jobs
        self.incomplete = incomplete or []


class GreenhouseJobSource:
    """Read published listings from one explicitly configured public job board."""

    def __init__(
        self,
        board_token: str,
        company: str,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        if not isinstance(board_token, str) or not _BOARD_TOKEN.fullmatch(board_token):
            raise ValueError("Invalid Greenhouse board token")
        if not isinstance(company, str) or not company.strip():
            raise ValueError("A company label is required")
        self.board_token = board_token
        self.company = company.strip()
        self._client = client
        self._next_allowed_at = 0.0
        self.last_scan_complete = False

    def fetch_jobs(self) -> list[DiscoveredJob]:
        self.last_scan_complete = False
        try:
            jobs = self._fetch_jobs()
        except JobSourceError:
            logger.warning("Greenhouse discovery failed for board %s", self.board_token)
            raise
        logger.info(
            "Greenhouse discovery finished for board %s: %s jobs; completeness=%s",
            self.board_token,
            len(jobs),
            "complete" if self.last_scan_complete else "incomplete",
        )
        return jobs

    def _fetch_jobs(self) -> list[DiscoveredJob]:
        now = time.monotonic()
        if now < self._next_allowed_at:
            remaining = self._next_allowed_at - now
            raise SourceRateLimited(
                str(math.ceil(remaining)) if math.isfinite(remaining) else None
            )
        url = (
            f"https://boards-api.greenhouse.io/v1/boards/{self.board_token}/jobs"
            "?content=true"
        )
        if self._client is not None:
            data, next_page = self._fetch_with_retries(self._client, url)
        else:
            with httpx.Client(
                timeout=15.0,
                follow_redirects=False,
                trust_env=False,
                headers={"User-Agent": "CareerPilotAI/0.1"},
            ) as client:
                data, next_page = self._fetch_with_retries(client, url)
        try:
            response = _GreenhouseResponse.model_validate_json(data)
            if len({job.id for job in response.jobs}) != len(response.jobs):
                raise JobSourceError("Greenhouse returned duplicate listing IDs")
            if response.meta is None:
                logger.warning(
                    "Greenhouse scan completeness is unknown: meta.total is missing"
                )
            retrieved_at: datetime = datetime.now(timezone.utc)
            jobs: list[DiscoveredJob] = []
            incomplete: list[IncompleteListing] = []
            for job in response.jobs:
                listing_data = {
                    "source": "greenhouse",
                    "source_instance": self.board_token,
                    "source_job_id": str(job.id),
                    "company": self.company,
                    "title": job.title,
                    "location": (job.location.name or "").strip() or None
                    if job.location
                    else None,
                    "job_url": (job.absolute_url or "").strip() or None,
                    "source_url": url,
                    "retrieved_at": retrieved_at,
                    "source_updated_at": job.updated_at,
                    "requisition_id": (job.requisition_id or "").strip() or None,
                    "posted_at": job.first_published,
                    "description_source": job.content,
                    "description_text": _description_text(job.content),
                }
                if listing_data["job_url"] is None:
                    incomplete.append(IncompleteListing.model_validate(listing_data))
                else:
                    jobs.append(DiscoveredJob.model_validate(listing_data))
            if next_page:
                raise PartialGreenhouseScan(jobs, incomplete)
            if response.meta is not None and response.meta.total != len(response.jobs):
                logger.warning("Greenhouse returned an incomplete listing response")
                if response.meta.total > len(response.jobs):
                    raise PartialGreenhouseScan(jobs, incomplete)
                raise JobSourceError(
                    "Greenhouse returned an incomplete listing response"
                )
            if incomplete:
                raise PartialGreenhouseScan(jobs, incomplete)
            self.last_scan_complete = response.meta is not None
            return jobs
        except ValidationError as exc:
            logger.warning("Greenhouse returned invalid listing data")
            raise JobSourceError("Greenhouse returned invalid listing data") from exc

    def _fetch_with_retries(self, client: httpx.Client, url: str) -> tuple[bytes, bool]:
        for attempt in range(_MAX_ATTEMPTS):
            self._next_allowed_at = time.monotonic() + _MIN_INTERVAL_SECONDS
            try:
                return self._fetch(client, url)
            except SourceRateLimited as exc:
                self._next_allowed_at = max(
                    self._next_allowed_at,
                    time.monotonic() + _retry_delay(exc.retry_after),
                )
                raise
            except _TransientSourceError as exc:
                retry_delay = _MIN_INTERVAL_SECONDS * (2**attempt)
                if exc.retry_after is not None:
                    retry_delay = max(retry_delay, _retry_delay(exc.retry_after))
                    self._next_allowed_at = max(
                        self._next_allowed_at, time.monotonic() + retry_delay
                    )
                if (
                    attempt + 1 == _MAX_ATTEMPTS
                    or retry_delay > _MAX_RETRY_WAIT_SECONDS
                ):
                    raise JobSourceError(str(exc)) from exc
                logger.warning(
                    "Greenhouse transient failure; retrying attempt %s "
                    "after %.0f seconds",
                    attempt + 2,
                    retry_delay,
                )
                time.sleep(retry_delay)
        raise AssertionError("unreachable")

    @staticmethod
    def _fetch(client: httpx.Client, url: str) -> tuple[bytes, bool]:
        try:
            with client.stream("GET", url, follow_redirects=False) as response:
                if response.status_code == 429:
                    logger.warning("Greenhouse rate limited the request")
                    raise SourceRateLimited(response.headers.get("Retry-After"))
                if response.status_code in _TRANSIENT_HTTP_STATUSES:
                    raise _TransientSourceError(
                        f"Greenhouse request failed with HTTP {response.status_code}",
                        response.headers.get("Retry-After"),
                    )
                if not response.is_success:
                    logger.warning(
                        "Greenhouse request failed with HTTP %s", response.status_code
                    )
                    raise JobSourceError(
                        f"Greenhouse request failed with HTTP {response.status_code}"
                    )
                chunks: list[bytes] = []
                size = 0
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > _MAX_RESPONSE_BYTES:
                        logger.warning("Greenhouse response exceeded the size limit")
                        raise JobSourceError(
                            "Greenhouse response exceeded the size limit"
                        )
                    chunks.append(chunk)
                return b"".join(chunks), "next" in response.links
        except (
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.RemoteProtocolError,
        ) as exc:
            raise _TransientSourceError(
                "Greenhouse request failed due to a network error"
            ) from exc
        except httpx.HTTPError as exc:
            logger.warning("Greenhouse request failed due to a network error")
            raise JobSourceError(
                "Greenhouse request failed due to a network error"
            ) from exc
