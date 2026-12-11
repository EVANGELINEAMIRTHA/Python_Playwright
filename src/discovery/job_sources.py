from collections.abc import Iterable
from typing import Annotated, Protocol
from urllib.parse import urlsplit

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    StringConstraints,
    field_validator,
    model_validator,
)

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class DiscoveredJob(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: NonEmptyText
    source_instance: NonEmptyText
    source_job_id: NonEmptyText
    company: NonEmptyText
    title: NonEmptyText
    location: NonEmptyText | None
    job_url: NonEmptyText
    source_url: NonEmptyText
    retrieved_at: AwareDatetime
    source_updated_at: AwareDatetime | None
    requisition_id: NonEmptyText | None
    posted_at: AwareDatetime | None = None
    description_source: str | None = None
    description_text: str | None = None

    @field_validator("job_url", "source_url")
    @classmethod
    def validate_http_url(cls, value: str) -> str:
        if any(character.isspace() or ord(character) < 32 for character in value):
            raise ValueError("A valid HTTP(S) URL without whitespace is required")
        parsed = urlsplit(value)
        try:
            port = parsed.port
        except ValueError as exc:
            raise ValueError("A valid HTTP(S) URL port is required") from exc
        if (
            parsed.scheme not in {"https", "http"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or port == 0
        ):
            raise ValueError("A valid HTTP(S) URL without credentials is required")
        return value


class IncompleteListing(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: NonEmptyText
    source_instance: NonEmptyText
    source_job_id: NonEmptyText
    company: NonEmptyText | None
    title: NonEmptyText
    location: NonEmptyText | None
    job_url: NonEmptyText | None
    source_url: NonEmptyText
    retrieved_at: AwareDatetime
    source_updated_at: AwareDatetime | None
    requisition_id: NonEmptyText | None
    posted_at: AwareDatetime | None = None
    description_source: str | None = None
    description_text: str | None = None

    @field_validator("job_url", "source_url")
    @classmethod
    def validate_urls(cls, value: str | None) -> str | None:
        return DiscoveredJob.validate_http_url(value) if value is not None else None

    @model_validator(mode="after")
    def require_missing_metadata(self) -> "IncompleteListing":
        if self.company is not None and self.job_url is not None:
            raise ValueError("A quarantined listing must have missing metadata")
        return self


class JobSource(Protocol):
    def fetch_jobs(self) -> list[DiscoveredJob]:
        """Return the source's discovered listings or raise a source error."""
        ...


def discover_jobs(sources: Iterable[JobSource]) -> list[DiscoveredJob]:
    jobs: list[DiscoveredJob] = []
    for source in sources:
        jobs.extend(source.fetch_jobs())
    return jobs


class JobSourceError(Exception):
    """A source could not produce a trustworthy listing response."""


class SourceRateLimited(JobSourceError):
    def __init__(self, retry_after: str | None) -> None:
        super().__init__("Source or local cooldown prevents a request; retry later")
        self.retry_after = retry_after
