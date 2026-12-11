from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from src.database.index import index_files
from src.database.models import JobRecord, QuarantinedListingRecord, QuarantineEvent
from src.discovery.job_sources import DiscoveredJob, IncompleteListing
from src.extraction.job_descriptions import JobDescriptionStore, stable_job_id
from src.profile.repository import ProfileRepository


class QuarantineResolution(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    company: str
    job_url: str
    evidence: str = Field(min_length=1, max_length=2000)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stored_listing(row: QuarantinedListingRecord) -> IncompleteListing:
    listing = IncompleteListing.model_validate_json(row.payload_json)
    if stable_job_id(listing) != row.id:
        raise ValueError("Quarantined listing source identity does not match")
    return listing


def add_quarantined(session: Session, listing: IncompleteListing) -> str:
    identifier = stable_job_id(listing)
    observed_at = _now()
    payload = listing.model_dump_json()
    row = session.get(QuarantinedListingRecord, identifier)
    if row is None:
        row = QuarantinedListingRecord(
            id=identifier,
            payload_json=payload,
            status="pending",
            first_seen_at=observed_at,
            last_seen_at=observed_at,
            resolved_job_id=None,
            resolution_json=None,
        )
        session.add(row)
        session.flush()
    else:
        if row.status not in {"pending", "resolved"}:
            raise ValueError("Unknown quarantine status")
        row.last_seen_at = observed_at
        previous = _stored_listing(row)
        if row.status == "resolved" and previous.model_dump(
            exclude={"retrieved_at"}
        ) != listing.model_dump(exclude={"retrieved_at"}):
            row.status = "pending"
            row.resolved_job_id = None
            row.resolution_json = None
        if row.status == "pending":
            row.payload_json = payload
    session.add(
        QuarantineEvent(
            listing_id=identifier,
            occurred_at=observed_at,
            event_type="observed",
            details=payload,
        )
    )
    return identifier


def record_quarantined(
    factory: sessionmaker[Session], listing: IncompleteListing
) -> str:
    with factory.begin() as session:
        return add_quarantined(session, listing)


def list_quarantined(factory: sessionmaker[Session]) -> list[dict[str, object]]:
    with factory() as session:
        rows = session.scalars(
            select(QuarantinedListingRecord).order_by(
                QuarantinedListingRecord.last_seen_at.desc()
            )
        )
        return [
            {
                "id": row.id,
                "status": row.status,
                "first_seen_at": row.first_seen_at,
                "last_seen_at": row.last_seen_at,
                "listing": _stored_listing(row).model_dump(mode="json"),
                "resolved_job_id": row.resolved_job_id,
            }
            for row in rows
        ]


def list_quarantine_events(
    factory: sessionmaker[Session], identifier: str
) -> list[dict[str, object]]:
    with factory() as session:
        if session.get(QuarantinedListingRecord, identifier) is None:
            raise ValueError("Quarantined listing not found")
        rows = session.scalars(
            select(QuarantineEvent)
            .where(QuarantineEvent.listing_id == identifier)
            .order_by(QuarantineEvent.id)
        )
        return [
            {
                "id": row.id,
                "occurred_at": row.occurred_at,
                "event_type": row.event_type,
                "details": row.details,
            }
            for row in rows
        ]


def resolve_quarantined(
    factory: sessionmaker[Session],
    store: JobDescriptionStore,
    repository: ProfileRepository,
    identifier: str,
    *,
    company: str,
    job_url: str,
    evidence: str,
    confirmed: bool,
) -> str:
    if confirmed is not True:
        raise ValueError("Explicit confirmation is required to resolve the listing")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("Resolution evidence is required")
    with factory() as session:
        row = session.get(QuarantinedListingRecord, identifier)
        if row is None:
            raise ValueError("Quarantined listing not found")
        payload = row.payload_json
        listing = _stored_listing(row)
        if listing.company is not None and company != listing.company:
            raise ValueError("The recorded employer cannot be replaced")
        if listing.job_url is not None and job_url != listing.job_url:
            raise ValueError("The recorded job URL cannot be replaced")
        job = DiscoveredJob.model_validate(
            {**listing.model_dump(), "company": company, "job_url": job_url}
        )
        resolution = QuarantineResolution(
            company=job.company, job_url=job.job_url, evidence=evidence.strip()
        )
        if row.status == "resolved":
            if row.resolution_json is None or row.resolved_job_id != stable_job_id(job):
                raise ValueError("Saved quarantine resolution is invalid")
            previous = QuarantineResolution.model_validate_json(row.resolution_json)
            if (previous.company, previous.job_url) != (job.company, job.job_url):
                raise ValueError("Listing was already resolved with different metadata")
            indexed = session.get(JobRecord, row.resolved_job_id)
            if indexed is None or not indexed.file_available:
                raise ValueError("Resolved job is not available in the index")
            stored = store.load(row.resolved_job_id)
            if (
                stored.metadata.job.company != job.company
                or stored.metadata.job.job_url != job.job_url
            ):
                raise ValueError("Resolved job metadata changed; review manually")
            return row.resolved_job_id
        if row.status != "pending":
            raise ValueError("Unknown quarantine status")
    job_id = stable_job_id(job)
    try:
        existing = store.load(job_id)
    except FileNotFoundError:
        store.create(job)
    else:
        excluded = {"retrieved_at", "description_source", "description_text"}
        if (
            existing.metadata.job.model_dump(exclude=excluded)
            != job.model_dump(exclude=excluded)
            or existing.latest_jd != job.description_source
        ):
            raise ValueError(
                "Existing job differs; review manually without overwriting it"
            )
    index_files(factory, store, repository)
    with factory.begin() as session:
        row = session.get(QuarantinedListingRecord, identifier)
        if row is None or row.status != "pending" or row.payload_json != payload:
            raise ValueError("Quarantined listing changed; review again")
        row.status = "resolved"
        row.resolved_job_id = job_id
        row.resolution_json = resolution.model_dump_json()
        session.add(
            QuarantineEvent(
                listing_id=identifier,
                occurred_at=_now(),
                event_type="resolved",
                details=resolution.model_dump_json(),
            )
        )
    return job_id
