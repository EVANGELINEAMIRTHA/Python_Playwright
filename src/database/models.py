"""SQLite index and workflow records; source documents remain on disk."""

from sqlalchemy import ForeignKey, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class CandidateProfileRecord(Base):
    __tablename__ = "candidate_profiles"
    id: Mapped[int] = mapped_column(primary_key=True)
    path: Mapped[str] = mapped_column(unique=True)
    sha256: Mapped[str]


class JobSourceRecord(Base):
    __tablename__ = "job_sources"
    __table_args__ = (UniqueConstraint("source", "instance"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    source: Mapped[str]
    instance: Mapped[str]


class DiscoveryScanRecord(Base):
    __tablename__ = "discovery_scans"
    id: Mapped[int] = mapped_column(primary_key=True)
    source: Mapped[str]
    instance: Mapped[str]
    scanned_at: Mapped[str]
    status: Mapped[str]
    listing_count: Mapped[int]
    error: Mapped[str | None]


class QuarantinedListingRecord(Base):
    __tablename__ = "quarantined_listings"
    id: Mapped[str] = mapped_column(primary_key=True)
    payload_json: Mapped[str]
    status: Mapped[str]
    first_seen_at: Mapped[str]
    last_seen_at: Mapped[str]
    resolved_job_id: Mapped[str | None]
    resolution_json: Mapped[str | None]


class QuarantineEvent(Base):
    __tablename__ = "quarantine_events"
    id: Mapped[int] = mapped_column(primary_key=True)
    listing_id: Mapped[str] = mapped_column(ForeignKey("quarantined_listings.id"))
    occurred_at: Mapped[str]
    event_type: Mapped[str]
    details: Mapped[str]


class JobRecord(Base):
    __tablename__ = "jobs"
    id: Mapped[str] = mapped_column(primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("job_sources.id"))
    source_job_id: Mapped[str]
    company: Mapped[str]
    title: Mapped[str]
    location: Mapped[str | None]
    job_url: Mapped[str]
    discovered_at: Mapped[str]
    metadata_sha256: Mapped[str]
    file_available: Mapped[bool] = mapped_column(default=True)
    index_error: Mapped[str | None]
    duplicate_status: Mapped[str] = mapped_column(default="unique")
    duplicate_reason: Mapped[str | None]
    duplicate_of: Mapped[str | None] = mapped_column(ForeignKey("jobs.id"))
    vacancy_state: Mapped[str] = mapped_column(default="unknown")
    last_seen_at: Mapped[str | None]


class JobDescriptionRecord(Base):
    __tablename__ = "job_descriptions"
    __table_args__ = (UniqueConstraint("job_id", "sha256"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id"))
    sha256: Mapped[str]
    path: Mapped[str]
    retrieved_at: Mapped[str]
    original: Mapped[bool]


class JDAnalysisRecord(Base):
    __tablename__ = "jd_analyses"
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id"), primary_key=True)
    path: Mapped[str]
    sha256: Mapped[str]


class MatchScoreRecord(Base):
    __tablename__ = "match_scores"
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id"), primary_key=True)
    path: Mapped[str]
    sha256: Mapped[str]
    score: Mapped[float]
    possible_score: Mapped[float]
    recommendation: Mapped[str]


class GeneratedDocumentRecord(Base):
    __tablename__ = "generated_documents"
    __table_args__ = (UniqueConstraint("job_id", "kind"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id"))
    kind: Mapped[str]
    path: Mapped[str]
    sha256: Mapped[str | None]
    status: Mapped[str]


class ApplicationRecord(Base):
    __tablename__ = "applications"
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id"), primary_key=True)
    status: Mapped[str]
    updated_at: Mapped[str]
    approved_manifest_sha256: Mapped[str | None]
    approved_cover_letter_required: Mapped[bool | None]


class ApplicationEvent(Base):
    __tablename__ = "application_events"
    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("applications.job_id"))
    occurred_at: Mapped[str]
    event_type: Mapped[str]
    status: Mapped[str]
    details: Mapped[str | None]


class ApprovalHistory(Base):
    __tablename__ = "approval_history"
    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("applications.job_id"))
    occurred_at: Mapped[str]
    manifest_sha256: Mapped[str]
    action: Mapped[str]


class InterviewRecord(Base):
    __tablename__ = "interviews"
    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("applications.job_id"))
    scheduled_at: Mapped[str]
    notes: Mapped[str]
