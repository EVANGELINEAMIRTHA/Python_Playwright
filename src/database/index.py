import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from src.database.models import (
    ApplicationEvent,
    ApplicationRecord,
    CandidateProfileRecord,
    GeneratedDocumentRecord,
    JDAnalysisRecord,
    JobDescriptionRecord,
    JobRecord,
    JobSourceRecord,
    MatchScoreRecord,
)
from src.documents.cover_letter import CoverLetterError
from src.documents.pdf_quality import PDFValidationError
from src.documents.pipeline import DocumentPipelineError, load_document_manifest
from src.documents.resume_tailoring import TailoringError
from src.extraction.job_descriptions import JobDescriptionStore, JobStorageError
from src.filtering.deduplication import detect_duplicates, ownership_priority
from src.filtering.eligibility import evaluate_eligibility
from src.filtering.evidence import reviewed_facts
from src.filtering.models import (
    DEFAULT_FILTER_CONFIG,
    DuplicateDecision,
    JobCandidate,
    Reason,
    load_filter_config,
)
from src.intelligence.jd_analyzer import AnalysisError, load_current_analysis
from src.intelligence.matching import (
    MatchError,
    load_current_match,
)
from src.profile.repository import ProfileRepository
from src.utils.metrics import timed_operation

logger = logging.getLogger(__name__)


class _IndexStore(JobDescriptionStore):
    """Use a single directory snapshot while indexing under the single-writer rule."""

    def __init__(self, root: Path, directories: dict[str, Path]) -> None:
        super().__init__(root)
        self.directories = directories

    def _find_directory(self, identifier: str) -> Path:
        directory = self.directories.get(identifier)
        if directory is None or not directory.is_dir():
            return super()._find_directory(identifier)
        return directory


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@timed_operation("index")
def index_files(
    factory: sessionmaker[Session],
    store: JobDescriptionStore,
    repository: ProfileRepository,
) -> int:
    """Rebuild file references transactionally, preserving workflow history."""
    paths = sorted(store.root.glob("*\\job_metadata.json"))
    identifiers = [path.parent.name.rsplit("-", 1)[-1] for path in paths]
    if len(identifiers) != len(set(identifiers)):
        raise JobStorageError("Multiple folders found for the same job")
    identifiers_set = set(identifiers)
    if store.root.exists():
        folders = [
            path.name.rsplit("-", 1)[-1]
            for path in store.root.iterdir()
            if path.is_dir() and path.name.rsplit("-", 1)[-1] in identifiers_set
        ]
        if len(folders) != len(set(folders)):
            raise JobStorageError("Multiple folders found for the same job")
    store = _IndexStore(
        store.root,
        {
            identifier: path.parent
            for path, identifier in zip(paths, identifiers, strict=True)
        },
    )
    stored_jobs = [store.load(identifier) for identifier in identifiers]
    profile = repository.load() if repository.path.exists() else None
    config = load_filter_config(DEFAULT_FILTER_CONFIG)
    evaluated_at = datetime.now(timezone.utc)
    with factory.begin() as session:
        existing = {record.id: record for record in session.scalars(select(JobRecord))}
        review_events: dict[str, list[ApplicationEvent]] = {}
        for event in session.scalars(
            select(ApplicationEvent).where(
                ApplicationEvent.event_type.in_(
                    ("eligibility_review", "vacancy_review")
                )
            )
        ):
            review_events.setdefault(event.job_id, []).append(event)
        eligibility = {}
        for item in stored_jobs:
            identifier = item.metadata.stable_id
            record = existing.get(identifier)
            facts = (
                reviewed_facts(record, review_events.get(identifier, []))
                if record is not None
                and sha256(item.directory / "job_metadata.json")
                == record.metadata_sha256
                else None
            )
            candidate = (
                JobCandidate(job=item.metadata.job, facts=facts)
                if facts is not None
                else JobCandidate(job=item.metadata.job)
            )
            eligibility[identifier] = evaluate_eligibility(
                candidate, config, now=evaluated_at
            )
        active = {
            application.job_id
            for application in session.scalars(select(ApplicationRecord))
            if application.status
            not in {"discovered", "analyzed", "rejected", "closed"}
        }
        stored_jobs.sort(
            key=lambda item: (
                *ownership_priority(
                    eligibility[item.metadata.stable_id],
                    item.metadata.stable_id in active,
                ),
                0 if item.metadata.stable_id in existing else 1,
                1
                if item.metadata.stable_id in existing
                and existing[item.metadata.stable_id].duplicate_status == "archived"
                else 0,
                existing[item.metadata.stable_id].discovered_at
                if item.metadata.stable_id in existing
                else item.metadata.job.retrieved_at.astimezone(
                    timezone.utc
                ).isoformat(),
                item.metadata.stable_id,
            )
        )
        decisions = detect_duplicates([item.metadata.job for item in stored_jobs])
        for position, duplicate in enumerate(decisions):
            owner_rejected = (
                duplicate.related_index is not None
                and eligibility[
                    stored_jobs[duplicate.related_index].metadata.stable_id
                ].status
                == "rejected"
            )
            if duplicate.status == "archived" and (
                stored_jobs[position].metadata.stable_id in active
                or (
                    owner_rejected
                    and eligibility[stored_jobs[position].metadata.stable_id].status
                    != "rejected"
                )
            ):
                decisions[position] = DuplicateDecision(
                    status="review",
                    related_index=duplicate.related_index,
                    reason=Reason(
                        code="active_duplicate",
                        explanation=(
                            "A possible duplicate has an active application or "
                            "a rejected representative; review before archiving."
                        ),
                        disposition="review",
                    ),
                )
        session.execute(update(JobRecord).values(file_available=False))
        if profile is not None:
            profile_path = str(repository.path.resolve())
            existing_profile = session.scalar(
                select(CandidateProfileRecord).where(
                    CandidateProfileRecord.path == profile_path
                )
            )
            if existing_profile is None:
                session.add(
                    CandidateProfileRecord(
                        path=profile_path, sha256=sha256(repository.path)
                    )
                )
            else:
                existing_profile.sha256 = sha256(repository.path)
        for stored, duplicate in zip(stored_jobs, decisions, strict=True):
            job = stored.metadata.job
            identifier = stored.metadata.stable_id
            source = session.scalar(
                select(JobSourceRecord).where(
                    JobSourceRecord.source == job.source,
                    JobSourceRecord.instance == job.source_instance,
                )
            )
            if source is None:
                source = JobSourceRecord(
                    source=job.source, instance=job.source_instance
                )
                session.add(source)
                session.flush()
            record = session.get(JobRecord, identifier)
            if record is None:
                record = JobRecord(
                    id=identifier,
                    source_id=source.id,
                    source_job_id=job.source_job_id,
                    company=job.company,
                    title=job.title,
                    location=job.location,
                    job_url=job.job_url,
                    discovered_at=job.retrieved_at.astimezone(timezone.utc).isoformat(),
                    metadata_sha256=sha256(stored.directory / "job_metadata.json"),
                )
                session.add(record)
                session.flush()
                session.add(
                    ApplicationRecord(
                        job_id=identifier,
                        status="discovered",
                        updated_at=job.retrieved_at.astimezone(
                            timezone.utc
                        ).isoformat(),
                        approved_manifest_sha256=None,
                    )
                )
                session.flush()
                session.add(
                    ApplicationEvent(
                        job_id=identifier,
                        occurred_at=job.retrieved_at.astimezone(
                            timezone.utc
                        ).isoformat(),
                        event_type="discovered",
                        status="discovered",
                        details=None,
                    )
                )
            record.company = job.company
            record.file_available = True
            record.title = job.title
            record.location = job.location
            record.job_url = job.job_url
            record.metadata_sha256 = sha256(stored.directory / "job_metadata.json")
            record.duplicate_status = duplicate.status
            errors: list[str] = []
            record.duplicate_reason = (
                (
                    duplicate.reason.explanation
                    + " Representative selected by eligibility, preference mismatches, "
                    "active application, and stable existing ownership."
                )
                if duplicate.reason
                else None
            )
            record.duplicate_of = (
                stored_jobs[duplicate.related_index].metadata.stable_id
                if duplicate.related_index is not None
                else None
            )
            for snapshot in stored.metadata.descriptions:
                found = session.scalar(
                    select(JobDescriptionRecord).where(
                        JobDescriptionRecord.job_id == identifier,
                        JobDescriptionRecord.sha256 == snapshot.sha256,
                    )
                )
                if found is None:
                    snapshot_path = (
                        stored.directory / "original_jd.md"
                        if snapshot.original
                        else stored.directory / "jd_versions" / f"{snapshot.sha256}.md"
                    )
                    session.add(
                        JobDescriptionRecord(
                            job_id=identifier,
                            sha256=snapshot.sha256,
                            path=str(snapshot_path.resolve()),
                            retrieved_at=snapshot.retrieved_at.isoformat(),
                            original=snapshot.original,
                        )
                    )
            analysis_path = stored.directory / "job_analysis.json"
            saved = None
            if analysis_path.exists():
                try:
                    saved = load_current_analysis(store, identifier)
                except (AnalysisError, OSError) as exc:
                    errors.append(f"JD analysis: {exc}")
            if saved is not None:
                session.merge(
                    JDAnalysisRecord(
                        job_id=identifier,
                        path=str(analysis_path.resolve()),
                        sha256=sha256(analysis_path),
                    )
                )
            else:
                existing_analysis = session.get(JDAnalysisRecord, identifier)
                if existing_analysis is not None:
                    session.delete(existing_analysis)
            match_path = stored.directory / "match_analysis.json"
            if match_path.exists():
                try:
                    if profile is None or saved is None:
                        raise MatchError("Match analysis is stale")
                    match = load_current_match(store, identifier, profile)
                except (AnalysisError, MatchError, OSError, ValueError) as exc:
                    errors.append(f"Match: {exc}")
                    match = None
            else:
                match = None
            if match is not None:
                session.merge(
                    MatchScoreRecord(
                        job_id=identifier,
                        path=str(match_path.resolve()),
                        sha256=sha256(match_path),
                        score=float(match.score),
                        possible_score=float(match.possible_score),
                        recommendation=match.recommendation,
                    )
                )
            else:
                existing_match = session.get(MatchScoreRecord, identifier)
                if existing_match is not None:
                    session.delete(existing_match)
            manifest_path = stored.directory / "documents" / "document_manifest.json"
            if manifest_path.exists():
                try:
                    manifest = load_document_manifest(store, identifier)
                except (
                    AnalysisError,
                    CoverLetterError,
                    DocumentPipelineError,
                    MatchError,
                    PDFValidationError,
                    TailoringError,
                    ValueError,
                    OSError,
                ) as exc:
                    errors.append(f"Documents: {exc}")
                    manifest = None
            else:
                manifest = None
            if manifest is not None:
                for kind, document in (
                    ("resume", manifest.resume),
                    ("cover_letter", manifest.cover_letter),
                ):
                    existing_document = session.scalar(
                        select(GeneratedDocumentRecord).where(
                            GeneratedDocumentRecord.job_id == identifier,
                            GeneratedDocumentRecord.kind == kind,
                        )
                    )
                    if existing_document is None:
                        existing_document = GeneratedDocumentRecord(
                            job_id=identifier,
                            kind=kind,
                            path="",
                            sha256=None,
                            status=document.status,
                        )
                        session.add(existing_document)
                    filename = "tailored_resume" if kind == "resume" else kind
                    existing_document.path = str(
                        (manifest_path.parent / f"{filename}.pdf").resolve()
                    )
                    existing_document.sha256 = document.pdf_sha256
                    existing_document.status = document.status
            else:
                for existing_document in session.scalars(
                    select(GeneratedDocumentRecord).where(
                        GeneratedDocumentRecord.job_id == identifier
                    )
                ):
                    session.delete(existing_document)
            record.index_error = "; ".join(errors) if errors else None
            if errors:
                logger.warning("Job %s has %d indexing errors", identifier, len(errors))
        session.flush()
    return len(stored_jobs)
