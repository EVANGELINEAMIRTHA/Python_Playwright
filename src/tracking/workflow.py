from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError
from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from src.database.index import sha256
from src.database.models import (
    ApplicationEvent,
    ApplicationRecord,
    ApprovalHistory,
    InterviewRecord,
    JobRecord,
)
from src.documents.pipeline import (
    DocumentManifest,
    approve_document,
    load_document_manifest,
)
from src.documents.quality_assurance import require_current_qa
from src.extraction.job_descriptions import JobDescriptionStore
from src.filtering.eligibility import evaluate_eligibility
from src.filtering.evidence import (
    FactReview,
    ReviewedFactName,
    VacancyReview,
    reviewed_facts,
)
from src.filtering.models import (
    DEFAULT_FILTER_CONFIG,
    EligibilityDecision,
    FactName,
    JobCandidate,
    load_filter_config,
)
from src.intelligence.jd_analyzer import load_current_analysis
from src.intelligence.matching import MatchError, load_current_match
from src.profile.repository import ProfileRepository

Status = Literal[
    "discovered",
    "analyzed",
    "shortlisted",
    "documents_ready",
    "approved",
    "applied",
    "interview",
    "rejected",
    "closed",
]
VacancyDecision = Literal["open", "closed", "unknown"]
_NEXT: dict[str, set[str]] = {
    "discovered": {"analyzed", "rejected", "closed"},
    "analyzed": {"shortlisted", "rejected", "closed"},
    "shortlisted": {"documents_ready", "rejected", "closed"},
    "documents_ready": {"approved", "rejected", "closed"},
    "approved": {"documents_ready", "applied", "rejected", "closed"},
    "applied": {"interview", "rejected", "closed"},
    "interview": {"interview", "rejected", "closed"},
    "rejected": {"closed"},
    "closed": set(),
}


class WorkflowError(Exception):
    """A workflow transition cannot safely be recorded."""


class SubmissionDetails(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    confirmation: str | None
    manifest_sha256: str
    qa_sha256: str
    eligibility_evidence: str | None
    legacy_activity_sha256: str | None = None


def job_eligibility(
    store: JobDescriptionStore,
    identifier: str,
    *,
    factory: sessionmaker[Session] | None = None,
) -> EligibilityDecision:
    stored = store.load(identifier)
    if factory is None:
        candidate = JobCandidate(job=stored.metadata.job)
    else:
        with factory() as session:
            job = session.get(JobRecord, identifier)
            if job is None or not job.file_available:
                raise WorkflowError("Job is not available in the file index")
            if sha256(stored.directory / "job_metadata.json") != job.metadata_sha256:
                raise WorkflowError("Job metadata changed; refresh the index")
            events = list(
                session.scalars(
                    select(ApplicationEvent).where(
                        ApplicationEvent.job_id == identifier
                    )
                )
            )
            candidate = JobCandidate(
                job=stored.metadata.job, facts=reviewed_facts(job, events)
            )
    return evaluate_eligibility(
        candidate,
        load_filter_config(DEFAULT_FILTER_CONFIG),
        now=datetime.now(timezone.utc),
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def record_eligibility_review(
    factory: sessionmaker[Session],
    store: JobDescriptionStore,
    identifier: str,
    *,
    field: ReviewedFactName,
    state: Literal["verified", "unknown", "inferred", "rejected"],
    value: object,
    source: str,
    evidence: str,
    confirmed: bool,
    resolve_conflict: bool = False,
) -> None:
    if confirmed is not True:
        raise WorkflowError("Explicit eligibility fact review confirmation is required")
    with factory.begin() as session:
        job = session.get(JobRecord, identifier)
        application = session.get(ApplicationRecord, identifier)
        if job is None or application is None or not job.file_available:
            raise WorkflowError("Job is not available in the file index")
        stored = store.load(identifier)
        if sha256(stored.directory / "job_metadata.json") != job.metadata_sha256:
            raise WorkflowError("Job metadata changed; refresh the index")
        review = FactReview.model_validate(
            {
                "field": field,
                "state": state,
                "value": value,
                "source": source,
                "evidence": evidence,
                "metadata_sha256": job.metadata_sha256,
                "resolve_conflict": resolve_conflict,
            }
        )
        session.add(
            ApplicationEvent(
                job_id=identifier,
                occurred_at=_now(),
                event_type="eligibility_review",
                status=application.status,
                details=review.model_dump_json(),
            )
        )


def record_vacancy_review(
    factory: sessionmaker[Session],
    store: JobDescriptionStore,
    identifier: str,
    *,
    decision: VacancyDecision,
    evidence: str,
    confirmed: bool,
) -> None:
    if confirmed is not True:
        raise WorkflowError("Explicit vacancy review confirmation is required")
    if not isinstance(evidence, str) or not evidence.strip():
        raise WorkflowError("Vacancy review evidence or explanation is required")
    with factory.begin() as session:
        job = session.get(JobRecord, identifier)
        application = session.get(ApplicationRecord, identifier)
        if job is None or application is None or not job.file_available:
            raise WorkflowError("Job is not available in the file index")
        stored = store.load(identifier)
        if sha256(stored.directory / "job_metadata.json") != job.metadata_sha256:
            raise WorkflowError("Job metadata changed; refresh the index")
        review = VacancyReview(
            decision=decision,
            evidence=evidence.strip(),
            metadata_sha256=job.metadata_sha256,
            listing_state=job.vacancy_state,
            last_seen_at=job.last_seen_at,
        )
        session.add(
            ApplicationEvent(
                job_id=identifier,
                occurred_at=_now(),
                event_type="vacancy_review",
                status=application.status,
                details=review.model_dump_json(),
            )
        )


def _require_open_vacancy(session: Session, job: JobRecord) -> int:
    event = session.scalar(
        select(ApplicationEvent)
        .where(
            ApplicationEvent.job_id == job.id,
            ApplicationEvent.event_type == "vacancy_review",
        )
        .order_by(ApplicationEvent.id.desc())
        .limit(1)
    )
    if event is None or event.details is None:
        raise WorkflowError("A recorded open vacancy review with evidence is required")
    try:
        review = VacancyReview.model_validate_json(event.details)
    except ValidationError as exc:
        raise WorkflowError("Recorded vacancy review is invalid") from exc
    if (
        review.metadata_sha256 != job.metadata_sha256
        or review.listing_state != job.vacancy_state
        or review.last_seen_at != job.last_seen_at
    ):
        raise WorkflowError("Vacancy review is stale; review the listing again")
    if review.decision != "open" or not review.evidence.strip():
        raise WorkflowError("Vacancy is not confirmed open with evidence")
    return event.id


def current_manifest(
    store: JobDescriptionStore, identifier: str
) -> tuple[DocumentManifest, str]:
    path = store.load(identifier).directory / "documents" / "document_manifest.json"
    before = sha256(path)
    manifest = load_document_manifest(store, identifier)
    if before != sha256(path):
        raise WorkflowError("Documents changed during review")
    return manifest, before


def approve_pdf(
    factory: sessionmaker[Session],
    store: JobDescriptionStore,
    identifier: str,
    *,
    document: Literal["resume", "cover_letter"],
    approved_pdf_sha256: str,
    confirmed: bool,
    approved_qa_sha256: str = "",
    cover_letter_required: bool = True,
) -> None:
    if confirmed is not True:
        raise WorkflowError("Explicit PDF review confirmation is required")
    _, before = current_manifest(store, identifier)
    with factory.begin() as session:
        if session.get(ApplicationRecord, identifier) is None:
            raise WorkflowError("Index the job before approving documents")
        session.add(
            ApprovalHistory(
                job_id=identifier,
                occurred_at=_now(),
                manifest_sha256=before,
                action=f"{document}_approval_requested",
            )
        )
    approve_document(
        store,
        identifier,
        document=document,
        approved_pdf_sha256=approved_pdf_sha256,
        approved_qa_sha256=approved_qa_sha256,
        cover_letter_required=cover_letter_required,
        confirmed=confirmed,
    )
    _, after = current_manifest(store, identifier)
    with factory.begin() as session:
        session.add(
            ApprovalHistory(
                job_id=identifier,
                occurred_at=_now(),
                manifest_sha256=after,
                action=f"{document}_approved",
            )
        )


def transition(
    factory: sessionmaker[Session],
    store: JobDescriptionStore,
    repository: ProfileRepository,
    identifier: str,
    status: Status,
    *,
    confirmed: bool = False,
    approved_manifest_sha256: str | None = None,
    approved_qa_sha256: str = "",
    cover_letter_required: bool | None = None,
    eligibility_reviewed: bool = False,
    confirmation: str | None = None,
    legacy_activity_sha256: str | None = None,
) -> int:
    if type(confirmed) is not bool:
        raise ValueError("confirmed must be a boolean")
    if type(eligibility_reviewed) is not bool:
        raise ValueError("eligibility_reviewed must be a boolean")
    if confirmation is not None and not confirmation.strip():
        raise ValueError("Confirmation cannot be blank")
    if cover_letter_required is not None and type(cover_letter_required) is not bool:
        raise ValueError("cover_letter_required must be a boolean")
    with factory.begin() as session:
        job = session.get(JobRecord, identifier)
        application = session.get(ApplicationRecord, identifier)
        if job is None or application is None or not job.file_available:
            raise WorkflowError("Job is not available in the file index")
        stored = store.load(identifier)
        if sha256(stored.directory / "job_metadata.json") != job.metadata_sha256:
            raise WorkflowError("Job metadata changed; refresh the index")
        if job.index_error and status not in {"rejected", "closed"}:
            raise WorkflowError("Resolve index errors before advancing this job")
        if status == "applied" and application.status == "applied":
            if not confirmed or not eligibility_reviewed:
                raise WorkflowError("This action requires explicit user confirmation")
            event = session.scalar(
                select(ApplicationEvent)
                .where(
                    ApplicationEvent.job_id == identifier,
                    ApplicationEvent.event_type == "user_reported_submission",
                )
                .order_by(ApplicationEvent.id.desc())
                .limit(1)
            )
            if event is None or event.details is None:
                raise WorkflowError("Submission event missing; reconcile manually")
            try:
                details = SubmissionDetails.model_validate_json(event.details)
            except ValidationError as exc:
                raise WorkflowError(
                    "Legacy submission event needs manual reconciliation"
                ) from exc
            if (
                details.confirmation != confirmation
                or details.manifest_sha256 != approved_manifest_sha256
                or details.qa_sha256 != approved_qa_sha256
                or (
                    legacy_activity_sha256 is not None
                    and details.legacy_activity_sha256 != legacy_activity_sha256
                )
            ):
                raise WorkflowError("Submission details conflict with recorded event")
            return event.id
        if status not in _NEXT.get(application.status, set()):
            raise WorkflowError(f"Cannot move from {application.status} to {status}")
        if job.duplicate_status == "archived" and status not in {"closed", "rejected"}:
            raise WorkflowError("Archived duplicate cannot advance")
        if status in {"shortlisted", "approved", "applied"} and not confirmed:
            raise WorkflowError("This transition requires explicit user confirmation")
        review_details: str | None = None
        if status in {"shortlisted", "approved", "applied"}:
            events = list(
                session.scalars(
                    select(ApplicationEvent).where(
                        ApplicationEvent.job_id == identifier
                    )
                )
            )
            eligibility = evaluate_eligibility(
                JobCandidate(
                    job=stored.metadata.job, facts=reviewed_facts(job, events)
                ),
                load_filter_config(DEFAULT_FILTER_CONFIG),
                now=datetime.now(timezone.utc),
            )
            if eligibility.status == "rejected":
                raise WorkflowError(
                    "Job fails eligibility filters: "
                    + "; ".join(reason.explanation for reason in eligibility.reasons)
                )
            if not eligibility_reviewed:
                raise WorkflowError(
                    "Review unknown eligibility and vacancy facts before advancing"
                )
            vacancy_review_id = _require_open_vacancy(session, job)
            fact_reasons: tuple[tuple[str, FactName], ...] = (
                ("experience_unknown", "minimum_experience_years"),
                ("employment_type_unknown", "employment_type"),
                ("work_mode_unknown", "work_mode"),
                ("employer_unknown", "employer_verified"),
                ("url_unknown", "url_valid"),
            )
            for code, field in fact_reasons:
                if any(reason.code == code for reason in eligibility.reasons):
                    proof = eligibility.facts.provenance.get(field)
                    if proof is None or not proof.reviewed:
                        raise WorkflowError(f"Record an individual review for {field}")
            if eligibility_reviewed:
                review_details = (
                    f"Eligibility review: {eligibility.status}; "
                    f"vacancy listing state: {job.vacancy_state}; "
                    f"open vacancy review event: {vacancy_review_id}; "
                    + "; ".join(reason.explanation for reason in eligibility.reasons)
                    + "; fact evidence: "
                    + ", ".join(
                        f"{field}={proof.state} (events: "
                        + ",".join(str(event_id) for event_id in proof.event_ids)
                        + ")"
                        for field, proof in eligibility.facts.provenance.items()
                    )
                )
        if status == "analyzed":
            load_current_analysis(store, identifier)
        if status == "shortlisted":
            try:
                match = load_current_match(store, identifier, repository.load())
            except MatchError as exc:
                raise WorkflowError(str(exc)) from exc
            if match.hard_failures:
                raise WorkflowError("Hard eligibility failures require resolution")
        if status in {"documents_ready", "approved", "applied"}:
            manifest, digest = current_manifest(store, identifier)
            if manifest.resume.status == "source_only":
                raise WorkflowError("A validated resume PDF is required")
            if status in {"approved", "applied"}:
                required = (
                    cover_letter_required
                    if status == "approved"
                    else application.approved_cover_letter_required
                )
                if required is None:
                    raise WorkflowError("Confirm whether a cover letter is required")
                if (
                    manifest.resume.status != "ready"
                    or (manifest.cover_letter.status not in {"ready", "source_only"})
                    or (required and manifest.cover_letter.status != "ready")
                ):
                    raise WorkflowError("Review and approve generated PDFs first")
                if approved_manifest_sha256 != digest:
                    raise WorkflowError("Review the current document manifest first")
                require_current_qa(
                    store,
                    identifier,
                    repository,
                    approved_report_sha256=approved_qa_sha256,
                    require_cover_pdf=required,
                )
                if (
                    status == "applied"
                    and application.approved_manifest_sha256 != digest
                ):
                    raise WorkflowError("Application approval is stale")
        now = _now()
        values: dict[str, str | bool | None] = {"status": status, "updated_at": now}
        if status == "documents_ready":
            values["approved_manifest_sha256"] = None
            values["approved_cover_letter_required"] = None
        elif status == "approved":
            values["approved_manifest_sha256"] = digest
            values["approved_cover_letter_required"] = cover_letter_required
        changed = session.execute(
            update(ApplicationRecord)
            .where(
                ApplicationRecord.job_id == identifier,
                ApplicationRecord.status == application.status,
                ApplicationRecord.updated_at == application.updated_at,
            )
            .values(**values)
            .returning(ApplicationRecord.job_id)
            .execution_options(synchronize_session=False)
        ).scalar_one_or_none()
        if changed is None:
            raise WorkflowError("Application changed concurrently; review it again")
        if status == "approved":
            session.add(
                ApprovalHistory(
                    job_id=identifier,
                    occurred_at=now,
                    manifest_sha256=digest,
                    action="application_approved",
                )
            )
        details_text = review_details
        if status == "applied":
            details_text = SubmissionDetails(
                confirmation=confirmation,
                manifest_sha256=digest,
                qa_sha256=approved_qa_sha256,
                eligibility_evidence=review_details,
                legacy_activity_sha256=legacy_activity_sha256,
            ).model_dump_json()
        event = ApplicationEvent(
            job_id=identifier,
            occurred_at=now,
            event_type="user_reported_submission" if status == "applied" else "status",
            status=status,
            details=details_text,
        )
        session.add(event)
        session.flush()
        return event.id


def record_interview(
    factory: sessionmaker[Session],
    identifier: str,
    *,
    scheduled_at: datetime,
    notes: str = "",
) -> None:
    if scheduled_at.tzinfo is None or scheduled_at.utcoffset() is None:
        raise ValueError("Interview time must include a timezone")
    with factory.begin() as session:
        application = session.get(ApplicationRecord, identifier)
        if application is None or application.status not in {"applied", "interview"}:
            raise WorkflowError("An interview requires a reported application")
        timestamp = _now()
        changed = session.execute(
            update(ApplicationRecord)
            .where(
                ApplicationRecord.job_id == identifier,
                ApplicationRecord.status == application.status,
                ApplicationRecord.updated_at == application.updated_at,
            )
            .values(status="interview", updated_at=timestamp)
            .returning(ApplicationRecord.job_id)
            .execution_options(synchronize_session=False)
        ).scalar_one_or_none()
        if changed is None:
            raise WorkflowError("Application changed concurrently; review it again")
        session.add(
            InterviewRecord(
                job_id=identifier,
                scheduled_at=scheduled_at.astimezone(timezone.utc).isoformat(),
                notes=notes,
            )
        )
        session.add(
            ApplicationEvent(
                job_id=identifier,
                occurred_at=timestamp,
                event_type="interview",
                status="interview",
                details=None,
            )
        )
