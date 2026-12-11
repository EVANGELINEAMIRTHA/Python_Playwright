import hashlib
import hmac
import io
import os
from datetime import datetime, time, timezone
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pymupdf
import streamlit as st
from pydantic import TypeAdapter
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from src.application.greenhouse_form import GreenhouseFormError, fetch_application_form
from src.config.loader import load_environment, validate_configuration
from src.database.connection import create_database
from src.database.index import index_files, sha256
from src.database.models import (
    ApplicationEvent,
    ApplicationRecord,
    InterviewRecord,
    JobRecord,
)
from src.discovery.job_sources import IncompleteListing
from src.discovery.quarantine import list_quarantined, resolve_quarantined
from src.discovery.scheduler import load_schedule
from src.documents.cover_letter import CoverEvidence, CoverLetterError, CoverSelection
from src.documents.pdf_compiler import CompilationError
from src.documents.pdf_quality import PDFValidationError
from src.documents.pipeline import (
    DocumentManifest,
    DocumentPipelineError,
    generate_documents,
    load_document_manifest,
)
from src.documents.quality_assurance import (
    QAReport,
    QualityAssuranceError,
    attest_qa_review,
    report_digest,
    save_qa_report,
    validate_application_package,
)
from src.extraction.job_descriptions import (
    JobDescriptionStore,
    JobStorageError,
    stable_job_id,
)
from src.filtering.evidence import ReviewedFactName
from src.intelligence.jd_analyzer import (
    AnalysisError,
    analyze_job,
    load_current_analysis,
)
from src.intelligence.jd_models import JDAnalysis
from src.intelligence.matching import (
    MatchError,
    load_current_match,
    match_job,
)
from src.profile.repository import ProfileRepository
from src.tracking.reports import csv_report, discovery_scan_report
from src.tracking.workflow import (
    Status,
    VacancyDecision,
    WorkflowError,
    approve_pdf,
    current_manifest,
    job_eligibility,
    record_eligibility_review,
    record_interview,
    record_vacancy_review,
    transition,
)
from src.utils.metrics import configure_metrics_logging

st.set_page_config(page_title="CareerPilot AI", layout="wide")
st.title("CareerPilot AI")
st.caption("Local workflow. Nothing is submitted to an employer automatically.")

load_environment()
configure_metrics_logging()
dashboard_secret = os.environ.get("CAREERPILOT_DASHBOARD_SECRET", "")
if len(dashboard_secret) < 32:
    st.error(
        "Set CAREERPILOT_DASHBOARD_SECRET to a random secret of at least 32 characters."
    )
    st.stop()
secret_digest = hashlib.sha256(dashboard_secret.encode("utf-8")).hexdigest()
if st.session_state.get("dashboard_auth") != secret_digest:
    password = st.text_input("Dashboard secret", type="password")
    if st.button("Unlock dashboard"):
        if hmac.compare_digest(
            password.encode("utf-8"), dashboard_secret.encode("utf-8")
        ):
            st.session_state["dashboard_auth"] = secret_digest
            st.rerun()
        else:
            st.error("Incorrect dashboard secret.")
    st.stop()

message = st.session_state.pop("careerpilot_success", None)
if isinstance(message, str):
    st.success(message)

try:
    validate_configuration()
except ValueError as exc:
    st.error(f"Cannot start dashboard: {exc}")
    st.stop()

workspace = st.sidebar.radio("Workspace", ["Indexed workflow", "Excel job tracker"])
if workspace == "Excel job tracker":
    from dashboard.excel_tracker import render

    render()
    st.stop()


@st.cache_resource
def database_factory():
    return create_database()


try:
    factory = database_factory()
except SQLAlchemyError as exc:
    st.error(f"Cannot open tracking database; restore access and retry: {exc}")
    st.stop()
store = JobDescriptionStore()
repository = ProfileRepository()
errors = (
    AnalysisError,
    CompilationError,
    CoverLetterError,
    DocumentPipelineError,
    FileNotFoundError,
    GreenhouseFormError,
    JobStorageError,
    MatchError,
    PDFValidationError,
    QualityAssuranceError,
    SQLAlchemyError,
    WorkflowError,
    ZoneInfoNotFoundError,
    ValueError,
    OSError,
)

if st.button("Refresh file index"):
    try:
        st.success(f"Indexed {index_files(factory, store, repository)} jobs.")
    except errors as exc:
        st.error(f"Index failed; existing database state was preserved: {exc}")

try:
    with factory() as session:
        rows = session.execute(
            select(JobRecord, ApplicationRecord)
            .join(ApplicationRecord, ApplicationRecord.job_id == JobRecord.id)
            .order_by(JobRecord.discovered_at.desc())
        ).all()
        interviews = list(
            session.scalars(
                select(InterviewRecord).order_by(InterviewRecord.scheduled_at)
            )
        )
except SQLAlchemyError as exc:
    st.error(f"Cannot load tracking database; restore access and retry: {exc}")
    st.stop()

st.subheader("Overview")
columns = st.columns(3)
columns[0].metric("Indexed jobs", len(rows))
columns[1].metric(
    "Newly discovered", sum(app.status == "discovered" for _, app in rows)
)
columns[2].metric("Interviews", len(interviews))
st.subheader("Job search and newly discovered jobs")
query = st.text_input("Search company, title or location").casefold()
status = st.selectbox(
    "Status filter",
    ["all"]
    + [
        "discovered",
        "analyzed",
        "shortlisted",
        "documents_ready",
        "approved",
        "applied",
        "interview",
        "rejected",
        "closed",
    ],
)
filtered = [
    (job, application)
    for job, application in rows
    if (status == "all" or application.status == status)
    and query in " ".join((job.company, job.title, job.location or "")).casefold()
]
if filtered:
    st.dataframe(
        [
            {
                "Company": job.company,
                "Job": job.title,
                "Location": job.location,
                "Status": application.status,
                "Duplicate": job.duplicate_status,
                "Listing state": job.vacancy_state,
                "Files available": job.file_available,
                "Index error": job.index_error,
            }
            for job, application in filtered
        ],
        hide_index=True,
        alt="Indexed jobs matching the search and status filter",
    )
elif rows:
    st.info("No jobs match the current search and status filter.")
else:
    st.info("No jobs indexed yet. Configure a reviewed source and refresh the index.")

with st.expander("Incomplete listings requiring review"):
    pending_listings: list[IncompleteListing] | None
    try:
        pending_listings = [
            IncompleteListing.model_validate(item["listing"])
            for item in list_quarantined(factory)
            if item["status"] == "pending"
        ]
    except (ValueError, SQLAlchemyError) as exc:
        st.error(f"Cannot load incomplete listings: {exc}")
        pending_listings = None
    if pending_listings == []:
        st.info("No incomplete listings are awaiting review.")
    elif pending_listings:
        candidates = {
            f"{item.title} ({item.source}: {item.source_instance}: "
            f"{item.source_job_id})": item
            for item in pending_listings
        }
        selected = candidates[st.selectbox("Incomplete listing", list(candidates))]
        quarantine_id = stable_job_id(selected)
        st.caption(
            "Source metadata is preserved. Completing these fields does not verify "
            "the employer, URL or vacancy; review them separately."
        )
        st.write(f"Source: {selected.source_url}")
        if selected.description_source:
            st.text(selected.description_source)
        if selected.company is None:
            reviewed_company = st.text_input(
                "Reviewed employer", key=f"quarantine-company-{quarantine_id}"
            )
        else:
            reviewed_company = selected.company
            st.write(f"Recorded employer: {reviewed_company}")
        if selected.job_url is None:
            reviewed_url = st.text_input(
                "Reviewed job URL", key=f"quarantine-url-{quarantine_id}"
            )
        else:
            reviewed_url = selected.job_url
            st.write(f"Recorded job URL: {reviewed_url}")
        resolution_evidence = st.text_area(
            "Resolution evidence",
            max_chars=2000,
            key=f"quarantine-evidence-{quarantine_id}",
        )
        resolution_digest = hashlib.sha256(
            repr(
                (
                    selected.model_dump_json(),
                    reviewed_company,
                    reviewed_url,
                    resolution_evidence,
                )
            ).encode()
        ).hexdigest()
        resolution_confirmed = st.checkbox(
            "I reviewed this listing",
            key=f"quarantine-confirm-{quarantine_id}-{resolution_digest}",
        )
        if st.button(
            "Resolve incomplete listing", key=f"quarantine-resolve-{quarantine_id}"
        ):
            try:
                resolve_quarantined(
                    factory,
                    store,
                    repository,
                    quarantine_id,
                    company=reviewed_company,
                    job_url=reviewed_url,
                    evidence=resolution_evidence,
                    confirmed=resolution_confirmed,
                )
                st.session_state["careerpilot_success"] = "Incomplete listing resolved."
                st.rerun()
            except (ValueError, OSError, JobStorageError, SQLAlchemyError) as exc:
                st.error(f"Cannot resolve incomplete listing: {exc}")

if filtered:
    choices = {
        f"{job.company} — {job.title} ({job.id[:10]})": job.id for job, _ in filtered
    }
    identifier = choices[st.selectbox("Select a job", list(choices))]
    selected_job, application = next(
        (job, app) for job, app in filtered if job.id == identifier
    )
    if selected_job.duplicate_reason:
        st.warning(
            f"Duplicate {selected_job.duplicate_status}: "
            f"{selected_job.duplicate_reason}"
        )
    if selected_job.index_error:
        st.warning(f"Index error: {selected_job.index_error}")
    try:
        stored = store.load(identifier)
        eligibility = job_eligibility(store, identifier, factory=factory)
        st.write(f"Eligibility: {eligibility.status}")
        for reason in eligibility.reasons:
            st.write(f"{reason.disposition}: {reason.explanation}")
        for field, proof in eligibility.facts.provenance.items():
            st.caption(
                f"{field}: {proof.state}; source: {proof.source}; {proof.evidence}"
            )
        st.caption(
            f"Listing state: {selected_job.vacancy_state}; "
            f"last seen: {selected_job.last_seen_at or 'unknown'}. "
            "A listing on a board does not verify that a vacancy is open."
        )
        tabs = st.tabs(["Job description", "Match", "Documents", "Tracking"])
        with tabs[0]:
            st.write(stored.metadata.job.job_url)
            st.text(
                stored.latest_jd
                if stored.latest_jd is not None
                else "No description saved."
            )
            if stored.metadata.job.source == "greenhouse":
                st.subheader("Greenhouse application form review")
                st.caption(
                    "Read-only: retrieves the job-specific form, without sending "
                    "candidate data or submitting an application."
                )
                form_access = st.checkbox(
                    "I reviewed permission to fetch this application form",
                    key=(
                        f"greenhouse-form-access-{identifier}-"
                        f"{sha256(stored.directory / 'job_metadata.json')}"
                    ),
                )
                form_key = (
                    f"greenhouse-form-{identifier}-"
                    f"{sha256(stored.directory / 'job_metadata.json')}"
                )
                if st.button(
                    "Fetch Greenhouse application form", key=f"fetch-form-{identifier}"
                ):
                    st.session_state.pop(form_key, None)
                    try:
                        form = fetch_application_form(
                            store,
                            identifier,
                            load_schedule(),
                            access_confirmed=form_access,
                        )
                        st.session_state[form_key] = form.model_dump(mode="json")
                    except errors as exc:
                        st.error(f"Cannot fetch application form: {exc}")
                if form_key in st.session_state:
                    st.json(st.session_state[form_key])
            external_consent = st.checkbox(
                "I consent to sending this job description to OpenAI",
                key=(
                    f"consent-{identifier}-"
                    f"{sha256(stored.directory / 'job_metadata.json')}"
                ),
            )
            refresh_analysis = st.checkbox(
                "Explicitly refresh an existing analysis",
                key=f"refresh-analysis-{identifier}",
            )
            if st.button("Analyze or refresh job description"):
                try:
                    if not external_consent:
                        raise WorkflowError("External processing consent is required")
                    analyze_job(
                        store,
                        identifier,
                        refresh=refresh_analysis,
                    )
                    st.success(
                        "Analysis saved. Refresh the index after dependent files."
                    )
                except errors as exc:
                    st.error(f"Cannot analyze job: {exc}")
            if (stored.directory / "job_analysis.json").exists():
                try:
                    st.json(
                        load_current_analysis(store, identifier).analysis.model_dump(
                            mode="json"
                        )
                    )
                except errors as exc:
                    st.error(f"Cannot load job analysis: {exc}")
        with tabs[1]:
            match_path = stored.directory / "match_analysis.json"
            if st.button("Calculate or refresh match"):
                try:
                    match_job(
                        store,
                        identifier,
                        repository.load(),
                        refresh=match_path.exists(),
                    )
                    st.success("Match saved. Refresh the index.")
                except errors as exc:
                    st.error(f"Cannot calculate match: {exc}")
            if match_path.exists():
                try:
                    match = load_current_match(store, identifier, repository.load())
                    st.metric(
                        "Match score / possible",
                        f"{match.score} / {match.possible_score}",
                    )
                    st.write(match.recommendation, match.explanations)
                    st.json(match.model_dump(mode="json"))
                except errors as exc:
                    st.error(f"Cannot load match: {exc}")
            else:
                st.info("No match analysis saved.")
        with tabs[2]:
            manifest_path = stored.directory / "documents" / "document_manifest.json"
            if manifest_path.exists():
                reviewed_manifest: DocumentManifest | None
                try:
                    reviewed_manifest = load_document_manifest(store, identifier)
                except errors as exc:
                    st.error(f"Cannot load documents: {exc}")
                    reviewed_manifest = None
                qa_cover_required = st.checkbox(
                    "Cover-letter PDF is required for QA",
                    value=True,
                    key=f"qa-cover-{identifier}",
                )
                qa_key = f"qa-report-{identifier}-{qa_cover_required}"
                pass_key = f"qa-pass-{identifier}-{qa_cover_required}"
                if st.button("Run independent package QA", key=f"run-qa-{identifier}"):
                    try:
                        new_report = validate_application_package(
                            store,
                            identifier,
                            repository,
                            require_cover_pdf=qa_cover_required,
                        )
                        st.session_state[qa_key] = new_report
                        st.session_state.pop(pass_key, None)
                    except errors as exc:
                        st.error(f"Cannot run package QA: {exc}")
                report = st.session_state.get(qa_key)
                if isinstance(report, QAReport):
                    st.write(f"Independent QA: {report.status}")
                    st.json(report.model_dump(mode="json"))
                    report_hash = report_digest(report)
                    pending = [
                        check
                        for check in report.checks
                        if check.status == "NEEDS_REVIEW" and not check.reviewed
                    ]
                    reviews = [
                        st.checkbox(
                            f"Reviewed QA finding: {check.code}",
                            key=f"qa-review-{identifier}-{report_hash}-{check.code}",
                            disabled=not check.reviewable,
                        )
                        for check in pending
                    ]
                    if pending and st.button(
                        "Attest QA review", key=f"attest-qa-{identifier}"
                    ):
                        try:
                            if not all(reviews):
                                raise WorkflowError("Review every pending QA finding")
                            reviewed = attest_qa_review(
                                report,
                                store,
                                repository,
                                approved_report_sha256=report_hash,
                                reviewed_checks=tuple(check.code for check in pending),
                            )
                            if reviewed.status == "PASS":
                                save_qa_report(store, reviewed)
                                st.session_state[pass_key] = report_digest(reviewed)
                            st.session_state[qa_key] = reviewed
                            st.rerun()
                        except errors as exc:
                            st.error(f"Cannot attest package QA: {exc}")
                for kind, record in (
                    ()
                    if reviewed_manifest is None
                    else (
                        ("resume", reviewed_manifest.resume),
                        ("cover_letter", reviewed_manifest.cover_letter),
                    )
                ):
                    st.subheader(kind.replace("_", " ").title())
                    st.write(f"Document status: {record.status}")
                    if record.pdf_sha256 is not None:
                        filename = (
                            "tailored_resume.pdf"
                            if kind == "resume"
                            else "cover_letter.pdf"
                        )
                        try:
                            pdf = (manifest_path.parent / filename).read_bytes()
                            with pymupdf.open(stream=pdf, filetype="pdf") as document:
                                image = document[0].get_pixmap().tobytes("png")
                        except (OSError, RuntimeError, IndexError) as exc:
                            st.error(f"Cannot preview {kind} PDF: {exc}")
                            continue
                        st.image(image, alt=f"First page of the {kind} PDF")
                        st.download_button(
                            "Download PDF",
                            pdf,
                            file_name=filename,
                            key=f"download-{kind}",
                        )
                        if record.status == "needs_review":
                            document_label = kind.replace("_", " ")
                            confirmed = st.checkbox(
                                f"I reviewed the entire {document_label} PDF",
                                key=(
                                    f"confirm-{identifier}-{kind}-{record.pdf_sha256}-"
                                    f"{sha256(manifest_path)}"
                                ),
                            )
                            if st.button(
                                f"Approve {document_label} PDF", key=f"approve-{kind}"
                            ):
                                try:
                                    approve_pdf(
                                        factory,
                                        store,
                                        identifier,
                                        document="resume"
                                        if kind == "resume"
                                        else "cover_letter",
                                        approved_pdf_sha256=record.pdf_sha256,
                                        confirmed=confirmed,
                                        approved_qa_sha256=st.session_state.get(
                                            pass_key, ""
                                        ),
                                        cover_letter_required=qa_cover_required,
                                    )
                                    st.session_state["careerpilot_success"] = (
                                        "PDF approval recorded. Refresh the index."
                                    )
                                    st.rerun()
                                except errors as exc:
                                    st.error(
                                        f"Cannot approve {document_label} PDF: {exc}"
                                    )
                    else:
                        st.info("PDF not generated.")
            else:
                st.info("Documents have not been generated.")
                st.caption(
                    "Prepare and approve a tailored resume using the resume "
                    "tailoring workflow before generating PDFs."
                )
                document_jd: JDAnalysis | None
                if (
                    stored.directory / "job_analysis.json"
                ).exists() and repository.path.exists():
                    try:
                        document_jd = load_current_analysis(store, identifier).analysis
                        responsibilities = tuple(
                            duty
                            for item in repository.load().employment_history
                            if item.verified
                            for duty in item.value.responsibilities
                        )
                    except errors as exc:
                        st.error(f"Cannot prepare documents: {exc}")
                        document_jd = None
                else:
                    document_jd = None
                if document_jd is not None:
                    excerpts = (
                        (document_jd.mandatory_skills or ())
                        + (document_jd.preferred_skills or ())
                        + (document_jd.technical_requirements or ())
                        + (document_jd.responsibilities or ())
                        + (document_jd.key_evaluation_criteria or ())
                    )
                    if excerpts and responsibilities:
                        duty = st.selectbox(
                            "Verified experience for cover letter", responsibilities
                        )
                        excerpt = st.selectbox("Relevant job excerpt", excerpts)
                        compile_cover = st.checkbox(
                            "Compile cover letter PDF", value=True
                        )
                        if st.button("Generate application documents"):
                            try:
                                if duty is None or excerpt is None:
                                    raise WorkflowError("Select verified evidence")
                                selection = CoverSelection(
                                    evidence=(
                                        CoverEvidence(
                                            responsibility=duty, job_excerpt=excerpt
                                        ),
                                    )
                                )
                                generate_documents(
                                    store,
                                    identifier,
                                    repository,
                                    selection,
                                    compile_cover=compile_cover,
                                )
                                st.success(
                                    "Documents generated; review and refresh the index."
                                )
                            except errors as exc:
                                st.error(f"Cannot generate documents: {exc}")
        with tabs[3]:
            st.write(f"Current status: {application.status}")
            if application.status in {"applied", "interview"}:
                st.caption(
                    "Application activity is user-reported; employer submission "
                    "has not been independently confirmed."
                )
            st.subheader("Eligibility fact review")
            fact_field = st.selectbox(
                "Fact to review",
                [
                    "minimum_experience_years",
                    "employment_type",
                    "work_mode",
                    "employer_verified",
                    "url_valid",
                ],
                key=f"fact-field-{identifier}",
            )
            fact_state = st.selectbox(
                "Evidence state",
                ["unknown", "verified", "inferred", "rejected"],
                key=f"fact-state-{identifier}-{fact_field}",
            )
            fact_value: object = None
            if fact_state != "unknown":
                if fact_field == "minimum_experience_years":
                    fact_value = st.number_input(
                        "Minimum years", min_value=0.0, step=0.5
                    )
                elif fact_field == "work_mode":
                    fact_value = st.selectbox(
                        "Work mode", ["remote", "hybrid", "onsite"]
                    )
                elif fact_field in {"employer_verified", "url_valid"}:
                    fact_value = st.selectbox("Verified", [True, False])
                else:
                    fact_value = st.text_input("Employment type")
            fact_source = st.text_input(
                "Evidence source", key=f"fact-source-{identifier}"
            )
            fact_evidence = st.text_area(
                "Eligibility evidence or explanation",
                max_chars=2000,
                key=f"fact-evidence-{identifier}",
            )
            resolve_conflict = st.checkbox(
                "I explicitly resolve earlier conflicting sources",
                key=f"fact-resolve-{identifier}-{fact_field}",
            )
            fact_digest = hashlib.sha256(
                repr(
                    (
                        fact_field,
                        fact_state,
                        fact_value,
                        fact_source,
                        fact_evidence,
                        resolve_conflict,
                        selected_job.metadata_sha256,
                    )
                ).encode()
            ).hexdigest()
            fact_confirmed = st.checkbox(
                "I personally reviewed this eligibility fact",
                key=f"fact-confirmed-{identifier}-{fact_digest}",
            )
            if st.button(
                "Record eligibility fact review", key=f"fact-record-{identifier}"
            ):
                try:
                    record_eligibility_review(
                        factory,
                        store,
                        identifier,
                        field=TypeAdapter(ReviewedFactName).validate_python(fact_field),
                        state=TypeAdapter(
                            Literal["verified", "unknown", "inferred", "rejected"]
                        ).validate_python(fact_state),
                        value=fact_value,
                        source=fact_source,
                        evidence=fact_evidence,
                        confirmed=fact_confirmed,
                        resolve_conflict=resolve_conflict,
                    )
                    st.session_state["careerpilot_success"] = (
                        "Eligibility review recorded."
                    )
                    st.rerun()
                except errors as exc:
                    st.error(f"Cannot record eligibility review: {exc}")
            st.subheader("Vacancy review")
            st.caption(
                "Record your decision and supporting evidence. Only a current "
                "open decision permits shortlisting or application approval."
            )
            vacancy_key = (
                f"{identifier}-{selected_job.metadata_sha256}-"
                f"{selected_job.vacancy_state}-{selected_job.last_seen_at}"
            )
            vacancy_decision = st.selectbox(
                "Vacancy decision",
                ["Not reviewed", "open", "closed", "unknown"],
                key=f"vacancy-decision-{vacancy_key}",
            )
            vacancy_evidence = st.text_area(
                "Vacancy evidence or explanation",
                max_chars=2000,
                key=f"vacancy-evidence-{vacancy_key}",
            )
            vacancy_confirmed = st.checkbox(
                "I personally reviewed this vacancy",
                key=(
                    f"vacancy-confirmed-{vacancy_key}-{vacancy_decision}-"
                    f"{hashlib.sha256(vacancy_evidence.encode('utf-8')).hexdigest()}"
                ),
            )
            if st.button("Record vacancy review", key=f"vacancy-record-{vacancy_key}"):
                try:
                    if vacancy_decision == "Not reviewed":
                        raise WorkflowError("Choose a vacancy decision")
                    record_vacancy_review(
                        factory,
                        store,
                        identifier,
                        decision=TypeAdapter(VacancyDecision).validate_python(
                            vacancy_decision
                        ),
                        evidence=vacancy_evidence,
                        confirmed=vacancy_confirmed,
                    )
                    st.session_state["careerpilot_success"] = "Vacancy review recorded."
                    st.rerun()
                except errors as exc:
                    st.error(f"Cannot record vacancy review: {exc}")
            target = st.selectbox(
                "Change status",
                [
                    "analyzed",
                    "shortlisted",
                    "documents_ready",
                    "approved",
                    "applied",
                    "rejected",
                    "closed",
                ],
            )
            digest = None
            if target in {"approved", "applied"}:
                try:
                    _, digest = current_manifest(store, identifier)
                    st.caption(f"Reviewed manifest: {digest}")
                except errors as exc:
                    st.error(f"Cannot load current document manifest: {exc}")
            confirmed = st.checkbox(
                "I explicitly confirm this action",
                key=f"confirm-{identifier}-{application.status}-{target}-{digest}",
            )
            eligibility_digest = hashlib.sha256(
                eligibility.model_dump_json().encode()
            ).hexdigest()
            eligibility_reviewed = st.checkbox(
                "I reviewed the eligibility reasons and vacancy status",
                key=(
                    f"eligibility-{identifier}-{application.status}-{target}-"
                    f"{eligibility_digest}-{selected_job.vacancy_state}-"
                    f"{selected_job.last_seen_at}"
                ),
            )
            cover_required: bool | None = None
            if target == "approved":
                cover_choice = st.selectbox(
                    "Does this employer require a cover-letter PDF?",
                    ["Not reviewed", "Required", "Not required"],
                    key=f"cover-required-{identifier}-{application.status}-{digest}",
                )
                if cover_choice != "Not reviewed":
                    cover_required = cover_choice == "Required"
            confirmation = st.text_input("Manual submission confirmation (optional)")
            if st.button("Record status"):
                try:
                    qa_required = (
                        cover_required
                        if target == "approved"
                        else application.approved_cover_letter_required
                    )
                    qa_digest = st.session_state.get(
                        f"qa-pass-{identifier}-{qa_required}", ""
                    )
                    transition(
                        factory,
                        store,
                        repository,
                        identifier,
                        TypeAdapter(Status).validate_python(target),
                        confirmed=confirmed,
                        approved_manifest_sha256=digest,
                        approved_qa_sha256=qa_digest,
                        cover_letter_required=cover_required,
                        eligibility_reviewed=eligibility_reviewed,
                        confirmation=confirmation or None,
                    )
                    st.session_state["careerpilot_success"] = "Status recorded."
                    st.rerun()
                except errors as exc:
                    st.error(f"Cannot record status: {exc}")
            st.subheader("Interview tracking")
            interview_day = st.date_input("Interview date")
            interview_time = st.time_input("Interview time", value=time(9))
            timezone_name = st.text_input(
                "Interview timezone (IANA)", value="Asia/Kolkata"
            )
            notes = st.text_area("Interview notes")
            if st.button("Record interview"):
                try:
                    record_interview(
                        factory,
                        identifier,
                        scheduled_at=datetime.combine(
                            interview_day,
                            interview_time,
                            tzinfo=ZoneInfo(timezone_name),
                        ),
                        notes=notes,
                    )
                    st.session_state["careerpilot_success"] = "Interview recorded."
                    st.rerun()
                except errors as exc:
                    st.error(f"Cannot record interview: {exc}")
            with factory() as session:
                events = list(
                    session.scalars(
                        select(ApplicationEvent)
                        .where(ApplicationEvent.job_id == identifier)
                        .order_by(ApplicationEvent.id)
                    )
                )
            st.dataframe(
                [
                    {
                        "Time (UTC)": e.occurred_at,
                        "Event": e.event_type,
                        "Status": e.status,
                        "Details": e.details,
                    }
                    for e in events
                ],
                alt="Recorded events for the selected application",
            )
    except errors as exc:
        st.error(f"Cannot load or update this job: {exc}")

st.subheader("Interviews")
st.dataframe(
    [
        {"Job ID": item.job_id, "Time (UTC)": item.scheduled_at, "Notes": item.notes}
        for item in interviews
    ],
    hide_index=True,
    alt="Scheduled interviews",
)
st.subheader("Daily and weekly reports")
st.download_button(
    "Download discovery scan CSV",
    io.BytesIO(discovery_scan_report(factory).encode("utf-8-sig")),
    file_name="discovery-scans.csv",
    mime="text/csv",
)
report_date = st.date_input(
    "Report date (UTC)", value=datetime.now(timezone.utc).date()
)
for period in ("daily", "weekly"):
    data = csv_report(factory, day=report_date, period=period)
    st.download_button(
        f"Download {period} CSV",
        io.BytesIO(data.encode("utf-8-sig")),
        file_name=f"{period}-{report_date}.csv",
        mime="text/csv",
    )
st.subheader("Settings")
try:
    st.json(load_schedule().model_dump(mode="json"))
    st.caption("Edit config/discovery.yaml locally to change scheduling.")
except errors as exc:
    st.error(f"Invalid discovery settings: {exc}")
