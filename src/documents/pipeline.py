import hashlib
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from src.documents.cover_letter import (
    CoverLetterError,
    CoverSelection,
    render_cover_letter,
)
from src.documents.pdf_compiler import CompilationError, CompilationResult, compile_pdf
from src.documents.pdf_quality import PDFQuality, PDFValidationError, inspect_pdf
from src.documents.quality_assurance import require_current_qa
from src.documents.resume_tailoring import (
    ChangeSummary,
    TailoringError,
    check_tailored_compilation,
)
from src.extraction.job_descriptions import Digest, JobDescriptionStore, JobStorageError
from src.intelligence.jd_analyzer import AnalysisError, load_current_analysis
from src.intelligence.jd_models import SavedAnalysis
from src.intelligence.matching import MatchError, load_current_match
from src.profile.models import CandidateProfile
from src.profile.repository import ProfileRepository
from src.utils.versioned_files import write_versioned

logger = logging.getLogger(__name__)
_MAX_DOCUMENT_PAGES = 1


class DocumentPipelineError(Exception):
    """Documents or their prerequisites cannot be generated or verified."""


class DocumentRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["source_only", "needs_review", "ready"]
    tex_sha256: Digest
    pdf_sha256: Digest | None
    text_sha256: Digest | None
    quality: PDFQuality | None

    @model_validator(mode="after")
    def check_status(self) -> "DocumentRecord":
        complete = all((self.pdf_sha256, self.text_sha256, self.quality))
        if self.status == "source_only":
            if any((self.pdf_sha256, self.text_sha256, self.quality)):
                raise ValueError("Source-only documents cannot claim PDF validation")
        elif not complete:
            raise ValueError("Reviewed documents require a validated PDF and text")
        return self


class DocumentManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    stable_job_id: Digest
    profile_path: str
    profile_sha256: Digest
    job_analysis_sha256: Digest
    match_analysis_sha256: Digest
    resume_source_sha256: Digest
    selection: CoverSelection
    resume_max_pages: int | None
    cover_max_pages: int | None
    resume: DocumentRecord
    cover_letter: DocumentRecord


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _inputs(
    store: JobDescriptionStore, identifier: str, repository: ProfileRepository
) -> tuple[Path, CandidateProfile, SavedAnalysis, bytes, bytes, bytes]:
    stored = store.load(identifier)
    directory = stored.directory
    saved = load_current_analysis(store, identifier)
    profile = repository.load()
    match_path = directory / "match_analysis.json"
    try:
        load_current_match(store, identifier, profile)
    except MatchError as exc:
        raise DocumentPipelineError(str(exc)) from exc
    source = directory / "tailored_resume.tex"
    check_tailored_compilation(source)
    summary = ChangeSummary.model_validate_json(
        (directory / "resume_change_summary.json").read_bytes()
    )
    profile_bytes = repository.path.read_bytes()
    if Path(
        summary.profile_path
    ).resolve() != repository.path.resolve() or summary.profile_sha256 != _sha(
        profile_bytes
    ):
        raise DocumentPipelineError("Resume and cover letter must use the same profile")
    return (
        directory,
        profile,
        saved,
        source.read_bytes(),
        (directory / "job_analysis.json").read_bytes(),
        match_path.read_bytes(),
    )


def _resume_expected(profile: CandidateProfile) -> tuple[str, ...]:
    expected: list[str] = []
    name = profile.personal.full_name
    if name is not None and name.verified:
        expected.append(name.value)
    for fact in profile.employment_history:
        if fact.verified:
            job = fact.value
            expected.extend(
                item
                for item in (
                    job.employer,
                    job.job_title,
                    job.start_month,
                    job.end_month,
                )
                if item
            )
            expected.extend(job.responsibilities)
    for group in (
        profile.technical_skills,
        profile.automation_frameworks,
        profile.programming_languages,
    ):
        expected.extend(item.value for item in group if item.verified)
    for education in profile.education:
        if education.verified:
            expected.append(education.value.qualification)
    for achievement in profile.achievements:
        if achievement.verified:
            expected.append(achievement.value.description)
            if achievement.value.metric:
                expected.append(achievement.value.metric)
    if not expected:
        raise DocumentPipelineError("Resume requires verified profile content")
    return tuple(expected)


def _compile(source: Path, destination: Path, *, retries: int) -> CompilationResult:
    for attempt in range(retries + 1):
        try:
            return compile_pdf(source, destination)
        except CompilationError as exc:
            if (
                not isinstance(exc.__cause__, subprocess.TimeoutExpired)
                or attempt == retries
            ):
                logger.error("Document compilation failed")
                raise
            logger.warning("Document compilation timed out; retrying")
    raise AssertionError("Unreachable compilation retry state")


def _record(tex: bytes, pdf: bytes, text: str, quality: PDFQuality) -> DocumentRecord:
    return DocumentRecord(
        status="needs_review",
        tex_sha256=_sha(tex),
        pdf_sha256=_sha(pdf),
        text_sha256=_sha(text.encode("utf-8")),
        quality=quality,
    )


def generate_documents(
    store: JobDescriptionStore,
    identifier: str,
    repository: ProfileRepository,
    selection: CoverSelection,
    *,
    compile_cover: bool = True,
    resume_max_pages: int = _MAX_DOCUMENT_PAGES,
    cover_max_pages: int = _MAX_DOCUMENT_PAGES,
    compilation_retries: int = 1,
) -> DocumentManifest:
    if type(compile_cover) is not bool:
        raise ValueError("compile_cover must be a boolean")
    if type(compilation_retries) is not int or not 0 <= compilation_retries <= 2:
        raise ValueError("Compilation retries must be between zero and two")
    for limit in (resume_max_pages, cover_max_pages):
        if type(limit) is not int or limit != _MAX_DOCUMENT_PAGES:
            raise ValueError("Resume and cover letter must each have a one-page limit")
    try:
        directory, profile, saved, resume, analysis, match = _inputs(
            store, identifier, repository
        )
        job = store.load(identifier).metadata.job
        cover_text, cover_expected = render_cover_letter(
            profile,
            saved.analysis,
            title=job.title,
            company=job.company,
            selection=selection,
        )
        cover = cover_text.encode("utf-8")
        resume_expected = _resume_expected(profile)
    except (
        AnalysisError,
        CoverLetterError,
        DocumentPipelineError,
        JobStorageError,
        OSError,
        TailoringError,
        ValidationError,
    ):
        logger.error("Application document prerequisites failed")
        raise
    destination = directory / "documents"
    destination.mkdir(exist_ok=True)
    names = (
        "tailored_resume.tex",
        "tailored_resume.pdf",
        "tailored_resume.txt",
        "cover_letter.tex",
        "cover_letter.pdf",
        "cover_letter.txt",
        "document_manifest.json",
    )
    if any((destination / name).exists() for name in names):
        raise FileExistsError("Application document files already exist")

    try:
        with tempfile.TemporaryDirectory(prefix=".documents-", dir=destination) as tmp:
            stage = Path(tmp)
            resume_pdf = stage / "tailored_resume.pdf"
            resume_result = _compile(
                directory / "tailored_resume.tex",
                resume_pdf,
                retries=compilation_retries,
            )
            resume_quality, resume_text = inspect_pdf(
                resume_pdf,
                expected=resume_expected,
                diagnostics=resume_result.diagnostics,
                max_pages=resume_max_pages,
            )
            files = {
                "tailored_resume.tex": resume,
                "tailored_resume.pdf": resume_pdf.read_bytes(),
                "tailored_resume.txt": resume_text.encode("utf-8"),
                "cover_letter.tex": cover,
            }
            if compile_cover:
                cover_source = stage / "cover_letter.tex"
                cover_source.write_bytes(cover)
                cover_pdf = stage / "cover_letter.pdf"
                cover_result = _compile(
                    cover_source, cover_pdf, retries=compilation_retries
                )
                cover_quality, extracted = inspect_pdf(
                    cover_pdf,
                    expected=cover_expected,
                    diagnostics=cover_result.diagnostics,
                    max_pages=cover_max_pages,
                )
                files["cover_letter.pdf"] = cover_pdf.read_bytes()
                files["cover_letter.txt"] = extracted.encode("utf-8")
                cover_record = _record(
                    cover, files["cover_letter.pdf"], extracted, cover_quality
                )
            else:
                cover_record = DocumentRecord(
                    status="source_only",
                    tex_sha256=_sha(cover),
                    pdf_sha256=None,
                    text_sha256=None,
                    quality=None,
                )
            manifest = DocumentManifest(
                stable_job_id=identifier,
                profile_path=str(repository.path.resolve()),
                profile_sha256=_sha(repository.path.read_bytes()),
                job_analysis_sha256=_sha(analysis),
                match_analysis_sha256=_sha(match),
                resume_source_sha256=_sha(resume),
                selection=selection,
                resume_max_pages=resume_max_pages,
                cover_max_pages=cover_max_pages,
                resume=_record(
                    resume, files["tailored_resume.pdf"], resume_text, resume_quality
                ),
                cover_letter=cover_record,
            )
            files["document_manifest.json"] = (
                manifest.model_dump_json(indent=2) + "\n"
            ).encode("utf-8")
            created: list[Path] = []
            try:
                for name, data in files.items():
                    path = destination / name
                    write_versioned(
                        path, data, replace=False, history_directory="document_history"
                    )
                    created.append(path)
            except OSError:
                for path in created:
                    path.unlink()
                raise
    except (CompilationError, PDFValidationError, OSError):
        logger.error("Application document generation failed")
        raise
    logger.info("Application documents generated; review is required")
    return manifest


def load_document_manifest(
    store: JobDescriptionStore, identifier: str
) -> DocumentManifest:
    directory = store.load(identifier).directory
    documents = directory / "documents"
    manifest = DocumentManifest.model_validate_json(
        (documents / "document_manifest.json").read_bytes()
    )
    if manifest.stable_job_id != identifier:
        raise DocumentPipelineError("Document manifest belongs to another job")
    repository = ProfileRepository(Path(manifest.profile_path))
    _, profile, saved, resume, analysis, match = _inputs(store, identifier, repository)
    if (
        manifest.profile_sha256 != _sha(repository.path.read_bytes())
        or manifest.resume_source_sha256 != _sha(resume)
        or manifest.job_analysis_sha256 != _sha(analysis)
        or manifest.match_analysis_sha256 != _sha(match)
    ):
        raise DocumentPipelineError(
            "Document inputs changed; regenerate and review them"
        )
    job = store.load(identifier).metadata.job
    cover_text, cover_expected = render_cover_letter(
        profile,
        saved.analysis,
        title=job.title,
        company=job.company,
        selection=manifest.selection,
    )
    for name, record, source, expected in (
        (
            "tailored_resume",
            manifest.resume,
            resume,
            _resume_expected(profile),
        ),
        (
            "cover_letter",
            manifest.cover_letter,
            cover_text.encode("utf-8"),
            cover_expected,
        ),
    ):
        if (
            documents / f"{name}.tex"
        ).read_bytes() != source or record.tex_sha256 != _sha(source):
            raise DocumentPipelineError("Document source has changed")
        if record.status == "source_only":
            continue
        pdf_path = documents / f"{name}.pdf"
        if record.pdf_sha256 != _sha(pdf_path.read_bytes()):
            raise DocumentPipelineError("Document PDF has changed")
        quality, text = inspect_pdf(
            pdf_path, expected=expected, max_pages=_MAX_DOCUMENT_PAGES
        )
        if (
            record.quality != quality
            or record.text_sha256 != _sha(text.encode("utf-8"))
            or (documents / f"{name}.txt").read_bytes() != text.encode("utf-8")
        ):
            raise DocumentPipelineError(
                "Document quality or extracted text has changed"
            )
    return manifest


def compile_cover_letter(
    store: JobDescriptionStore, identifier: str, *, compilation_retries: int = 1
) -> DocumentManifest:
    if type(compilation_retries) is not int or not 0 <= compilation_retries <= 2:
        raise ValueError("Compilation retries must be between zero and two")
    manifest = load_document_manifest(store, identifier)
    if manifest.cover_letter.status != "source_only":
        raise DocumentPipelineError("Cover-letter PDF already exists")
    directory = store.load(identifier).directory
    documents = directory / "documents"
    pdf_path = documents / "cover_letter.pdf"
    text_path = documents / "cover_letter.txt"
    if pdf_path.exists() or text_path.exists():
        raise FileExistsError("Cover-letter output already exists")
    repository = ProfileRepository(Path(manifest.profile_path))
    _, profile, saved, _, _, _ = _inputs(store, identifier, repository)
    job = store.load(identifier).metadata.job
    cover, expected = render_cover_letter(
        profile,
        saved.analysis,
        title=job.title,
        company=job.company,
        selection=manifest.selection,
    )
    try:
        with tempfile.TemporaryDirectory(prefix=".cover-", dir=documents) as tmp:
            staged_pdf = Path(tmp) / "cover_letter.pdf"
            compiled = _compile(
                documents / "cover_letter.tex", staged_pdf, retries=compilation_retries
            )
            quality, text = inspect_pdf(
                staged_pdf,
                expected=expected,
                diagnostics=compiled.diagnostics,
                max_pages=_MAX_DOCUMENT_PAGES,
            )
            pdf = staged_pdf.read_bytes()
            updated = manifest.model_copy(
                update={
                    "cover_letter": _record(cover.encode("utf-8"), pdf, text, quality)
                }
            )
            created: list[Path] = []
            try:
                for path, data in (
                    (pdf_path, pdf),
                    (text_path, text.encode("utf-8")),
                ):
                    write_versioned(
                        path, data, replace=False, history_directory="document_history"
                    )
                    created.append(path)
                write_versioned(
                    documents / "document_manifest.json",
                    (updated.model_dump_json(indent=2) + "\n").encode("utf-8"),
                    replace=True,
                    history_directory="document_history",
                )
            except OSError:
                for path in created:
                    path.unlink()
                raise
    except (CompilationError, PDFValidationError, OSError):
        logger.error("Cover-letter compilation or validation failed")
        raise
    logger.info("Cover-letter PDF generated; review is required")
    return updated


def approve_document(
    store: JobDescriptionStore,
    identifier: str,
    *,
    document: Literal["resume", "cover_letter"],
    approved_pdf_sha256: str,
    approved_qa_sha256: str = "",
    cover_letter_required: bool = True,
    confirmed: bool = False,
) -> DocumentManifest:
    manifest = load_document_manifest(store, identifier)
    if document not in ("resume", "cover_letter"):
        raise ValueError("Unknown document")
    record = getattr(manifest, document)
    if record.status == "source_only" or record.pdf_sha256 != approved_pdf_sha256:
        raise DocumentPipelineError("Review and approve the validated PDF first")
    if record.status == "ready":
        raise DocumentPipelineError("Document is already marked ready")
    require_current_qa(
        store,
        identifier,
        ProfileRepository(Path(manifest.profile_path)),
        approved_report_sha256=approved_qa_sha256,
        require_cover_pdf=cover_letter_required,
    )
    if confirmed is not True:
        raise DocumentPipelineError("An explicit full-document review is required")
    result = manifest.model_copy(
        update={document: record.model_copy(update={"status": "ready"})}
    )
    path = store.load(identifier).directory / "documents" / "document_manifest.json"
    write_versioned(
        path,
        (result.model_dump_json(indent=2) + "\n").encode("utf-8"),
        replace=True,
        history_directory="document_history",
    )
    logger.info("Document marked ready after review")
    return result
