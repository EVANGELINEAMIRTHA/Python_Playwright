import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, model_validator

from src.documents.pdf_quality import PDFValidationError, inspect_pdf
from src.extraction.job_descriptions import Digest, JobDescriptionStore
from src.intelligence.jd_analyzer import load_current_analysis
from src.intelligence.jd_models import JDAnalysis
from src.profile.models import CandidateProfile
from src.profile.repository import ProfileRepository
from src.utils.versioned_files import write_versioned

Status = Literal["PASS", "NEEDS_REVIEW", "FAIL"]
_DOCUMENTS = (
    "tailored_resume.tex",
    "tailored_resume.pdf",
    "cover_letter.tex",
    "cover_letter.pdf",
)
_CHECKS = {
    "filenames",
    "pdf_generation",
    "blank_pages",
    "ats_readable",
    "overflow",
    "company",
    "job_title",
    "contact_details",
    "employment_dates",
    "education",
    "skills",
    "metrics",
    "projects",
    "jd_keywords",
    "sections",
    "source_consistency",
}
_HEADINGS = {
    "experience": {
        "experience",
        "work experience",
        "professional experience",
        "employment history",
    },
    "education": {"education", "academic background"},
    "skills": {"skills", "technical skills", "technical expertise"},
    "projects": {"projects", "project experience", "selected projects"},
    "achievements": {"achievements", "selected achievements"},
    "summary": {"summary", "professional summary", "profile"},
    "certifications": {"certifications", "licenses and certifications"},
    "publications": {"publications", "selected publications"},
    "other": {"interests", "volunteer experience", "languages"},
}
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w.-]+\.[a-z]{2,}(?![\w.-])", re.I)
_PHONE = re.compile(r"(?<![\w+])\+?\d[\d ().-]{5,}\d(?![\w])")
_MONTH = re.compile(r"(?<!\d)\d{4}-(?:0[1-9]|1[0-2])(?!\d)")
_METRIC = re.compile(
    r"(?<![\w.+-])(?:[$\u00a3\u20ac\u20b9]\s*|(?:USD|INR|EUR|GBP)\s*)?"
    r"[-+]?\d+(?:[.,]\d+)*\s*(?:%|percent\b|times\b|x\b|years?\b|hours?\b|"
    r"users?\b|customers?\b|deployments?\b|ms\b|seconds?\b|minutes?\b|"
    r"USD\b|INR\b|EUR\b|GBP\b|dollars?\b)"
    r"|(?<![\w.+-])(?:[$\u00a3\u20ac\u20b9]|USD|INR|EUR|GBP)\s*"
    r"[-+]?\d+(?:[.,]\d+)*",
    re.I,
)
_DEGREE = re.compile(
    r"\b(?:ph\.?d\.?|doctorate|mba|b\.?sc\.?|m\.?sc\.?|bachelor(?:'s)?|"
    r"master(?:'s)?)\b(?!-only\b)",
    re.I,
)


class QualityAssuranceError(Exception):
    """The QA report or its evidence cannot be validated."""


class QACheck(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    status: Status
    details: tuple[str, ...]
    reviewable: bool = False
    reviewed: bool = False

    @model_validator(mode="after")
    def valid_review(self) -> "QACheck":
        if not self.details:
            raise ValueError("A QA check requires an explanation")
        if self.reviewed and (self.status != "NEEDS_REVIEW" or not self.reviewable):
            raise ValueError("Only reviewable findings can be marked reviewed")
        return self


class QAReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    stable_job_id: Digest
    checked_at: AwareDatetime
    cover_pdf_required: bool
    input_hashes: dict[str, Digest | None]
    checks: tuple[QACheck, ...]
    status: Status

    @model_validator(mode="after")
    def valid_status(self) -> "QAReport":
        codes = {item.code for item in self.checks}
        if len(codes) != len(self.checks) or codes != _CHECKS:
            raise ValueError("QA report must contain every check exactly once")
        if set(self.input_hashes) != {
            "profile",
            "job_metadata",
            "job_analysis",
            *_DOCUMENTS,
        }:
            raise ValueError("QA report must identify all inputs")
        if any(
            self.input_hashes[name] is None
            for name in ("profile", "job_metadata", "job_analysis")
        ):
            raise ValueError("QA report requires verified input files")
        if self.status != _overall(self.checks):
            raise ValueError("Report status does not match its findings")
        return self


def _overall(checks: tuple[QACheck, ...]) -> Status:
    if any(item.status == "FAIL" for item in checks):
        return "FAIL"
    if any(item.status == "NEEDS_REVIEW" and not item.reviewed for item in checks):
        return "NEEDS_REVIEW"
    return "PASS"


def _check(
    code: str, status: Status, *details: str, reviewable: bool = False
) -> QACheck:
    return QACheck(code=code, status=status, details=details, reviewable=reviewable)


def _normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _contains(text: str, value: str) -> bool:
    wanted = _normalize(value)
    if not wanted:
        return False
    return bool(re.search(r"(?<!\w)" + re.escape(wanted) + r"(?!\w)", _normalize(text)))


def _digest(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def _hashes(directory: Path, repository: ProfileRepository) -> dict[str, str | None]:
    result = {
        "profile": _digest(repository.path),
        "job_metadata": _digest(directory / "job_metadata.json"),
        "job_analysis": _digest(directory / "job_analysis.json"),
    }
    result.update(
        {name: _digest(directory / "documents" / name) for name in _DOCUMENTS}
    )
    return result


def _sections(text: str) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        line = line.strip()
        heading = _normalize(line).rstrip(":")
        found = next(
            (name for name, labels in _HEADINGS.items() if heading in labels), None
        )
        if found is not None:
            current = found
            result.setdefault(found, [])
        elif current is not None and line:
            result[current].append(line)
    return result


def _verified_skills(profile: CandidateProfile) -> set[str]:
    return {
        _normalize(item.value)
        for group in (
            profile.technical_skills,
            profile.automation_frameworks,
            profile.programming_languages,
        )
        for item in group
        if item.verified
    }


def _skills_check(sections: dict[str, list[str]], profile: CandidateProfile) -> QACheck:
    if "skills" not in sections:
        return _check(
            "skills",
            "NEEDS_REVIEW",
            "No recognizable skills section; review claims elsewhere and the omission.",
            reviewable=True,
        )
    skills = _verified_skills(profile)
    found: list[str] = []
    for line in sections["skills"]:
        line = re.sub(r"^[^:]{1,40}:\s*", "", line)
        found.extend(
            item.strip(" \t\u2022-") for item in re.split(r"[,;|\u2022]", line)
        )
    unsupported = [item for item in found if item and _normalize(item) not in skills]
    if unsupported:
        return _check(
            "skills",
            "FAIL",
            "Skills not in verified profile: " + ", ".join(unsupported),
        )
    if not found or not any(found):
        return _check("skills", "NEEDS_REVIEW", "Skills section is empty.")
    return _check(
        "skills",
        "NEEDS_REVIEW",
        "Listed skills match verified facts; check claims outside this section.",
        reviewable=True,
    )


def _contact_check(text: str, profile: CandidateProfile) -> QACheck:
    personal = profile.personal
    facts = [
        personal.full_name,
        personal.email,
        personal.phone,
        personal.location,
        personal.linkedin_url,
        *personal.other_contact,
    ]
    verified = [fact.value for fact in facts if fact is not None and fact.verified]
    allowed_emails = {
        _normalize(email) for value in verified for email in _EMAIL.findall(value)
    }
    found_emails = {_normalize(email) for email in _EMAIL.findall(text)}
    unexpected = found_emails - allowed_emails
    header: list[str] = []
    for line in text.splitlines():
        if any(_normalize(line).rstrip(":") in labels for labels in _HEADINGS.values()):
            break
        header.append(line)
    phones = [
        value
        for value in (personal.phone, *personal.other_contact)
        if value is not None and value.verified
    ]
    allowed_phones = {re.sub(r"\D", "", fact.value) for fact in phones}
    unexpected_phones = set()
    for line in header:
        for match in _PHONE.finditer(line):
            number = match.group()
            digits = re.sub(r"\D", "", number)
            looks_like_phone = (
                number.startswith("+")
                or number.count("-") >= 2
                or "(" in number
                or re.search(r"\b(?:phone|mobile|tel)\b", line, re.I) is not None
            )
            if len(digits) >= 7 and looks_like_phone and digits not in allowed_phones:
                unexpected_phones.add(number)
    missing = [value for value in verified if not _contains(text, value)]
    if unexpected or unexpected_phones or missing:
        details = []
        if unexpected:
            details.append(
                "Unverified email addresses: " + ", ".join(sorted(unexpected))
            )
        if unexpected_phones:
            details.append(
                "Unverified phone numbers: " + ", ".join(sorted(unexpected_phones))
            )
        if missing:
            details.append("Verified contact values not found: " + ", ".join(missing))
        return _check("contact_details", "FAIL", *details)
    if (
        personal.full_name is None
        or not personal.full_name.verified
        or not allowed_emails
    ):
        return _check(
            "contact_details",
            "NEEDS_REVIEW",
            "A verified name and email are required to check contacts.",
        )
    return _check(
        "contact_details",
        "NEEDS_REVIEW",
        "Verified contacts are present; inspect for other incorrect contact details.",
        reviewable=True,
    )


def _dates_check(text: str, profile: CandidateProfile) -> QACheck:
    jobs = [fact.value for fact in profile.employment_history if fact.verified]
    if not jobs:
        return _check(
            "employment_dates", "NEEDS_REVIEW", "No verified employment to compare."
        )
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for job in jobs:
        matches = [
            index for index, line in enumerate(lines) if _contains(line, job.employer)
        ]
        if len(matches) != 1:
            return _check(
                "employment_dates",
                "NEEDS_REVIEW",
                "Cannot uniquely locate each employment record.",
            )
        index = matches[0]
        context = [lines[index]]
        for line in lines[index + 1 : index + 3]:
            if any(
                _contains(line, other.employer) for other in jobs if other is not job
            ) or any(
                _normalize(line).rstrip(":") in labels for labels in _HEADINGS.values()
            ):
                break
            context.append(line)
        found = set(_MONTH.findall(" ".join(context)))
        expected = {value for value in (job.start_month, job.end_month) if value}
        if found != expected:
            return _check(
                "employment_dates",
                "FAIL",
                f"Employment dates for {job.employer} differ from verified dates.",
            )
        if job.start_month is None or job.end_month is None:
            return _check(
                "employment_dates",
                "NEEDS_REVIEW",
                "At least one employment date is unverified or missing.",
            )
    return _check(
        "employment_dates",
        "NEEDS_REVIEW",
        "Detected YYYY-MM dates match; review other formats and attribution.",
        reviewable=True,
    )


def _education_check(
    sections: dict[str, list[str]], profile: CandidateProfile
) -> QACheck:
    education = [item.value for item in profile.education if item.verified]
    if "education" not in sections:
        return _check(
            "education",
            "NEEDS_REVIEW",
            "No recognizable education section; review claims and omission.",
            reviewable=True,
        )
    if not education:
        return _check(
            "education", "NEEDS_REVIEW", "No verified education is available."
        )
    content = " ".join(sections["education"])
    known = " ".join(item.qualification for item in education)
    unsupported = [
        item.group()
        for item in _DEGREE.finditer(content)
        if not _contains(known, item.group())
    ]
    if unsupported:
        return _check(
            "education", "FAIL", "Unverified qualifications: " + ", ".join(unsupported)
        )
    matching = [item for item in education if _contains(content, item.qualification)]
    if not matching:
        return _check(
            "education",
            "FAIL",
            "No verified qualification appears in the education section.",
        )
    if not any(
        all(
            _contains(content, value)
            for value in (item.institution, item.field_of_study, item.completion_month)
            if value
        )
        for item in matching
    ):
        return _check(
            "education",
            "FAIL",
            "Verified details of the displayed qualification do not match.",
        )
    return _check(
        "education",
        "NEEDS_REVIEW",
        "A verified qualification and details appear; review other education claims.",
        reviewable=True,
    )


def _projects_check(
    sections: dict[str, list[str]], profile: CandidateProfile
) -> QACheck:
    if "projects" not in sections:
        return _check(
            "projects",
            "NEEDS_REVIEW",
            "No project section detected; inspect other sections for project claims.",
            reviewable=True,
        )
    names = [_normalize(item.value.name) for item in profile.projects if item.verified]
    for line in sections["projects"]:
        match = re.match(r"(?i)^project\s*:\s*(.+)$", line)
        if match:
            claimed = re.split(
                r"\s+(?:--|\u2013|\u2014)\s+|:\s*", match.group(1), maxsplit=1
            )[0]
            if _normalize(claimed) not in names:
                return _check(
                    "projects",
                    "FAIL",
                    "Project not found in verified profile: " + claimed,
                )
    return _check(
        "projects",
        "NEEDS_REVIEW",
        "Review project names, descriptions and claims outside the supported pattern.",
        reviewable=True,
    )


def _profile_text(profile: CandidateProfile) -> str:
    facts: list[str] = []
    for job in profile.employment_history:
        if job.verified:
            facts.extend(job.value.responsibilities)
    for achievement in profile.achievements:
        if achievement.verified:
            facts.append(achievement.value.description)
            if achievement.value.metric:
                facts.append(achievement.value.metric)
    for project in profile.projects:
        if project.verified:
            facts.extend(
                [
                    project.value.name,
                    project.value.description or "",
                    *project.value.contributions,
                ]
            )
    if profile.experience_years is not None and profile.experience_years.verified:
        facts.append(f"{profile.experience_years.value} years")
    return " ".join(facts)


def _metric_key(value: str) -> str:
    value = _normalize(value)
    value = re.sub(r"\s*percent\b", "%", value)
    return re.sub(r"\s*%\s*", "%", value)


def _metrics_check(
    resume: str, cover: str, profile: CandidateProfile, analysis: JDAnalysis
) -> QACheck:
    verified = {
        _metric_key(item.group()) for item in _METRIC.finditer(_profile_text(profile))
    }
    jd_text = json.dumps(analysis.model_dump(), ensure_ascii=False)
    jd_metrics = {_metric_key(item.group()) for item in _METRIC.finditer(jd_text)}
    unknown = {
        item.group()
        for text, allowed in ((resume, verified), (cover, verified | jd_metrics))
        for item in _METRIC.finditer(text)
        if _metric_key(item.group()) not in allowed
    }
    if unknown:
        return _check(
            "metrics",
            "FAIL",
            "Metrics not supported by source facts: " + ", ".join(sorted(unknown)),
        )
    return _check(
        "metrics",
        "NEEDS_REVIEW",
        "Numeric tokens occur in source facts; review attribution and formats.",
        reviewable=True,
    )


def _keywords_check(
    resume: str, profile: CandidateProfile, analysis: JDAnalysis
) -> QACheck:
    skills = _verified_skills(profile)
    requirements = (analysis.mandatory_skills or ()) + (analysis.preferred_skills or ())
    supported = [item for item in requirements if _normalize(item) in skills]
    present = [item for item in supported if _contains(resume, item)]
    if not requirements:
        return _check(
            "jd_keywords",
            "NEEDS_REVIEW",
            "No structured JD skill keywords are available.",
        )
    if not supported:
        return _check(
            "jd_keywords",
            "NEEDS_REVIEW",
            "No JD skills match verified profile skills exactly.",
        )
    if not present:
        return _check(
            "jd_keywords",
            "NEEDS_REVIEW",
            "No verified, relevant JD skills were found in the resume.",
            reviewable=True,
        )
    return _check(
        "jd_keywords", "PASS", "Verified JD keywords found: " + ", ".join(present)
    )


def validate_application_package(
    store: JobDescriptionStore,
    identifier: str,
    repository: ProfileRepository,
    *,
    require_cover_pdf: bool = True,
) -> QAReport:
    if type(require_cover_pdf) is not bool:
        raise ValueError("require_cover_pdf must be a boolean")
    stored = store.load(identifier)
    saved = load_current_analysis(store, identifier)
    profile = repository.load()
    directory = stored.directory
    documents = directory / "documents"
    input_hashes = _hashes(directory, repository)
    required = _DOCUMENTS if require_cover_pdf else _DOCUMENTS[:-1]
    missing = [name for name in required if input_hashes[name] is None]
    checks: list[QACheck] = [
        _check("filenames", "FAIL", "Missing required files: " + ", ".join(missing))
        if missing
        else _check("filenames", "PASS", "Required files use the expected names.")
    ]
    texts: dict[str, str] = {}
    pdf_errors: dict[str, str] = {}
    for name in ("tailored_resume.pdf", "cover_letter.pdf"):
        if input_hashes[name] is None:
            if name != "cover_letter.pdf" or require_cover_pdf:
                pdf_errors[name] = "PDF is missing."
            continue
        try:
            quality, texts[name] = inspect_pdf(documents / name, expected=())
            if quality.pages > 1:
                pdf_errors[name] = "PDF exceeds the one-page limit."
        except PDFValidationError as exc:
            pdf_errors[name] = str(exc)
    if pdf_errors:
        checks.append(
            _check(
                "pdf_generation",
                "FAIL",
                *(f"{name}: {error}" for name, error in pdf_errors.items()),
            )
        )
    elif "cover_letter.pdf" not in texts:
        checks.append(
            _check(
                "pdf_generation",
                "PASS",
                "Resume PDF is readable and has one page; "
                "cover-letter PDF is not required.",
            )
        )
    else:
        checks.append(
            _check(
                "pdf_generation", "PASS", "Both PDFs are readable and have one page."
            )
        )
    if not pdf_errors and texts:
        checks.append(
            _check("blank_pages", "PASS", "Inspected pages have extractable text.")
        )
        checks.append(
            _check(
                "ats_readable",
                "NEEDS_REVIEW",
                "Text is extractable; verify reading order and ATS compatibility.",
                reviewable=True,
            )
        )
        checks.append(
            _check(
                "overflow",
                "NEEDS_REVIEW",
                "No substantial overlap or out-of-page text detected; review layout "
                "and compilation diagnostics.",
                reviewable=True,
            )
        )
    else:
        checks.append(
            _check(
                "blank_pages",
                "FAIL"
                if any("without extractable" in error for error in pdf_errors.values())
                else "NEEDS_REVIEW",
                "Inspect PDFs with extraction errors.",
            )
        )
        checks.append(
            _check(
                "ats_readable",
                "NEEDS_REVIEW",
                "Readable text could not be verified in every required PDF.",
            )
        )
        checks.append(
            _check(
                "overflow",
                "FAIL"
                if any(
                    "overlap" in error or "outside the page" in error
                    for error in pdf_errors.values()
                )
                else "NEEDS_REVIEW",
                "Inspect PDFs with validation errors.",
            )
        )
    resume = texts.get("tailored_resume.pdf")
    cover = texts.get("cover_letter.pdf")
    job = stored.metadata.job
    application = (
        re.search(
            r"(?i)\bi am applying for the (.+?) role at (.+?)(?:[.!?](?:\s|$)|$)",
            " ".join(cover.split()),
        )
        if cover is not None
        else None
    )
    for code, expected in (("company", job.company), ("job_title", job.title)):
        if (
            cover is None
            and not require_cover_pdf
            and input_hashes["cover_letter.pdf"] is None
        ):
            checks.append(
                _check(code, "PASS", "Cover-letter PDF is not required or present.")
            )
        elif cover is None:
            checks.append(
                _check(code, "NEEDS_REVIEW", "Cover-letter PDF text is unavailable.")
            )
        elif application is not None and _normalize(
            application.group(2 if code == "company" else 1)
        ).rstrip(".") != _normalize(expected).rstrip("."):
            checks.append(
                _check(
                    code,
                    "FAIL",
                    f"Application {code.replace('_', ' ')} differs from job record.",
                )
            )
        elif not _contains(cover, expected):
            checks.append(
                _check(
                    code,
                    "FAIL",
                    f"Expected {code.replace('_', ' ')} not found: {expected}",
                )
            )
        else:
            checks.append(
                _check(
                    code,
                    "NEEDS_REVIEW",
                    f"Expected {code.replace('_', ' ')} present; review other uses.",
                    reviewable=True,
                )
            )
    if resume is None:
        for code in (
            "contact_details",
            "employment_dates",
            "education",
            "skills",
            "metrics",
            "projects",
            "jd_keywords",
            "sections",
        ):
            checks.append(
                _check(code, "NEEDS_REVIEW", "Resume PDF text is unavailable.")
            )
    else:
        sections = _sections(resume)
        checks.extend(
            (
                _contact_check(resume, profile),
                _dates_check(resume, profile),
                _education_check(sections, profile),
                _skills_check(sections, profile),
                _metrics_check(resume, cover or "", profile, saved.analysis),
                _projects_check(sections, profile),
                _keywords_check(resume, profile, saved.analysis),
                _check("sections", "PASS", "The required Experience section was found.")
                if sections.get("experience")
                else _check(
                    "sections",
                    "FAIL",
                    "The required Experience section is missing or empty.",
                ),
            )
        )
    checks.append(
        _check(
            "source_consistency",
            "NEEDS_REVIEW",
            "PDF-to-LaTeX equivalence and free-text claims require manual review.",
            reviewable=True,
        )
    )
    if input_hashes != _hashes(directory, repository):
        raise QualityAssuranceError("QA inputs changed during validation; try again")
    checked = tuple(checks)
    return QAReport(
        stable_job_id=identifier,
        checked_at=datetime.now(timezone.utc),
        cover_pdf_required=require_cover_pdf,
        input_hashes=input_hashes,
        checks=checked,
        status=_overall(checked),
    )


def report_digest(report: QAReport) -> str:
    return hashlib.sha256(report.model_dump_json().encode("utf-8")).hexdigest()


def attest_qa_review(
    report: QAReport,
    store: JobDescriptionStore,
    repository: ProfileRepository,
    *,
    approved_report_sha256: str,
    reviewed_checks: tuple[str, ...],
) -> QAReport:
    report = QAReport.model_validate_json(report.model_dump_json())
    if report.status == "FAIL":
        raise QualityAssuranceError("A failing report cannot be approved")
    if report.status == "PASS":
        raise QualityAssuranceError("The report has already passed review")
    if approved_report_sha256 != report_digest(report):
        raise QualityAssuranceError("Review and approve the exact QA report")
    directory = store.load(report.stable_job_id).directory
    load_current_analysis(store, report.stable_job_id)
    if report.input_hashes != _hashes(directory, repository):
        raise QualityAssuranceError("QA inputs changed; generate a new report")
    pending = {
        item.code
        for item in report.checks
        if item.status == "NEEDS_REVIEW" and not item.reviewed
    }
    if (
        len(reviewed_checks) != len(set(reviewed_checks))
        or set(reviewed_checks) != pending
    ):
        raise QualityAssuranceError("Explicitly review every pending finding")
    if any(not item.reviewable for item in report.checks if item.code in pending):
        raise QualityAssuranceError(
            "Missing or unavailable verified evidence cannot be approved away"
        )
    checks = tuple(
        item.model_copy(update={"reviewed": True}) if item.code in pending else item
        for item in report.checks
    )
    return QAReport.model_validate(
        {**report.model_dump(), "checks": checks, "status": _overall(checks)}
    )


def save_qa_report(store: JobDescriptionStore, report: QAReport) -> Path:
    report = QAReport.model_validate_json(report.model_dump_json())
    directory = store.load(report.stable_job_id).directory / "documents" / "qa_reports"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"qa_report_{report_digest(report)}.json"
    write_versioned(
        path,
        (report.model_dump_json(indent=2) + "\n").encode("utf-8"),
        replace=False,
        history_directory="history",
    )
    return path


def require_current_qa(
    store: JobDescriptionStore,
    identifier: str,
    repository: ProfileRepository,
    *,
    approved_report_sha256: str,
    require_cover_pdf: bool,
) -> QAReport:
    if not re.fullmatch(r"[0-9a-f]{64}", approved_report_sha256):
        raise QualityAssuranceError("A reviewed QA report digest is required")
    directory = store.load(identifier).directory / "documents" / "qa_reports"
    path = directory / f"qa_report_{approved_report_sha256}.json"
    try:
        report = QAReport.model_validate_json(path.read_bytes())
    except FileNotFoundError as exc:
        raise QualityAssuranceError("Reviewed QA report is missing") from exc
    except ValueError as exc:
        raise QualityAssuranceError("Reviewed QA report is invalid") from exc
    if (
        report_digest(report) != approved_report_sha256
        or report.stable_job_id != identifier
        or report.status != "PASS"
        or report.cover_pdf_required != require_cover_pdf
    ):
        raise QualityAssuranceError(
            "QA report is not an approved PASS for this package"
        )
    current = validate_application_package(
        store, identifier, repository, require_cover_pdf=require_cover_pdf
    )
    if current.input_hashes != report.input_hashes or any(
        actual.model_dump(exclude={"reviewed"})
        != reviewed.model_dump(exclude={"reviewed"})
        for actual, reviewed in zip(current.checks, report.checks, strict=True)
    ):
        raise QualityAssuranceError("QA report is stale; review the current package")
    return report
