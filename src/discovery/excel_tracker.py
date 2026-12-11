"""Discover reviewed public job boards and maintain a local Excel tracker."""

import hashlib
import logging
import os
import re
import tempfile
import warnings
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import yaml  # type: ignore[import-untyped]
from openpyxl import Workbook, load_workbook  # type: ignore[import-untyped]
from openpyxl.styles import Font, PatternFill  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field

from src.discovery.ats_sources import GreenhouseJobSource, PartialGreenhouseScan
from src.discovery.job_sources import DiscoveredJob, JobSource, JobSourceError
from src.discovery.scheduler import load_schedule
from src.discovery.tracker_extraction import (
    employment_and_salary,
    experience,
    posted_date,
    required_skills,
    work_arrangement,
)
from src.filtering.deduplication import canonical_job_url

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRACKER = ROOT / "data" / "CareerPilot_Job_Tracker.xlsx"
DEFAULT_SETTINGS = ROOT / "config" / "job_tracker.yaml"
HEADERS = (
    "Job ID",
    "Job Title",
    "Company",
    "Required Experience",
    "Minimum Experience",
    "Maximum Experience",
    "Location",
    "Work Arrangement",
    "Date Posted",
    "Date Discovered",
    "Required Skills",
    "Salary / CTC",
    "Employment Type",
    "Source",
    "Job Opening Link",
    "Company Career Page",
    "Job Description File",
    "Job Status",
    "Application Status",
)
_LEGACY_HEADERS = ("Required Experience", "Job Opening Link")
_UNKNOWN = {"", "Not Specified", "Not Available", None}
_TESTING_TERMS = (
    "test automation",
    "automated testing",
    "quality assurance",
    "sdet",
    "software testing",
    "playwright",
    "selenium",
    "cypress",
    "api testing",
)


class TrackerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    title_terms: tuple[str, ...] = Field(min_length=1)
    max_required_experience_years: Decimal | None = Field(default=None, ge=0)
    india_location_terms: tuple[str, ...] = Field(min_length=1)
    include_unknown_location: bool
    career_pages: dict[str, str] = Field(default_factory=dict)


@dataclass(frozen=True)
class Experience:
    text: str
    minimum: Decimal | None
    maximum: Decimal | None = None


@dataclass(frozen=True)
class Report:
    discovered: int
    relevant: int
    added: int
    duplicates: int
    unspecified: int
    failures: tuple[str, ...]
    output: Path
    scanned: int
    missing_dates: int
    invalid_links: int
    descriptions: Path
    newest: tuple[tuple[str, str, str, str, str], ...]


def load_settings(path: Path = DEFAULT_SETTINGS) -> TrackerSettings:
    with path.open(encoding="utf-8") as file:
        return TrackerSettings.model_validate(yaml.safe_load(file))


def extract_experience(description: str | None) -> Experience:
    return Experience(*experience(description))


def _contains(value: str, term: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", value, re.I) is not None


def relevant(job: DiscoveredJob, settings: TrackerSettings, exp: Experience) -> bool:
    text = job.description_text or ""
    if not any(_contains(job.title, term) for term in settings.title_terms) and not any(
        _contains(text, term) for term in _TESTING_TERMS
    ):
        return False
    if (
        settings.max_required_experience_years is not None
        and exp.minimum is not None
        and exp.minimum > settings.max_required_experience_years
    ):
        return False
    location = (job.location or "").strip()
    if not location or location.casefold() in {"remote", "remote work", "worldwide"}:
        return settings.include_unknown_location
    return any(_contains(location, term) for term in settings.india_location_terms)


def tracker_url(url: str) -> str:
    canonical = canonical_job_url(url)
    parts = urlsplit(canonical)
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def _safe(value: str) -> str:
    # Prevent untrusted listing text from becoming an Excel formula.
    return "'" + value if value.startswith(("=", "+", "-", "@")) else value


def _prepare_sheet(sheet) -> None:
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = f"A1:S{max(sheet.max_row, 1)}"
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1A56A0")
    for column in range(1, len(HEADERS) + 1):
        from openpyxl.utils import get_column_letter  # type: ignore[import-untyped]

        sheet.column_dimensions[get_column_letter(column)].width = (
            48 if column in (15, 16, 17) else 22
        )


def _load_tracker(path: Path):
    if not path.exists():
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Jobs"
        sheet.append(HEADERS)
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            workbook = load_workbook(path)
        if caught:
            workbook.close()
            raise ValueError("Workbook has unsupported features and cannot be updated")
        sheet = workbook["Jobs"] if "Jobs" in workbook else workbook.active
        headers = tuple(sheet.cell(1, column).value for column in range(1, 20))
        if headers[:2] == _LEGACY_HEADERS:
            sheet.title = "Legacy Tracker"
            legacy = sheet
            sheet = workbook.create_sheet("Jobs", 0)
            sheet.append(HEADERS)
            for row in legacy.iter_rows(min_row=2, values_only=True):
                if row[1] is None:
                    if any(value is not None for value in row):
                        workbook.close()
                        raise ValueError("Legacy tracker contains a row without a URL")
                    continue
                if not isinstance(row[1], str):
                    workbook.close()
                    raise ValueError("Legacy tracker contains a non-text URL")
                key = tracker_url(row[1])
                values: list[object] = [None] * 19
                values[0] = hashlib.sha256(key.encode()).hexdigest()
                values[3] = row[0]
                values[14] = row[1]
                values[17] = "Unverified"
                values[18] = "Unknown"
                sheet.append(values)
        elif headers != HEADERS:
            workbook.close()
            raise ValueError("Tracker has an unsupported column schema")
    return workbook, sheet


def _save_atomically(workbook, path: Path, expected: str | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=".careerpilot-tracker-", suffix=".xlsx", dir=path.parent
    )
    os.close(descriptor)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            workbook.save(temporary)
        if caught:
            raise ValueError("Workbook could not be saved without warnings")
        _check_excel_closed(path)
        if workbook_fingerprint(path) != expected:
            raise ValueError("Workbook changed externally; reload it and try again")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def workbook_fingerprint(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_excel_closed(path: Path) -> None:
    if (path.parent / f"~${path.name}").exists():
        raise ValueError("Close the workbook in Excel before updating it")


@contextmanager
def tracker_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    token = f"{os.getpid()}:{uuid4().hex}"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise ValueError(
            "Tracker is locked. If no tracker process is running, remove the "
            f"stale lock file: {lock}"
        ) from exc
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(token)
        _check_excel_closed(path)
        yield
    finally:
        if lock.exists() and lock.read_text(encoding="utf-8") == token:
            lock.unlink()


def _save_if_unchanged(workbook, path: Path, expected: str | None) -> None:
    _check_excel_closed(path)
    if workbook_fingerprint(path) != expected:
        raise ValueError("Workbook changed externally; reload it and try again")
    _save_atomically(workbook, path, expected)


def update_application_status(
    path: Path, identifier: str, status: str, expected_fingerprint: str
) -> None:
    allowed = {"Not Applied", "Applied", "Interview", "Rejected", "Offer", "Closed"}
    if status not in allowed:
        raise ValueError("Invalid application status")
    with tracker_lock(path):
        if workbook_fingerprint(path) != expected_fingerprint:
            raise ValueError("Workbook changed since review; reload it and try again")
        workbook, sheet = _load_tracker(path)
        try:
            matches = [
                row
                for row in range(2, sheet.max_row + 1)
                if sheet.cell(row, 1).value == identifier
            ]
            if not identifier or len(matches) != 1:
                raise ValueError("Job ID is missing or not unique in the workbook")
            sheet.cell(matches[0], 19).value = status
            latest = 0
            if "Summary" in workbook:
                summary = workbook["Summary"]
                if (
                    summary["Z1"].value != "CareerPilot summary v1"
                    or summary["A3"].value != "New openings in latest run"
                    or not isinstance(summary["B3"].value, int)
                ):
                    raise ValueError("Managed summary is invalid; update was cancelled")
                latest = summary["B3"].value
            _summary(workbook, sheet, latest)
            _save_if_unchanged(workbook, path, expected_fingerprint)
        finally:
            workbook.close()


def _description_file(path: Path, job: DiscoveredJob, identifier: str) -> str:
    if not job.description_text:
        return "Not Available"
    path.mkdir(parents=True, exist_ok=True)
    label = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{job.company}_{job.title}").strip("_")
    destination = path / f"job_{label[:80]}_{identifier}.txt"
    if not destination.exists():
        descriptor, temporary = tempfile.mkstemp(
            prefix=".description-", suffix=".tmp", dir=path
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as file:
                file.write(job.description_text)
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    return str(destination.resolve())


def _summary(workbook, sheet, added: int) -> None:
    if "Summary" in workbook:
        summary = workbook["Summary"]
        if summary["Z1"].value != "CareerPilot summary v1":
            raise ValueError("Existing Summary sheet is not managed by CareerPilot")
    else:
        summary = workbook.create_sheet("Summary")
        summary["Z1"] = "CareerPilot summary v1"
        summary.column_dimensions["Z"].hidden = True
    for row in summary.iter_rows(min_col=1, max_col=2):
        for cell in row:
            cell.value = None
    entries = [
        ("Metric", "Count"),
        (
            "Total unique openings",
            len(
                {
                    tracker_url(sheet.cell(row, 15).value)
                    for row in range(2, sheet.max_row + 1)
                }
            ),
        ),
        ("New openings in latest run", added),
    ]
    for label, column in (
        ("Company", 3),
        ("Location", 7),
        ("Experience", 4),
        ("Source", 14),
        ("Application status", 19),
    ):
        entries.append((label, ""))
        counts = Counter(
            str(sheet.cell(row, column).value or "Not Available")
            for row in range(2, sheet.max_row + 1)
        )
        for value, count in sorted(counts.items()):
            entries.append((_safe(value), count))
    for row_number, values in enumerate(entries, start=1):
        for column, item in enumerate(values, start=1):
            summary.cell(row_number, column, item)
    summary.freeze_panes = "A2"
    summary.column_dimensions["A"].width = 45
    summary.column_dimensions["B"].width = 18


def run_tracker(
    sources: list[tuple[str, JobSource]], settings: TrackerSettings, path: Path
) -> Report:
    if not sources:
        raise ValueError("Configure at least one discovery source")
    with tracker_lock(path):
        return _run_tracker_locked(sources, settings, path)


def _run_tracker_locked(
    sources: list[tuple[str, JobSource]], settings: TrackerSettings, path: Path
) -> Report:
    fingerprint = workbook_fingerprint(path)
    workbook, sheet = _load_tracker(path)
    description_dir = path.parent / "job_descriptions"
    urls: dict[str, int] = {}
    details: dict[tuple[str, str, str], int] = {}
    try:
        for row in range(2, sheet.max_row + 1):
            url = sheet.cell(row, 15).value
            if not isinstance(url, str):
                raise ValueError("Tracker contains a row without a text job URL")
            urls[tracker_url(url)] = row
            company, title, location = (
                sheet.cell(row, column).value for column in (3, 2, 7)
            )
            if all(
                isinstance(item, str) and item for item in (company, title, location)
            ):
                details[(company.casefold(), title.casefold(), location.casefold())] = (
                    row
                )
        source_log = (
            workbook["_Source Log"]
            if "_Source Log" in workbook
            else workbook.create_sheet("_Source Log")
        )
        if source_log.max_row == 1 and source_log.cell(1, 1).value is None:
            for column, heading in enumerate(
                ("Job ID", "Source", "Source URL", "Requisition"), start=1
            ):
                source_log.cell(1, column, heading)
        elif tuple(source_log.cell(1, i).value for i in range(1, 5)) != (
            "Job ID",
            "Source",
            "Source URL",
            "Requisition",
        ):
            raise ValueError("Existing source log has an unsupported schema")
        # Source links must remain visible for attribution, including duplicates.
        source_log.sheet_state = "visible"
        identities: dict[tuple[str, str], int] = {}
        row_requisitions: dict[int, set[str]] = {}
        logged: set[tuple[object, ...]] = set()
        id_rows = {
            str(sheet.cell(row, 1).value): row for row in range(2, sheet.max_row + 1)
        }
        for entry in source_log.iter_rows(min_row=2, values_only=True):
            logged.add(tuple(entry[:4]))
            if entry[0] in id_rows:
                row = id_rows[entry[0]]
                if isinstance(entry[2], str):
                    urls[tracker_url(entry[2])] = row
                company = sheet.cell(row, 3).value
                if entry[3] and isinstance(company, str):
                    identities[(company.casefold(), str(entry[3]).casefold())] = row
                    row_requisitions.setdefault(row, set()).add(
                        str(entry[3]).casefold()
                    )
        discovered = relevant_count = added = duplicates = unspecified = 0
        scanned = missing_dates = invalid_links = 0
        failures: list[str] = []
        latest: list[tuple[str, str, str, str, str]] = []
        for name, source in sources:
            try:
                jobs = source.fetch_jobs()
                if (
                    isinstance(source, GreenhouseJobSource)
                    and not source.last_scan_complete
                ):
                    failures.append(f"{name}: scan completeness unknown")
                else:
                    scanned += 1
            except PartialGreenhouseScan as exc:
                jobs = exc.jobs
                discovered += len(exc.incomplete)
                invalid_links += len(exc.incomplete)
                failures.append(f"{name}: {exc}")
                logger.warning("Source %s was incomplete: %s", name, exc)
            except JobSourceError as exc:
                failures.append(f"{name}: {exc}")
                logger.warning("Source %s failed: %s", name, exc)
                continue
            discovered += len(jobs)
            for job in jobs:
                exp = extract_experience(job.description_text)
                if not relevant(job, settings, exp):
                    continue
                relevant_count += 1
                unspecified += exp.minimum is None
                date_posted = posted_date(job.posted_at, job.retrieved_at.date())
                missing_dates += date_posted is None
                employment, salary = employment_and_salary(job.description_text)
                try:
                    url = tracker_url(job.job_url)
                except ValueError as exc:
                    invalid_links += 1
                    logger.warning("Invalid URL from %s: %s", name, exc)
                    continue
                key = (
                    job.company.casefold(),
                    job.title.casefold(),
                    (job.location or "").casefold(),
                )
                identity = (
                    (job.company.casefold(), job.requisition_id.casefold())
                    if job.requisition_id
                    else None
                )
                match_row: int | None = urls.get(url)
                if match_row is None and identity:
                    match_row = identities.get(identity)
                if match_row is None and key[2]:
                    candidate = details.get(key)
                    known = (
                        row_requisitions.get(candidate, set()) if candidate else set()
                    )
                    if not identity or not known or identity[1] in known:
                        match_row = candidate
                if match_row is not None:
                    duplicates += 1
                    entry = (
                        sheet.cell(match_row, 1).value,
                        _safe(name),
                        job.job_url,
                        _safe(job.requisition_id) if job.requisition_id else None,
                    )
                    if entry not in logged:
                        source_log.append(entry)
                        logged.add(entry)
                    updates = {
                        2: _safe(job.title),
                        3: _safe(job.company),
                        4: exp.text,
                        5: float(exp.minimum) if exp.minimum is not None else None,
                        6: float(exp.maximum) if exp.maximum is not None else None,
                        7: _safe(job.location) if job.location else None,
                        8: work_arrangement(job),
                        9: date_posted,
                        11: required_skills(job.description_text),
                        12: _safe(salary),
                        13: _safe(employment),
                    }
                    for column, value in updates.items():
                        cell = sheet.cell(match_row, column)
                        if cell.value in _UNKNOWN and value not in _UNKNOWN:
                            cell.value = value
                            if column == 9:
                                cell.number_format = "yyyy-mm-dd"
                    description_cell = sheet.cell(match_row, 17)
                    if description_cell.value in _UNKNOWN and job.description_text:
                        identifier = hashlib.sha256(url.encode()).hexdigest()
                        description_cell.value = _description_file(
                            description_dir, job, identifier
                        )
                    urls[url] = match_row
                    if identity:
                        identities[identity] = match_row
                        row_requisitions.setdefault(match_row, set()).add(identity[1])
                    logger.info("Skipped duplicate from %s", name)
                    continue
                identifier = hashlib.sha256(url.encode()).hexdigest()
                description_file = _description_file(description_dir, job, identifier)
                discovered_on = job.retrieved_at.date()
                career = settings.career_pages.get(job.company, "Not Available")
                values = (
                    identifier,
                    _safe(job.title),
                    _safe(job.company),
                    exp.text,
                    float(exp.minimum) if exp.minimum is not None else "Not Specified",
                    float(exp.maximum) if exp.maximum is not None else "Not Specified",
                    _safe(job.location or "Not Specified"),
                    work_arrangement(job),
                    date_posted or "Not Available",
                    discovered_on,
                    required_skills(job.description_text),
                    _safe(salary),
                    _safe(employment),
                    _safe(name),
                    job.job_url,
                    _safe(career),
                    description_file,
                    "Unverified",
                    "Not Applied",
                )
                sheet.append(values)
                row = sheet.max_row
                sheet.cell(row, 15).hyperlink = job.job_url
                sheet.cell(row, 15).style = "Hyperlink"
                if career.startswith(("https://", "http://")):
                    sheet.cell(row, 16).hyperlink = career
                    sheet.cell(row, 16).style = "Hyperlink"
                for column in (9, 10):
                    sheet.cell(row, column).number_format = "yyyy-mm-dd"
                entry = (
                    identifier,
                    _safe(name),
                    job.job_url,
                    _safe(job.requisition_id) if job.requisition_id else None,
                )
                source_log.append(entry)
                logged.add(entry)
                urls[url] = row
                if identity:
                    identities[identity] = row
                    row_requisitions.setdefault(row, set()).add(identity[1])
                if key[2]:
                    details[key] = row
                latest.append(
                    (
                        job.company,
                        job.title,
                        exp.text,
                        str(date_posted or "Not Available"),
                        job.job_url,
                    )
                )
                added += 1
        _prepare_sheet(sheet)
        _summary(workbook, sheet, added)
        _save_if_unchanged(workbook, path, fingerprint)
    finally:
        workbook.close()
    newest = tuple(
        sorted(
            latest,
            key=lambda item: (item[3] != "Not Available", item[3]),
            reverse=True,
        )[:5]
    )
    return Report(
        discovered,
        relevant_count,
        added,
        duplicates,
        unspecified,
        tuple(failures),
        path,
        scanned,
        missing_dates,
        invalid_links,
        description_dir,
        newest,
    )


def configured_sources() -> list[tuple[str, JobSource]]:
    from src.discovery.public_sources import (
        ArbeitnowSource,
        HimalayasSource,
        JobicySource,
    )

    schedule = load_schedule()
    sources: list[tuple[str, JobSource]] = [
        (board.company, GreenhouseJobSource(board.token, board.company))
        for board in schedule.boards
    ]
    if schedule.public_sources.get("arbeitnow"):
        sources.append(("Arbeitnow", ArbeitnowSource()))
    if schedule.public_sources.get("himalayas"):
        sources.append(("Himalayas", HimalayasSource()))
    if schedule.public_sources.get("jobicy"):
        sources.append(("Jobicy", JobicySource()))
    return sources


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        sources = configured_sources()
        settings = load_settings()
        report = run_tracker(sources, settings, DEFAULT_TRACKER)
    except (OSError, ValueError, JobSourceError) as exc:
        logger.error("Tracker failed without replacing the existing workbook: %s", exc)
        return 1
    print(f"Total sources configured: {len(sources)}")
    print(f"Sources returned results (coverage may be limited): {report.scanned}")
    print(f"Total sources failed or incomplete: {len(report.failures)}")
    print(f"Total job listings discovered: {report.discovered}")
    print(f"Total relevant openings: {report.relevant}")
    print(f"Total new openings added: {report.added}")
    print(f"Total duplicate openings skipped: {report.duplicates}")
    print(f"Jobs with missing posting dates: {report.missing_dates}")
    print(f"Jobs with unspecified experience: {report.unspecified}")
    print(f"Invalid or missing job links: {report.invalid_links}")
    print("Source failures: " + ("; ".join(report.failures) or "None"))
    print(f"Excel workbook: {report.output.resolve()}")
    print(f"Job description folder: {report.descriptions.resolve()}")
    if not report.newest:
        print("Newest discovered relevant openings: none")
    for company, title, exp, date_posted, url in report.newest:
        print(f"  {company} | {title} | {exp} | {date_posted} | {url}")
    return 2 if report.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
