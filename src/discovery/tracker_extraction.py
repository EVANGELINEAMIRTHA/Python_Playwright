"""Conservative extraction from public source-provided job descriptions."""

import re
from datetime import date, datetime, timedelta
from decimal import Decimal

from src.discovery.job_sources import DiscoveredJob

_YEARS = re.compile(
    r"\b(?P<min>\d+(?:\.\d+)?)\s*"
    r"(?:(?:-|–|—|to)\s*(?P<max>\d+(?:\.\d+)?)\s*)?"
    r"(?P<plus>\+)?\s*(?:years?|yrs?)(?:['’])?\s+"
    r"(?:of\s+)?(?:(?:professional|relevant|work)\s+)?experience\b",
    re.IGNORECASE,
)
_PREFERRED = re.compile(
    r"\b(preferred|preferable|desirable|nice.to.have|bonus|advantageous)\b", re.I
)
_REQUIRED = re.compile(
    r"^(?:minimum|required|essential|basic|what you need|qualifications)\b", re.I
)
_RELATIVE_DATE = re.compile(r"^(\d+)\s+days?\s+ago$", re.I)
_SKILLS = (
    "Playwright",
    "Selenium",
    "Cypress",
    "Java",
    "JavaScript",
    "TypeScript",
    "SQL",
    "REST Assured",
    "Postman",
    "Newman",
    "TestNG",
    "Cucumber",
    "Gherkin",
    "Jenkins",
    "GitHub Actions",
    "Git",
    "CI/CD",
)


def experience(description: str | None) -> tuple[str, Decimal | None, Decimal | None]:
    found: dict[tuple[Decimal, Decimal | None, bool], str] = {}
    preferred = False
    for line in (description or "").splitlines():
        line = line.strip()
        if not line:
            continue
        heading = len(line) < 100 and not _YEARS.search(line)
        if _PREFERRED.match(line) or (heading and _PREFERRED.search(line)):
            preferred = True
        elif heading and _REQUIRED.search(line):
            preferred = False
        if preferred or _PREFERRED.search(line):
            continue
        for match in _YEARS.finditer(line):
            minimum = Decimal(match["min"])
            maximum = Decimal(match["max"]) if match["max"] else None
            if maximum is not None and maximum < minimum:
                continue
            found[(minimum, maximum, bool(match["plus"]))] = match.group(0)
    if len(found) != 1:
        return "Not Specified", None, None
    key, text = next(iter(found.items()))
    return text, key[0], key[1]


def posted_date(value: datetime | str | None, discovered: date) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, str):
        match = _RELATIVE_DATE.fullmatch(value.strip())
        if match:
            return discovered - timedelta(days=int(match[1]))
        try:
            return date.fromisoformat(value.strip())
        except ValueError:
            return None
    return None


def required_skills(description: str | None) -> str:
    required = False
    found: set[str] = set()
    for line in (description or "").splitlines():
        line = line.strip()
        if not line:
            continue
        if _PREFERRED.match(line):
            required = False
            continue
        if _REQUIRED.match(line):
            required = True
        if not required or _PREFERRED.search(line):
            continue
        for skill in _SKILLS:
            if re.search(r"(?<!\w)" + re.escape(skill) + r"(?!\w)", line, re.I):
                found.add(skill)
    return ", ".join(skill for skill in _SKILLS if skill in found) or "Not Specified"


def work_arrangement(job: DiscoveredJob) -> str:
    location = job.location or ""
    for line in (job.description_text or "").splitlines():
        if re.match(
            r"^\s*(?:work arrangement|work mode|workplace type)\s*:", line, re.I
        ):
            location += " " + line
    for pattern, label in (
        (r"\bhybrid\b", "Hybrid"),
        (r"\bremote\b", "Remote"),
        (r"\bon[\s-]?site\b", "On-site"),
    ):
        if re.search(pattern, location, re.I):
            return label
    return "Not Specified"


def employment_and_salary(description: str | None) -> tuple[str, str]:
    employment = salary = "Not Available"
    for line in (description or "").splitlines():
        line = line.strip()
        if re.match(r"^(?:employment type|job type)\s*:", line, re.I):
            value = line.split(":", 1)[1].strip()
            if re.fullmatch(
                r"(?:full[ -]time|part[ -]time|contract|temporary)", value, re.I
            ):
                employment = value
        if re.match(r"^(?:salary|ctc|compensation|pay range)\s*:", line, re.I):
            value = line.split(":", 1)[1].strip()
            if value and len(value) <= 200 and re.search(r"\d", value):
                salary = value
    return employment, salary
