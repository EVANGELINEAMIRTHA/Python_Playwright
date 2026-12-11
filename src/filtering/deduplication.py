from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from src.discovery.job_sources import DiscoveredJob
from src.filtering.eligibility import normalize_text
from src.filtering.models import DuplicateDecision, EligibilityDecision, Reason
from src.utils.metrics import timed_operation

_TRACKING_PARAMETERS = {"gclid", "fbclid", "gh_src"}


def ownership_priority(
    decision: EligibilityDecision, active_application: bool
) -> tuple[int, int, int]:
    return (
        {"eligible": 0, "review": 1, "rejected": 2}[decision.status],
        sum(reason.category == "preference" for reason in decision.reasons),
        not active_application,
    )


def canonical_job_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError("A valid HTTP(S) job URL is required")
    if parts.username is not None or parts.password is not None:
        raise ValueError("Job URL must not contain credentials")
    host = parts.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    port = parts.port
    if port is not None and not (
        (parts.scheme == "http" and port == 80)
        or (parts.scheme == "https" and port == 443)
    ):
        host = f"{host}:{port}"
    query = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not key.casefold().startswith("utm_")
        and key.casefold() not in _TRACKING_PARAMETERS
    ]
    query.sort(key=lambda item: item[0])
    return urlunsplit(
        (parts.scheme, host, parts.path, urlencode(query), parts.fragment)
    )


def _same_company(first: DiscoveredJob, second: DiscoveredJob) -> bool:
    return normalize_text(first.company) == normalize_text(second.company)


def _different_requisitions(first: DiscoveredJob, second: DiscoveredJob) -> bool:
    same_source_id = (
        first.source == second.source
        and first.source_instance == second.source_instance
        and first.source_job_id == second.source_job_id
    )
    return (
        (_same_company(first, second) or same_source_id)
        and first.requisition_id is not None
        and second.requisition_id is not None
        and first.requisition_id != second.requisition_id
    )


def _compare(first: DiscoveredJob, second: DiscoveredJob) -> Reason | None:
    same_source_id = (
        first.source == second.source
        and first.source_instance == second.source_instance
        and first.source_job_id == second.source_job_id
    )
    same_company = _same_company(first, second)
    same_url = same_company and canonical_job_url(first.job_url) == canonical_job_url(
        second.job_url
    )
    if _different_requisitions(first, second):
        if same_source_id or same_url:
            return Reason(
                code="conflicting_requisitions",
                explanation=(
                    "Matching source identity or URL has conflicting requisition IDs."
                ),
                disposition="review",
            )
        return None
    if same_source_id:
        return Reason(
            code="same_source_job_id",
            explanation="The source, source instance, and original job ID match.",
            disposition="archived",
        )
    if (
        same_company
        and first.requisition_id is not None
        and first.requisition_id == second.requisition_id
    ):
        return Reason(
            code="same_employer_requisition",
            explanation="Employer and requisition ID match across listings.",
            disposition="archived",
        )
    same_title = normalize_text(first.title) == normalize_text(second.title)
    same_location = (
        first.location is not None
        and second.location is not None
        and normalize_text(first.location) == normalize_text(second.location)
    )
    if same_url and same_title and same_location:
        return Reason(
            code="same_canonical_url",
            explanation="Canonical job URL, employer, title, and location match.",
            disposition="archived",
        )
    if same_url:
        return Reason(
            code="possible_url_match",
            explanation=(
                "Canonical job URL and employer match, but job details differ "
                "or are missing."
            ),
            disposition="review",
        )
    if same_company and same_title and same_location:
        return Reason(
            code="possible_details_match",
            explanation=(
                "Employer, title, and location match without a shared job identity."
            ),
            disposition="review",
        )
    return None


@timed_operation("deduplication")
def detect_duplicates(jobs: list[DiscoveredJob]) -> list[DuplicateDecision]:
    groups: list[list[int]] = []
    uniform_requisitions: list[tuple[str, str] | None] = []
    uniform_unidentified: list[tuple[str, str, str, str] | None] = []
    decisions: list[DuplicateDecision] = []
    candidates: dict[tuple[str, ...], set[int]] = {}
    for index, job in enumerate(jobs):
        company = normalize_text(job.company)
        url = canonical_job_url(job.job_url)
        title = normalize_text(job.title)
        location = normalize_text(job.location) if job.location is not None else None
        unidentified_key = (
            (company, url, title, location)
            if job.requisition_id is None and location is not None
            else None
        )
        keys = [
            ("source", job.source, job.source_instance, job.source_job_id),
            ("url", company, url),
        ]
        if job.requisition_id is not None:
            keys.append(("requisition", company, job.requisition_id))
        identity_groups: set[int] = set()
        for key in keys:
            identity_groups.update(candidates.get(key, ()))
        possible_groups = set(identity_groups)
        if location is not None:
            details_key = ("details", company, title, location)
            keys.append(details_key)
            possible_groups.update(candidates.get(details_key, ()))
        possible: tuple[int, Reason] | None = None
        archived: tuple[int, Reason] | None = None
        selected_group: int | None = None
        for group_index in sorted(possible_groups):
            group = groups[group_index]
            group_key = uniform_requisitions[group_index]
            if (
                group_index not in identity_groups
                and group_key is not None
                and job.requisition_id is not None
                and group_key[0] == company
                and group_key[1] != job.requisition_id
            ):
                continue
            if (
                group_key is not None and group_key == (company, job.requisition_id)
            ) or (
                unidentified_key is not None
                and uniform_unidentified[group_index] == unidentified_key
            ):
                matches = [
                    reason
                    for reason in (_compare(job, jobs[group[0]]),)
                    if reason is not None
                ]
                conflict = False
            else:
                matches = [
                    reason
                    for member in group
                    if (reason := _compare(job, jobs[member])) is not None
                ]
                conflict = any(
                    _different_requisitions(job, jobs[member]) for member in group
                )
            strong = next(
                (reason for reason in matches if reason.disposition == "archived"), None
            )
            if strong is not None and not conflict:
                archived = (group[0], strong)
                group.append(index)
                if group_key != (company, job.requisition_id):
                    uniform_requisitions[group_index] = None
                if uniform_unidentified[group_index] != unidentified_key:
                    uniform_unidentified[group_index] = None
                selected_group = group_index
                break
            if matches and possible is None:
                reason = (
                    Reason(
                        code="conflicting_requisitions",
                        explanation=(
                            "A related listing group contains a different "
                            "requisition ID."
                        ),
                        disposition="review",
                    )
                    if conflict
                    else matches[0]
                )
                possible = (group[0], reason)
        if archived is not None:
            decisions.append(
                DuplicateDecision(
                    status="archived", related_index=archived[0], reason=archived[1]
                )
            )
        else:
            groups.append([index])
            uniform_requisitions.append(
                (company, job.requisition_id)
                if job.requisition_id is not None
                else None
            )
            uniform_unidentified.append(unidentified_key)
            selected_group = len(groups) - 1
            if possible is not None:
                decisions.append(
                    DuplicateDecision(
                        status="review", related_index=possible[0], reason=possible[1]
                    )
                )
            else:
                decisions.append(DuplicateDecision(status="unique"))
        assert selected_group is not None
        for key in keys:
            candidates.setdefault(key, set()).add(selected_group)
    return decisions
