import re
import unicodedata
from datetime import datetime, timedelta

from src.filtering.models import (
    EligibilityDecision,
    FilterConfig,
    JobCandidate,
    Reason,
    require_aware,
)


def normalize_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _contains_term(value: str, term: str) -> bool:
    return (
        re.search(r"(?<!\w)" + re.escape(normalize_text(term)) + r"(?!\w)", value)
        is not None
    )


def evaluate_eligibility(
    candidate: JobCandidate, config: FilterConfig, *, now: datetime
) -> EligibilityDecision:
    require_aware(now)
    job = candidate.job
    facts = candidate.facts.verified_only()
    reasons: list[Reason] = []

    def reject(code: str, explanation: str) -> None:
        reasons.append(
            Reason(code=code, explanation=explanation, disposition="rejected")
        )

    def review(code: str, explanation: str, *, preference: bool = False) -> None:
        reasons.append(
            Reason(
                code=code,
                explanation=explanation,
                disposition="review",
                category="preference" if preference else "verification",
            )
        )

    title = normalize_text(job.title)
    if config.title_include and not any(
        _contains_term(title, term) for term in config.title_include
    ):
        review(
            "title_not_included",
            "Job title does not match an included title term.",
            preference=True,
        )
    if any(_contains_term(title, term) for term in config.title_exclude):
        reject("title_excluded", "Job title matches an excluded title term.")
    if config.target_roles and not any(
        _contains_term(title, role) for role in config.target_roles
    ):
        review(
            "target_role_mismatch",
            "Job title does not match a target role.",
            preference=True,
        )

    if config.max_required_experience_years is not None:
        if facts.minimum_experience_years is None:
            review("experience_unknown", "Minimum required experience is unknown.")
        elif facts.minimum_experience_years > config.max_required_experience_years:
            reject(
                "experience_too_high",
                "Minimum required experience exceeds the configured maximum.",
            )

    if config.preferred_locations:
        if job.location is None:
            review("location_unknown", "Job location is unknown.")
        elif not any(
            _contains_term(normalize_text(job.location), location)
            for location in config.preferred_locations
        ):
            review(
                "location_mismatch",
                "Job location is outside preferred locations.",
                preference=True,
            )

    if config.preferred_work_modes:
        if facts.work_mode is None:
            review("work_mode_unknown", "Work mode is unknown.")
        elif facts.work_mode not in config.preferred_work_modes:
            review(
                "work_mode_mismatch",
                "Work mode is outside preferred work modes.",
                preference=True,
            )

    if config.employment_types:
        if facts.employment_type is None:
            review("employment_type_unknown", "Employment type is unknown.")
        elif normalize_text(facts.employment_type) not in {
            normalize_text(item) for item in config.employment_types
        }:
            review(
                "employment_type_mismatch",
                "Employment type is outside the configured types.",
                preference=True,
            )

    if config.max_posting_age_days is not None:
        if job.posted_at is None:
            review("posting_date_unknown", "Posting date is unknown.")
        elif job.posted_at > now:
            review("posting_date_future", "Posting date is in the future.")
        elif now - job.posted_at > timedelta(days=config.max_posting_age_days):
            review(
                "posting_too_old",
                "Posting exceeds the configured maximum age.",
                preference=True,
            )

    checks = (
        (
            True,
            facts.vacancy_open,
            "vacancy",
            "Vacancy",
            "is closed",
        ),
        (
            config.require_verified_url,
            facts.url_valid,
            "url",
            "Job URL",
            "is invalid",
        ),
    )
    for required, value, code, label, failure in checks:
        if required and value is None:
            review(f"{code}_unknown", f"{label} has not been verified.")
        elif required and value is False:
            reject(f"{code}_failed", f"{label} {failure}.")
    if config.require_verified_employer and facts.employer_verified is not True:
        review("employer_unknown", "Employer has not been verified.")

    status: str
    if any(reason.disposition == "rejected" for reason in reasons):
        status = "rejected"
    elif reasons:
        status = "review"
    else:
        status = "eligible"
    return EligibilityDecision.model_validate(
        {
            "status": status,
            "reasons": reasons,
            "facts": candidate.facts.with_unknown_provenance(),
        }
    )
