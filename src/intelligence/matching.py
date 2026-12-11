import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from pydantic import ValidationError

from src.extraction.job_descriptions import JobDescriptionStore, StoredJob
from src.filtering.eligibility import normalize_text
from src.intelligence.jd_analyzer import load_current_analysis
from src.intelligence.jd_models import JDAnalysis, SavedAnalysis
from src.intelligence.match_models import (
    Category,
    DimensionScore,
    MatchAnalysis,
    MatchWeights,
    RequirementMatch,
    ReviewedComparison,
    ReviewedExperienceRequirement,
    SkillMatch,
    current_match_weights,
)
from src.profile.models import CandidateProfile, Employment
from src.utils.versioned_files import write_versioned

_ZERO = Decimal(0)
_ONE = Decimal(1)
_HALF = Decimal("0.5")
_YEAR_RANGE = re.compile(
    r"^(?:experience\s*:\s*)?(?:(?:at least|minimum(?: of)?)\s+)?"
    r"(\d+(?:\.\d+)?)\s*(?:(?:-|–|—|to)\s*(\d+(?:\.\d+)?)\s*|\+\s*)?"
    r"(?:years?|yrs?)\b(?:\s+(?:of\s+)?(?:relevant\s+)?experience)?[.\s]*$",
    re.IGNORECASE,
)


class MatchError(Exception):
    """Matching input or a saved result is inconsistent."""


@dataclass(frozen=True)
class VerifiedEvidence:
    skills: tuple[str, ...]
    responsibilities: tuple[str, ...]
    target_titles: tuple[str, ...]
    employment: tuple[Employment, ...]
    education: tuple[str, ...]
    locations: tuple[str, ...]
    work_modes: tuple[str, ...]
    total_years: Decimal | None


def verified_evidence(profile: CandidateProfile) -> VerifiedEvidence:
    employment = tuple(
        item.value for item in profile.employment_history if item.verified
    )
    years = profile.experience_years
    return VerifiedEvidence(
        skills=tuple(
            item.value
            for group in (
                profile.technical_skills,
                profile.automation_frameworks,
                profile.programming_languages,
            )
            for item in group
            if item.verified
        ),
        responsibilities=tuple(
            duty for job in employment for duty in job.responsibilities
        ),
        target_titles=tuple(
            item.value for item in profile.target_job_titles if item.verified
        ),
        employment=employment,
        education=tuple(
            item.value.qualification for item in profile.education if item.verified
        ),
        locations=tuple(
            item.value for item in profile.preferred_locations if item.verified
        ),
        work_modes=tuple(
            item.value for item in profile.preferred_work_modes if item.verified
        ),
        total_years=years.value if years is not None and years.verified else None,
    )


def comparison_inputs(
    analysis: JDAnalysis, evidence: VerifiedEvidence
) -> tuple[dict[Category, tuple[str, ...]], dict[Category, tuple[str, ...]]]:
    requirements: dict[Category, tuple[str, ...]] = {
        "skills": (analysis.mandatory_skills or ()) + (analysis.preferred_skills or ()),
        "responsibilities": analysis.responsibilities or (),
        "role": (analysis.job_title,) if analysis.job_title else (),
        "education": analysis.education_requirements or (),
    }
    candidates: dict[Category, tuple[str, ...]] = {
        "skills": evidence.skills,
        "responsibilities": evidence.responsibilities,
        "role": evidence.target_titles
        + tuple(job.job_title for job in evidence.employment if job.job_title),
        "education": evidence.education,
    }
    return requirements, candidates


def _validate_comparisons(
    saved: SavedAnalysis,
    evidence: VerifiedEvidence,
    comparisons: tuple[ReviewedComparison, ...],
) -> None:
    requirements, candidates = comparison_inputs(saved.analysis, evidence)
    for comparison in comparisons:
        if comparison.analysis_fingerprint != saved.input_fingerprint:
            raise MatchError("Reviewed comparison belongs to a different JD analysis")
        if (
            comparison.requirement not in requirements[comparison.category]
            or comparison.candidate_evidence not in candidates[comparison.category]
        ):
            raise MatchError("Reviewed comparison must reference verified source facts")


def _relation(
    requirement: str,
    candidates: tuple[str, ...],
    category: Category,
    comparisons: tuple[ReviewedComparison, ...],
) -> tuple[str, str | None]:
    wanted = normalize_text(requirement)
    for candidate in candidates:
        if wanted == normalize_text(candidate):
            return "exact", candidate
    for candidate in candidates:
        actual = normalize_text(candidate)
        if (
            len(actual) >= 3
            and len(wanted) >= 3
            and re.fullmatch(r"[\w\s]+", actual)
            and re.fullmatch(r"[\w\s]+", wanted)
            and (
                re.search(r"(?<!\w)" + re.escape(actual) + r"(?!\w)", wanted)
                or re.search(r"(?<!\w)" + re.escape(wanted) + r"(?!\w)", actual)
            )
        ):
            return "partial", candidate
    for comparison in comparisons:
        if (
            comparison.category == category
            and comparison.requirement == requirement
            and comparison.candidate_evidence in candidates
        ):
            return "partial", comparison.candidate_evidence
    return "missing", None


def _bounds(status: str) -> tuple[Decimal, Decimal]:
    if status == "exact":
        return _ONE, _ONE
    if status == "partial":
        return _HALF, _ONE
    return _ZERO, _ONE


def _mean_bounds(bounds: list[tuple[Decimal, Decimal]]) -> tuple[Decimal, Decimal]:
    if not bounds:
        return _ZERO, _ONE
    count = Decimal(len(bounds))
    return sum((item[0] for item in bounds), _ZERO) / count, sum(
        (item[1] for item in bounds), _ZERO
    ) / count


def _minimum_years(excerpt: str | None) -> Decimal | None:
    if excerpt is None:
        return None
    match = _YEAR_RANGE.fullmatch(excerpt.strip())
    if match is None:
        return None
    minimum = Decimal(match.group(1))
    maximum = Decimal(match.group(2)) if match.group(2) is not None else None
    if maximum is not None and maximum < minimum:
        return None
    return minimum


def _month(value: str) -> int:
    return int(value[:4]) * 12 + int(value[5:7])


def _relevant_years(
    title: str | None,
    evidence: VerifiedEvidence,
    comparisons: tuple[ReviewedComparison, ...],
) -> Decimal:
    intervals: list[tuple[int, int]] = []
    if title is None:
        return _ZERO
    for job in evidence.employment:
        if not job.job_title or not job.start_month or not job.end_month:
            continue
        status, _ = _relation(title, (job.job_title,), "role", comparisons)
        reviewed = any(
            item.category == "role"
            and item.requirement == title
            and item.candidate_evidence == job.job_title
            for item in comparisons
        )
        if status != "exact" and not reviewed:
            continue
        start, end = _month(job.start_month), _month(job.end_month)
        if end > start:
            intervals.append((start, end))
    intervals.sort()
    total = 0
    last_end = -1
    for start, end in intervals:
        total += max(0, end - max(start, last_end))
        last_end = max(last_end, end)
    return Decimal(total) / Decimal(12)


def _location_bounds(
    job: JDAnalysis, evidence: VerifiedEvidence
) -> tuple[tuple[Decimal, Decimal], str]:
    location = (_ZERO, _ONE)
    location_text = "Location or verified location preferences are unknown."
    if job.location is not None and evidence.locations:
        normalized = normalize_text(job.location)
        matches = any(
            re.search(
                r"(?<!\w)" + re.escape(normalize_text(item)) + r"(?!\w)", normalized
            )
            for item in evidence.locations
        )
        location = (_ONE, _ONE) if matches else (_ZERO, _ZERO)
        location_text = (
            "Location matches a verified preference."
            if matches
            else "Location does not match the verified preferred locations."
        )
    mode = (_ZERO, _ONE)
    mode_text = "Work arrangement or verified work preferences are unknown."
    if job.work_arrangement is not None and evidence.work_modes:
        value = normalize_text(job.work_arrangement)
        modes = {
            "remote": "remote",
            "hybrid": "hybrid",
            "onsite": "onsite",
            "on-site": "onsite",
        }
        if value in modes:
            matches = modes[value] in evidence.work_modes
            mode = (_ONE, _ONE) if matches else (_ZERO, _ZERO)
            mode_text = (
                "Work arrangement matches a verified preference."
                if matches
                else "Work arrangement does not match the verified preferences."
            )
    return _mean_bounds([location, mode]), f"{location_text} {mode_text}"


def _profile_fingerprint(evidence: VerifiedEvidence) -> str:
    data = {
        "skills": evidence.skills,
        "responsibilities": evidence.responsibilities,
        "target_titles": evidence.target_titles,
        "employment": [
            {
                "job_title": job.job_title,
                "start_month": job.start_month,
                "end_month": job.end_month,
                "responsibilities": job.responsibilities,
            }
            for job in evidence.employment
        ],
        "education": evidence.education,
        "locations": evidence.locations,
        "work_modes": evidence.work_modes,
        "total_years": str(evidence.total_years)
        if evidence.total_years is not None
        else None,
    }
    return hashlib.sha256(
        json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def matching_profile_fingerprint(profile: CandidateProfile) -> str:
    return _profile_fingerprint(verified_evidence(profile))


def _fingerprint_json(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def matching_config_fingerprint(weights: MatchWeights) -> str:
    def decimal_value(value: Decimal) -> str:
        if value == 0:
            return "0"
        text = format(value, "f")
        return text.rstrip("0").rstrip(".") if "." in text else text

    return _fingerprint_json(
        {
            "version": 1,
            "weights": {name: decimal_value(value) for name, value in weights},
        }
    )


def matching_job_fingerprint(stored: StoredJob) -> str:
    return _fingerprint_json(stored.metadata.model_dump(mode="json"))


def matching_jd_fingerprint(saved: SavedAnalysis) -> str:
    return _fingerprint_json(
        {
            "description_sha256": saved.description_sha256,
            "analysis": saved.analysis.model_dump(mode="json"),
        }
    )


def match_candidate(
    profile: CandidateProfile,
    saved: SavedAnalysis,
    *,
    weights: MatchWeights | None = None,
    reviewed_experience: ReviewedExperienceRequirement | None = None,
    reviewed_comparisons: tuple[ReviewedComparison, ...] = (),
    job_fingerprint: str | None = None,
) -> MatchAnalysis:
    weights = weights if weights is not None else MatchWeights()
    evidence = verified_evidence(profile)
    _validate_comparisons(saved, evidence, reviewed_comparisons)
    job = saved.analysis
    minimum = _minimum_years(job.experience_range)
    if reviewed_experience is not None:
        if (
            reviewed_experience.analysis_fingerprint != saved.input_fingerprint
            or reviewed_experience.evidence != job.experience_range
            or minimum is None
            or reviewed_experience.minimum_years != minimum
        ):
            raise MatchError(
                "Reviewed mandatory experience does not match the JD analysis"
            )

    skills: list[SkillMatch] = []
    seen: set[str] = set()
    for mandatory, requirements in (
        (True, job.mandatory_skills or ()),
        (False, job.preferred_skills or ()),
    ):
        for requirement in requirements:
            normalized = normalize_text(requirement)
            if normalized in seen:
                continue
            seen.add(normalized)
            status, candidate = _relation(
                requirement, evidence.skills, "skills", reviewed_comparisons
            )
            skills.append(
                SkillMatch.model_validate(
                    {
                        "requirement": requirement,
                        "mandatory": mandatory,
                        "status": status,
                        "candidate_evidence": candidate,
                        "explanation": (
                            "No matching verified skill is recorded; "
                            "absence is not proven."
                            if status == "missing"
                            else f"{status.capitalize()} match to a verified skill."
                        ),
                    }
                )
            )
    skill_bounds = (
        _mean_bounds([_bounds(item.status) for item in skills])
        if job.mandatory_skills is not None and job.preferred_skills is not None
        else (_ZERO, _ONE)
    )
    mandatory_skills = tuple(item for item in skills if item.mandatory)

    experience_bounds = (_ZERO, _ONE)
    gap = None
    hard_failures: list[str] = []
    if minimum is not None and evidence.total_years is not None:
        relevant = _relevant_years(job.job_title, evidence, reviewed_comparisons)
        if relevant > evidence.total_years:
            raise MatchError(
                "Verified relevant employment exceeds verified total experience"
            )
        if minimum == 0:
            experience_bounds = (_ONE, _ONE)
        else:
            experience_bounds = (
                min(relevant / minimum, _ONE),
                min(evidence.total_years / minimum, _ONE),
            )
        if evidence.total_years < minimum:
            gap = "Verified total experience is below the job's stated minimum."
            if reviewed_experience is not None:
                hard_failures.append(
                    "Verified total experience is below the reviewed mandatory minimum."
                )
        elif relevant < minimum:
            gap = (
                "Verified relevant experience is insufficient or "
                "incompletely documented."
            )
    else:
        gap = "Experience requirement or verified total experience is unknown."

    responsibilities: list[RequirementMatch] = []
    for requirement in job.responsibilities or ():
        status, candidate = _relation(
            requirement,
            evidence.responsibilities,
            "responsibilities",
            reviewed_comparisons,
        )
        responsibilities.append(
            RequirementMatch.model_validate(
                {
                    "requirement": requirement,
                    "status": status,
                    "candidate_evidence": candidate,
                }
            )
        )
    role_candidates = evidence.target_titles or tuple(
        item.job_title for item in evidence.employment if item.job_title
    )
    role_bounds = (_ZERO, _ONE)
    role_match = None
    if job.job_title:
        status, candidate = _relation(
            job.job_title, role_candidates, "role", reviewed_comparisons
        )
        role_match = RequirementMatch.model_validate(
            {
                "requirement": job.job_title,
                "status": status,
                "candidate_evidence": candidate,
            }
        )
        role_bounds = _bounds(status)
        if status == "missing" and evidence.target_titles:
            role_bounds = (_ZERO, _ZERO)

    location_bounds, location_explanation = _location_bounds(job, evidence)
    education_gaps: list[str] = []
    education_bounds: list[tuple[Decimal, Decimal]] = []
    education_matches: list[RequirementMatch] = []
    for requirement in job.education_requirements or ():
        status, candidate = _relation(
            requirement, evidence.education, "education", reviewed_comparisons
        )
        education_bounds.append(_bounds(status))
        education_matches.append(
            RequirementMatch.model_validate(
                {
                    "requirement": requirement,
                    "status": status,
                    "candidate_evidence": candidate,
                }
            )
        )
        if status != "exact":
            education_gaps.append(f"Education requirement needs review: {requirement}")

    raw_dimensions = {
        "technical_skills": (
            skill_bounds,
            weights.technical_skills,
            "Verified skill evidence.",
        ),
        "relevant_experience": (
            experience_bounds,
            weights.relevant_experience,
            gap or "Verified relevant experience meets the stated minimum.",
        ),
        "responsibilities": (
            _mean_bounds([_bounds(item.status) for item in responsibilities]),
            weights.responsibilities,
            "Comparison uses only verified employment responsibilities.",
        ),
        "role_alignment": (
            role_bounds,
            weights.role_alignment,
            "Comparison uses verified target titles or verified employment titles.",
        ),
        "location_work_preferences": (
            location_bounds,
            weights.location_work_preferences,
            location_explanation,
        ),
        "education": (
            _mean_bounds(education_bounds),
            weights.education,
            "Education matches require verified qualifications.",
        ),
    }
    minimum_score = sum(
        (bounds[0] * weight for bounds, weight, _ in raw_dimensions.values()), _ZERO
    )
    maximum_score = sum(
        (bounds[1] * weight for bounds, weight, _ in raw_dimensions.values()), _ZERO
    )

    def rounded(value: Decimal) -> Decimal:
        return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    score = rounded(minimum_score)
    possible_score = rounded(maximum_score)
    coverage = rounded(Decimal(100) - (maximum_score - minimum_score))
    dimensions = {
        name: DimensionScore(
            weight=weight,
            minimum_points=rounded(bounds[0] * weight),
            maximum_points=rounded(bounds[1] * weight),
            explanation=explanation,
        )
        for name, (bounds, weight, explanation) in raw_dimensions.items()
    }
    reasons = [
        "Score is a lower bound based only on verified profile evidence.",
        "The AI-extracted job requirements require human review.",
    ]
    unresolved_mandatory = job.mandatory_skills is None or any(
        item.status != "exact" for item in mandatory_skills
    )
    if hard_failures:
        recommendation = "ineligible"
        reasons.extend(hard_failures)
    elif unresolved_mandatory or coverage < Decimal(70):
        recommendation = "review"
        reasons.append("Mandatory skills or sufficient matching evidence need review.")
    elif score >= Decimal(80):
        recommendation = "strong"
        reasons.append("The verified-evidence lower bound is at least 80.")
    elif score >= Decimal(60):
        recommendation = "moderate"
        reasons.append("The verified-evidence lower bound is between 60 and 80.")
    else:
        recommendation = "weak"
        reasons.append("The verified-evidence lower bound is below 60.")
    return MatchAnalysis.model_validate(
        {
            "schema_version": 2 if job_fingerprint is not None else 1,
            "stable_job_id": saved.stable_job_id,
            "jd_analysis_fingerprint": saved.input_fingerprint,
            "profile_fingerprint": _profile_fingerprint(evidence),
            "job_fingerprint": job_fingerprint,
            "jd_fingerprint": matching_jd_fingerprint(saved),
            "matching_config_fingerprint": matching_config_fingerprint(weights),
            "evaluated_at": datetime.now(timezone.utc),
            "weights": weights,
            "score": score,
            "possible_score": possible_score,
            "coverage": coverage,
            "recommendation": recommendation,
            "explanations": reasons,
            "hard_failures": hard_failures,
            "skills": skills,
            "mandatory_skills": mandatory_skills,
            "responsibilities": responsibilities,
            "education_matches": education_matches,
            "role_match": role_match,
            "experience_gap": gap,
            "location_compatibility": location_explanation,
            "education_gaps": education_gaps,
            "dimensions": dimensions,
        }
    )


def load_match(path: Path) -> MatchAnalysis:
    try:
        return MatchAnalysis.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise MatchError("Saved match analysis is malformed") from exc


def load_current_match(
    store: JobDescriptionStore, identifier: str, profile: CandidateProfile
) -> MatchAnalysis:
    stored = store.load(identifier)
    saved = load_current_analysis(store, identifier)
    result = load_match(stored.directory / "match_analysis.json")
    fingerprint = matching_config_fingerprint(current_match_weights())
    if (
        result.schema_version != 2
        or result.stable_job_id != identifier
        or result.jd_analysis_fingerprint != saved.input_fingerprint
        or result.job_fingerprint != matching_job_fingerprint(stored)
        or result.jd_fingerprint != matching_jd_fingerprint(saved)
        or result.profile_fingerprint != matching_profile_fingerprint(profile)
        or result.matching_config_fingerprint != fingerprint
        or matching_config_fingerprint(result.weights) != fingerprint
    ):
        raise MatchError("Match analysis is stale; explicitly refresh it")
    return result


def match_job(
    store: JobDescriptionStore,
    identifier: str,
    profile: CandidateProfile,
    *,
    weights: MatchWeights | None = None,
    reviewed_experience: ReviewedExperienceRequirement | None = None,
    reviewed_comparisons: tuple[ReviewedComparison, ...] = (),
    refresh: bool = False,
) -> MatchAnalysis:
    configured_weights = current_match_weights()
    if weights is not None and weights != configured_weights:
        raise MatchError("Match weights must match the current configuration")
    saved = load_current_analysis(store, identifier)
    stored = store.load(identifier)
    result = match_candidate(
        profile,
        saved,
        weights=configured_weights,
        reviewed_experience=reviewed_experience,
        reviewed_comparisons=reviewed_comparisons,
        job_fingerprint=matching_job_fingerprint(stored),
    )
    path = stored.directory / "match_analysis.json"
    if path.exists():
        existing = load_match(path)
        if existing.stable_job_id != identifier:
            raise MatchError("Saved match belongs to a different job")
        if not refresh:
            raise FileExistsError(
                "Match analysis exists; explicitly refresh to replace it"
            )
    current = load_current_analysis(store, identifier)
    if (
        matching_config_fingerprint(current_match_weights())
        != result.matching_config_fingerprint
        or matching_job_fingerprint(store.load(identifier)) != result.job_fingerprint
        or current.input_fingerprint != result.jd_analysis_fingerprint
        or matching_jd_fingerprint(current) != result.jd_fingerprint
    ):
        raise MatchError("Match inputs changed during calculation; try again")
    write_versioned(
        path,
        (result.model_dump_json(indent=2) + "\n").encode("utf-8"),
        replace=path.exists(),
        history_directory="match_history",
    )
    return result
