from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

import yaml  # type: ignore[import-untyped]
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from src.discovery.job_sources import DiscoveredJob, NonEmptyText
from src.extraction.job_descriptions import stable_job_id

Years = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
WorkMode = Literal["remote", "hybrid", "onsite"]
FactName = Literal[
    "minimum_experience_years",
    "work_mode",
    "employment_type",
    "vacancy_open",
    "employer_verified",
    "url_valid",
]
FACT_NAMES: tuple[FactName, ...] = (
    "minimum_experience_years",
    "work_mode",
    "employment_type",
    "vacancy_open",
    "employer_verified",
    "url_valid",
)
DEFAULT_FILTER_CONFIG = (
    Path(__file__).resolve().parents[2] / "config" / "job_preferences.yaml"
)


class FilterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    title_include: tuple[NonEmptyText, ...] = ()
    title_exclude: tuple[NonEmptyText, ...] = ()
    target_roles: tuple[NonEmptyText, ...] = ()
    max_required_experience_years: Years | None = None
    preferred_locations: tuple[NonEmptyText, ...] = ()
    preferred_work_modes: tuple[WorkMode, ...] = ()
    employment_types: tuple[NonEmptyText, ...] = ()
    max_posting_age_days: Annotated[int, Field(strict=True, ge=0)] | None = None
    require_open_vacancy: Annotated[bool, Field(strict=True)] = True
    require_verified_employer: Annotated[bool, Field(strict=True)] = True
    require_verified_url: Annotated[bool, Field(strict=True)] = True


def load_filter_config(path: Path) -> FilterConfig:
    with path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict):
        raise ValueError("Filter configuration must be a YAML mapping")
    return FilterConfig.model_validate(data)


class FactProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    state: Literal["verified", "unknown", "inferred", "rejected"]
    source: NonEmptyText
    evidence: NonEmptyText
    reviewed: bool = Field(default=False, strict=True)
    event_ids: tuple[int, ...] = ()


class EligibilityFacts(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    minimum_experience_years: Years | None = None
    work_mode: WorkMode | None = None
    employment_type: NonEmptyText | None = None
    vacancy_open: Annotated[bool, Field(strict=True)] | None = None
    employer_verified: Annotated[bool, Field(strict=True)] | None = None
    url_valid: Annotated[bool, Field(strict=True)] | None = None
    provenance: dict[FactName, FactProvenance] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_provenance(self) -> "EligibilityFacts":
        for field, proof in self.provenance.items():
            if proof.state == "verified" and getattr(self, field) is None:
                raise ValueError(f"Verified {field} requires a value")
        return self

    def verified_only(self) -> "EligibilityFacts":
        return self.model_copy(
            update={
                field: None
                for field in FACT_NAMES
                if field not in self.provenance
                or self.provenance[field].state != "verified"
            }
        )

    def with_unknown_provenance(self) -> "EligibilityFacts":
        provenance = dict(self.provenance)
        for field in FACT_NAMES:
            if field not in provenance:
                has_value = getattr(self, field) is not None
                provenance[field] = FactProvenance(
                    state="inferred" if has_value else "unknown",
                    source="unverified input" if has_value else "no evidence",
                    evidence="No reviewed or verified evidence available",
                )
        return self.model_copy(update={"provenance": provenance})


class JobCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    job: DiscoveredJob
    facts: EligibilityFacts = Field(default_factory=EligibilityFacts)
    active_application: bool = Field(default=False, strict=True)


class Reason(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: NonEmptyText
    explanation: NonEmptyText
    disposition: Literal["rejected", "review", "archived"]
    category: Literal["hard", "preference", "verification", "duplicate"] = "hard"


class EligibilityDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["eligible", "review", "rejected"]
    reasons: tuple[Reason, ...] = ()
    facts: EligibilityFacts = Field(default_factory=EligibilityFacts)


class DuplicateDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["unique", "review", "archived"]
    related_index: int | None = None
    reason: Reason | None = None


class JobEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stable_id: NonEmptyText
    job: DiscoveredJob
    facts: EligibilityFacts
    status: Literal["eligible", "review", "rejected", "archived"]
    reasons: tuple[Reason, ...]
    related_job_index: Annotated[int, Field(strict=True, ge=0)] | None = None

    @model_validator(mode="after")
    def validate_evaluation(self) -> "JobEvaluation":
        if self.stable_id != stable_job_id(self.job):
            raise ValueError("Evaluation ID does not match the job")
        if (
            self.job.description_source is not None
            or self.job.description_text is not None
        ):
            raise ValueError("Job descriptions do not belong in evaluation reports")
        if self.status != "eligible" and not any(
            reason.disposition == self.status for reason in self.reasons
        ):
            raise ValueError("Non-eligible evaluations require a matching reason")
        if self.status == "archived" and self.related_job_index is None:
            raise ValueError("An archived job must identify its duplicate")
        return self


class EvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    evaluated_at: AwareDatetime
    config: FilterConfig
    jobs: tuple[JobEvaluation, ...]

    @model_validator(mode="after")
    def validate_references(self) -> "EvaluationReport":
        for index, result in enumerate(self.jobs):
            related = result.related_job_index
            if related is not None and (related >= len(self.jobs) or related == index):
                raise ValueError("Related job index must refer to another report entry")
        return self


def require_aware(value: datetime) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Evaluation time must include a timezone")
