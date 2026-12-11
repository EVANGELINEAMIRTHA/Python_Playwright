from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

import yaml  # type: ignore[import-untyped]
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from src.discovery.job_sources import NonEmptyText
from src.extraction.job_descriptions import Digest

Percent = Annotated[Decimal, Field(ge=0, le=100, allow_inf_nan=False)]
Years = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
Category = Literal["skills", "responsibilities", "role", "education"]
DEFAULT_MATCH_WEIGHTS = Path(__file__).resolve().parents[2] / "config" / "matching.yaml"


class MatchWeights(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    technical_skills: Percent = Decimal("30")
    relevant_experience: Percent = Decimal("25")
    responsibilities: Percent = Decimal("15")
    role_alignment: Percent = Decimal("15")
    location_work_preferences: Percent = Decimal("10")
    education: Percent = Decimal("5")

    @model_validator(mode="after")
    def sum_to_100(self) -> "MatchWeights":
        if sum(self.__dict__.values(), Decimal(0)) != Decimal(100):
            raise ValueError("Match weights must sum to 100")
        return self


def load_match_weights(path: Path) -> MatchWeights:
    with path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict):
        raise ValueError("Match weights must be a YAML mapping")
    return MatchWeights.model_validate(data)


def current_match_weights() -> MatchWeights:
    return load_match_weights(DEFAULT_MATCH_WEIGHTS)


class ReviewedExperienceRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    analysis_fingerprint: Digest
    minimum_years: Years
    evidence: NonEmptyText


class SemanticSuggestion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    category: Category
    requirement: NonEmptyText
    candidate_evidence: NonEmptyText
    explanation: NonEmptyText


class SemanticSuggestions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    suggestions: tuple[SemanticSuggestion, ...]


class ReviewedComparison(SemanticSuggestion):
    analysis_fingerprint: Digest


class SkillMatch(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement: NonEmptyText
    mandatory: bool
    status: Literal["exact", "partial", "missing"]
    candidate_evidence: str | None
    explanation: NonEmptyText


class RequirementMatch(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement: NonEmptyText
    status: Literal["exact", "partial", "missing"]
    candidate_evidence: str | None


class DimensionScore(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    weight: Percent
    minimum_points: Percent
    maximum_points: Percent
    explanation: NonEmptyText


class MatchAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1, 2] = 2
    stable_job_id: Digest
    jd_analysis_fingerprint: Digest
    profile_fingerprint: Digest
    job_fingerprint: Digest | None = None
    jd_fingerprint: Digest | None = None
    matching_config_fingerprint: Digest | None = None
    evaluated_at: AwareDatetime
    weights: MatchWeights
    score: Percent
    possible_score: Percent
    coverage: Percent
    recommendation: Literal["strong", "moderate", "weak", "review", "ineligible"]
    requires_review: Literal[True] = True
    explanations: tuple[NonEmptyText, ...]
    hard_failures: tuple[NonEmptyText, ...]
    skills: tuple[SkillMatch, ...]
    mandatory_skills: tuple[SkillMatch, ...]
    responsibilities: tuple[RequirementMatch, ...]
    education_matches: tuple[RequirementMatch, ...]
    role_match: RequirementMatch | None
    experience_gap: str | None
    location_compatibility: NonEmptyText
    education_gaps: tuple[NonEmptyText, ...]
    dimensions: dict[str, DimensionScore]

    @model_validator(mode="after")
    def validate_scores(self) -> "MatchAnalysis":
        if self.schema_version == 2 and (
            self.job_fingerprint is None
            or self.jd_fingerprint is None
            or self.matching_config_fingerprint is None
        ):
            raise ValueError("Current matches require all input fingerprints")
        if self.score > self.possible_score:
            raise ValueError("Minimum score cannot exceed possible score")
        if not self.explanations:
            raise ValueError("A recommendation requires an explanation")
        if (self.recommendation == "ineligible") != bool(self.hard_failures):
            raise ValueError("Hard failures and ineligible recommendation must agree")
        return self
