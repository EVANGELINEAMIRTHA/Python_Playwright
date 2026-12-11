from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from src.discovery.job_sources import NonEmptyText
from src.extraction.job_descriptions import DescriptionStatus, Digest


class JDAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    job_title: str | None
    company: str | None
    location: str | None
    experience_range: str | None
    mandatory_skills: tuple[str, ...] | None
    preferred_skills: tuple[str, ...] | None
    technical_requirements: tuple[str, ...] | None
    responsibilities: tuple[str, ...] | None
    education_requirements: tuple[str, ...] | None
    certifications: tuple[str, ...] | None
    seniority: str | None
    employment_type: str | None
    work_arrangement: str | None
    salary_information: str | None
    key_evaluation_criteria: tuple[str, ...] | None

    @model_validator(mode="after")
    def reject_empty_values(self) -> "JDAnalysis":
        for value in self.__dict__.values():
            if isinstance(value, str) and not value.strip():
                raise ValueError("Use null for an unknown field, not an empty string")
            if isinstance(value, tuple) and (
                not value or any(not item.strip() for item in value)
            ):
                raise ValueError(
                    "Use null for unknown lists; list entries must be nonempty"
                )
        return self


class AnalyzerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: NonEmptyText = "gpt-4o-mini"
    max_input_characters: Annotated[int, Field(strict=True, gt=0)] = 30000
    max_output_tokens: Annotated[int, Field(strict=True, gt=0)] = 2000
    timeout_seconds: Annotated[float, Field(gt=0, le=120, allow_inf_nan=False)] = 30.0


class TokenUsage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    input_tokens: Annotated[int, Field(strict=True, ge=0)]
    output_tokens: Annotated[int, Field(strict=True, ge=0)]
    total_tokens: Annotated[int, Field(strict=True, ge=0)]


class SavedAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    requires_review: Literal[True] = True
    input_fingerprint: Digest
    stable_job_id: Digest
    description_sha256: Digest
    description_status: DescriptionStatus
    prompt_version: NonEmptyText
    settings: AnalyzerSettings
    model_used: NonEmptyText
    analyzed_at: AwareDatetime
    usage: TokenUsage | None
    analysis: JDAnalysis
