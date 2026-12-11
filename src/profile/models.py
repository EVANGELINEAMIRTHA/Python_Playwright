from decimal import Decimal
from typing import Annotated, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

T = TypeVar("T")
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Month = Annotated[str, StringConstraints(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")]
NonNegativeInt = Annotated[int, Field(strict=True, ge=0)]
NonNegativeDecimal = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]


class ProfileModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Fact(ProfileModel, Generic[T]):
    value: T
    verified: bool = Field(default=False, strict=True)


class PersonalInformation(ProfileModel):
    full_name: Fact[Text] | None = None
    email: Fact[Text] | None = None
    phone: Fact[Text] | None = None
    location: Fact[Text] | None = None
    linkedin_url: Fact[Text] | None = None
    other_contact: list[Fact[Text]] = Field(default_factory=list)


class Education(ProfileModel):
    qualification: Text
    institution: Text | None = None
    field_of_study: Text | None = None
    completion_month: Month | None = None


class Employment(ProfileModel):
    employer: Text
    job_title: Text | None = None
    start_month: Month | None = None
    end_month: Month | None = None
    responsibilities: list[Text] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_dates(self) -> "Employment":
        if self.start_month and self.end_month and self.end_month < self.start_month:
            raise ValueError("end_month cannot be earlier than start_month")
        return self


class Project(ProfileModel):
    name: Text
    description: Text | None = None
    contributions: list[Text] = Field(default_factory=list)


class Achievement(ProfileModel):
    description: Text
    metric: Text | None = None


class Certification(ProfileModel):
    name: Text
    issuer: Text | None = None
    earned_month: Month | None = None


class SalaryExpectation(ProfileModel):
    amount: NonNegativeDecimal
    currency: Text | None = None
    period: Literal["hour", "month", "year"] | None = None


class CandidateProfile(ProfileModel):
    schema_version: Literal[1] = 1
    personal: PersonalInformation = Field(default_factory=PersonalInformation)
    education: list[Fact[Education]] = Field(default_factory=list)
    employment_history: list[Fact[Employment]] = Field(default_factory=list)
    technical_skills: list[Fact[Text]] = Field(default_factory=list)
    automation_frameworks: list[Fact[Text]] = Field(default_factory=list)
    programming_languages: list[Fact[Text]] = Field(default_factory=list)
    projects: list[Fact[Project]] = Field(default_factory=list)
    achievements: list[Fact[Achievement]] = Field(default_factory=list)
    certifications: list[Fact[Certification]] = Field(default_factory=list)
    experience_years: Fact[NonNegativeDecimal] | None = None
    preferred_locations: list[Fact[Text]] = Field(default_factory=list)
    preferred_work_modes: list[Fact[Literal["remote", "hybrid", "onsite"]]] = Field(
        default_factory=list
    )
    target_job_titles: list[Fact[Text]] = Field(default_factory=list)
    salary_expectation: Fact[SalaryExpectation] | None = None
    notice_period_days: Fact[NonNegativeInt] | None = None
