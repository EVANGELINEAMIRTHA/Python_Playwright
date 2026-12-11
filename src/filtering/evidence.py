from collections import defaultdict
from decimal import Decimal
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    ValidationError,
    model_validator,
)

from src.database.models import ApplicationEvent, JobRecord
from src.filtering.models import EligibilityFacts, FactName, FactProvenance

ReviewedFactName = Literal[
    "minimum_experience_years",
    "work_mode",
    "employment_type",
    "employer_verified",
    "url_valid",
]


class EvidenceError(ValueError):
    """Recorded eligibility evidence is invalid."""


class VacancyReview(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: Literal["open", "closed", "unknown"]
    evidence: str = Field(min_length=1, max_length=2000)
    metadata_sha256: str
    listing_state: str
    last_seen_at: str | None


class FactReview(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    field: ReviewedFactName
    state: Literal["verified", "unknown", "inferred", "rejected"]
    value: Decimal | StrictBool | str | None
    source: str = Field(min_length=1, max_length=200)
    evidence: str = Field(min_length=1, max_length=2000)
    metadata_sha256: str
    resolve_conflict: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def validate_value(self) -> "FactReview":
        if not self.source.strip() or not self.evidence.strip():
            raise ValueError("Source and evidence are required")
        if self.state == "verified" and self.value is None:
            raise ValueError("Verified facts require a value")
        if self.state == "unknown" and self.value is not None:
            raise ValueError("Unknown facts cannot have a value")
        if self.value is not None:
            EligibilityFacts.model_validate({self.field: self.value})
        return self


def reviewed_facts(job: JobRecord, events: list[ApplicationEvent]) -> EligibilityFacts:
    reviews: dict[str, dict[str, tuple[int, FactReview]]] = defaultdict(dict)
    stale: dict[str, tuple[int, FactReview]] = {}
    vacancy: VacancyReview | None = None
    vacancy_event_id: int | None = None
    for event in sorted(events, key=lambda item: item.id):
        if event.event_type not in {"eligibility_review", "vacancy_review"}:
            continue
        if event.details is None:
            raise EvidenceError("Eligibility review has no details")
        try:
            if event.event_type == "vacancy_review":
                vacancy = VacancyReview.model_validate_json(event.details)
                vacancy_event_id = event.id
                continue
            review = FactReview.model_validate_json(event.details)
        except ValidationError as exc:
            raise EvidenceError("Recorded eligibility review is invalid") from exc
        if review.metadata_sha256 != job.metadata_sha256:
            stale[review.field] = (event.id, review)
            continue
        if review.resolve_conflict:
            reviews[review.field].clear()
        reviews[review.field][review.source] = (event.id, review)

    values: dict[str, object] = {}
    provenance: dict[FactName, FactProvenance] = {}
    for field in (
        "minimum_experience_years",
        "work_mode",
        "employment_type",
        "employer_verified",
        "url_valid",
    ):
        ordered = sorted(reviews[field].values())
        records = [review for _, review in ordered]
        verified = [item for item in records if item.state == "verified"]
        normalized = {
            getattr(EligibilityFacts.model_validate({field: item.value}), field)
            for item in verified
        }
        name: FactName = field
        if len(normalized) > 1:
            provenance[name] = FactProvenance(
                state="unknown",
                source="conflict",
                evidence="Conflicting reviewed sources",
                event_ids=tuple(event_id for event_id, _ in ordered),
            )
        elif verified:
            latest = verified[-1]
            values[field] = latest.value
            provenance[name] = FactProvenance(
                state="verified",
                source=latest.source,
                evidence=latest.evidence,
                reviewed=True,
                event_ids=tuple(
                    event_id for event_id, item in ordered if item.state == "verified"
                ),
            )
        elif records:
            latest = records[-1]
            values[field] = latest.value
            provenance[name] = FactProvenance(
                state=latest.state,
                source=latest.source,
                evidence=latest.evidence,
                reviewed=latest.state == "unknown",
                event_ids=(ordered[-1][0],),
            )
        elif field in stale:
            event_id, previous = stale[field]
            provenance[name] = FactProvenance(
                state="rejected",
                source=previous.source,
                evidence="Previous review is stale; review again",
                event_ids=(event_id,),
            )
    if vacancy is not None:
        current = (
            vacancy.metadata_sha256 == job.metadata_sha256
            and vacancy.listing_state == job.vacancy_state
            and vacancy.last_seen_at == job.last_seen_at
        )
        if current and vacancy.evidence.strip():
            if vacancy.decision != "unknown":
                values["vacancy_open"] = vacancy.decision == "open"
            provenance["vacancy_open"] = FactProvenance(
                state="unknown" if vacancy.decision == "unknown" else "verified",
                source="vacancy review",
                evidence=vacancy.evidence,
                reviewed=True,
                event_ids=(vacancy_event_id,) if vacancy_event_id is not None else (),
            )
        else:
            provenance["vacancy_open"] = FactProvenance(
                state="rejected",
                source="vacancy review",
                evidence="Review is stale",
                event_ids=(vacancy_event_id,) if vacancy_event_id is not None else (),
            )
    values["provenance"] = provenance
    return EligibilityFacts.model_validate(values)
