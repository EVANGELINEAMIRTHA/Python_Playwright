"""Read-only retrieval of a reviewed Greenhouse job's application form."""

import re
from typing import Annotated, Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.discovery.scheduler import ScheduleConfig
from src.extraction.job_descriptions import JobDescriptionStore

_MAX_FORM_BYTES = 2 * 1024 * 1024


class GreenhouseFormError(Exception):
    """The application form could not be retrieved safely."""


class GreenhouseForm(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    id: Annotated[int, Field(strict=True, gt=0)]
    questions: list[dict[str, Any]]


def fetch_application_form(
    store: JobDescriptionStore,
    identifier: str,
    schedule: ScheduleConfig,
    *,
    access_confirmed: bool,
    client: httpx.Client | None = None,
) -> GreenhouseForm:
    """Fetch form metadata only; never send candidate data or submit an application."""
    if access_confirmed is not True:
        raise GreenhouseFormError("Confirm permission to fetch this application form")
    job = store.load(identifier).metadata.job
    if job.source != "greenhouse":
        raise GreenhouseFormError("Only Greenhouse application forms are supported")
    if not any(board.token == job.source_instance for board in schedule.boards):
        raise GreenhouseFormError("The Greenhouse board has not been access-reviewed")
    if not re.fullmatch(r"[1-9][0-9]*", job.source_job_id, flags=re.ASCII):
        raise GreenhouseFormError("Invalid Greenhouse job post ID")
    url = (
        "https://boards-api.greenhouse.io/v1/boards/"
        f"{job.source_instance}/jobs/{job.source_job_id}"
    )

    def request(http: httpx.Client) -> GreenhouseForm:
        try:
            with http.stream(
                "GET",
                url,
                params={"questions": "true"},
                follow_redirects=False,
                timeout=15.0,
            ) as response:
                if response.status_code != 200:
                    raise GreenhouseFormError(
                        f"Greenhouse form request failed (HTTP {response.status_code})"
                    )
                body = bytearray()
                for chunk in response.iter_bytes():
                    body.extend(chunk)
                    if len(body) > _MAX_FORM_BYTES:
                        raise GreenhouseFormError(
                            "Greenhouse form response is too large"
                        )
        except httpx.HTTPError as exc:
            raise GreenhouseFormError("Greenhouse form request failed") from exc
        try:
            form = GreenhouseForm.model_validate_json(body)
        except ValidationError as exc:
            raise GreenhouseFormError(
                "Greenhouse returned an invalid application form"
            ) from exc
        if str(form.id) != job.source_job_id:
            raise GreenhouseFormError("Greenhouse returned a different job post")
        return form

    if client is not None:
        return request(client)
    with httpx.Client(
        trust_env=False, headers={"User-Agent": "CareerPilotAI/0.1"}
    ) as http:
        return request(http)
