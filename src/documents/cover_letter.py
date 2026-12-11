from pydantic import BaseModel, ConfigDict, model_validator

from src.discovery.job_sources import NonEmptyText
from src.documents.latex_renderer import escape_latex
from src.intelligence.jd_models import JDAnalysis
from src.profile.models import CandidateProfile


class CoverLetterError(Exception):
    """Cover-letter evidence is incomplete or inconsistent."""


class CoverEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    responsibility: NonEmptyText
    job_excerpt: NonEmptyText


class CoverSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence: tuple[CoverEvidence, ...]

    @model_validator(mode="after")
    def validate_evidence(self) -> "CoverSelection":
        if not 1 <= len(self.evidence) <= 3:
            raise ValueError("Select one to three relevant experience examples")
        if len(
            set((item.responsibility, item.job_excerpt) for item in self.evidence)
        ) != len(self.evidence):
            raise ValueError("Duplicate evidence is not allowed")
        return self


def render_cover_letter(
    profile: CandidateProfile,
    analysis: JDAnalysis,
    *,
    title: str,
    company: str,
    selection: CoverSelection,
) -> tuple[str, tuple[str, ...]]:
    try:
        CoverSelection.model_validate_json(selection.model_dump_json())
    except ValueError as exc:
        raise CoverLetterError("Cover-letter selection is malformed") from exc
    if not title.strip() or not company.strip():
        raise CoverLetterError("A job title and employer name are required")
    responsibilities = {
        duty
        for job in profile.employment_history
        if job.verified
        for duty in job.value.responsibilities
    }
    job_excerpts = {
        item
        for field in (
            analysis.mandatory_skills,
            analysis.preferred_skills,
            analysis.technical_requirements,
            analysis.responsibilities,
            analysis.key_evaluation_criteria,
        )
        for item in field or ()
    }
    for item in selection.evidence:
        if (
            item.responsibility not in responsibilities
            or item.job_excerpt not in job_excerpts
        ):
            raise CoverLetterError(
                "Cover letter must cite verified experience and JD excerpts"
            )

    name = profile.personal.full_name
    signature = name.value if name is not None and name.verified else None
    prose = [
        "Dear Hiring Team,",
        f"I am applying for the {title} role at {company}.",
        "The following experience relates to the role:",
        *(
            f"The posting mentions {item.job_excerpt}; "
            f"my experience: {item.responsibility}"
            for item in selection.evidence
        ),
        "Thank you for considering my application.",
        "Sincerely,",
        *([signature] if signature else []),
    ]
    if len(" ".join(prose).split()) > 250:
        raise CoverLetterError(
            "Selected evidence exceeds the 250-word cover-letter limit"
        )

    lines = [
        r"\documentclass[10pt]{article}",
        r"\usepackage[margin=0.75in]{geometry}",
        r"\usepackage[T1]{fontenc}",
        r"\pagestyle{empty}",
        r"\setlength{\parindent}{0pt}",
        r"\setlength{\parskip}{8pt}",
        r"\begin{document}",
        escape_latex(prose[0]) + r"\\",
        escape_latex(prose[1]),
        escape_latex(prose[2]),
        r"\begin{itemize}",
    ]
    for item in selection.evidence:
        lines.append(
            r"\item The posting mentions "
            + escape_latex(item.job_excerpt)
            + "; my experience: "
            + escape_latex(item.responsibility)
        )
    lines += [
        r"\end{itemize}",
        escape_latex("Thank you for considering my application."),
        escape_latex("Sincerely,") + r"\\",
    ]
    if signature:
        lines.append(escape_latex(signature))
    lines.append(r"\end{document}")
    expected = (title, company) + tuple(
        text
        for item in selection.evidence
        for text in (item.job_excerpt, item.responsibility)
    )
    return "\n".join(lines) + "\n", expected
