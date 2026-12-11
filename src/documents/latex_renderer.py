import re
from enum import Enum
from pathlib import Path

from src.profile.models import CandidateProfile, Fact

DEFAULT_TEMPLATE = (
    Path(__file__).resolve().parents[2] / "templates" / "resume_template.tex"
)


class ResumeSection(str, Enum):
    EXPERIENCE = "experience"
    EDUCATION = "education"
    SKILLS = "skills"
    ACHIEVEMENTS = "achievements"


DEFAULT_SECTIONS = tuple(ResumeSection)

_ESCAPES = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "_": r"\_",
    "%": r"\%",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def escape_latex(text: str) -> str:
    result: list[str] = []
    for character in text:
        if character in "\r\n\t":
            result.append(" ")
        elif ord(character) < 32 or ord(character) == 127:
            raise ValueError("Text contains an unsupported control character")
        else:
            result.append(_ESCAPES.get(character, character))
    return "".join(result)


def _verified(fact: Fact[str] | None) -> str | None:
    return fact.value if fact is not None and fact.verified else None


def _header(profile: CandidateProfile) -> str:
    personal = profile.personal
    name = _verified(personal.full_name)
    contacts = [
        _verified(personal.email),
        _verified(personal.phone),
        _verified(personal.location),
        _verified(personal.linkedin_url),
        *(_verified(fact) for fact in personal.other_contact),
    ]
    contact_text = " | ".join(escape_latex(value) for value in contacts if value)
    return "\n".join(
        [
            r"\begin{center}",
            r"{\Large\textbf{"
            + (escape_latex(name) if name else "[Your name]")
            + r"}}\\",
            r"\relax " + (contact_text or "[Your verified contact details]"),
            r"\end{center}",
        ]
    )


def _experience(profile: CandidateProfile) -> list[str]:
    lines: list[str] = []
    for fact in profile.employment_history:
        if not fact.verified:
            continue
        job = fact.value
        heading = [job.job_title, job.employer]
        lines.append(
            r"\textbf{" + " -- ".join(escape_latex(x) for x in heading if x) + r"}\\"
        )
        dates = " -- ".join(
            escape_latex(x) for x in (job.start_month, job.end_month) if x
        )
        if dates:
            lines.append(dates + r"\\")
        if job.responsibilities:
            lines.append(r"\begin{itemize}")
            lines.extend(
                r"\item " + escape_latex(item) for item in job.responsibilities
            )
            lines.append(r"\end{itemize}")
    return lines


def _education(profile: CandidateProfile) -> list[str]:
    lines: list[str] = []
    for fact in profile.education:
        if fact.verified:
            item = fact.value
            parts = (
                item.qualification,
                item.institution,
                item.field_of_study,
                item.completion_month,
            )
            lines.append(
                " -- ".join(escape_latex(part) for part in parts if part) + r"\\"
            )
    return lines


def _skills(profile: CandidateProfile) -> list[str]:
    lines: list[str] = []
    groups = (
        ("Technical skills", profile.technical_skills),
        ("Automation frameworks", profile.automation_frameworks),
        ("Programming languages", profile.programming_languages),
    )
    for label, facts in groups:
        values = [escape_latex(fact.value) for fact in facts if fact.verified]
        if values:
            lines.append(r"\textbf{" + label + ":} " + ", ".join(values) + r"\\")
    return lines


def _achievements(profile: CandidateProfile) -> list[str]:
    lines: list[str] = []
    for fact in profile.achievements:
        if fact.verified:
            achievement = fact.value
            text = escape_latex(achievement.description)
            if achievement.metric:
                text += " (" + escape_latex(achievement.metric) + ")"
            lines.append(r"\item " + text)
    return [r"\begin{itemize}", *lines, r"\end{itemize}"] if lines else []


def render_profile_regions(profile: CandidateProfile) -> dict[str, str]:
    return {
        "EXPERIENCE": "\n".join(_experience(profile)),
        "SKILLS": "\n".join(_skills(profile)),
        "ACHIEVEMENTS": "\n".join(_achievements(profile)),
    }


def render_resume(
    profile: CandidateProfile,
    sections: tuple[ResumeSection, ...] = DEFAULT_SECTIONS,
    *,
    template: Path = DEFAULT_TEMPLATE,
) -> str:
    if len(set(sections)) != len(sections) or any(
        not isinstance(section, ResumeSection) for section in sections
    ):
        raise ValueError("Resume sections must be unique supported section values")
    template_text = template.read_text(encoding="utf-8")
    header_marker = "% CAREERPILOT_HEADER"
    section_marker = "% CAREERPILOT_SECTIONS"
    template_lines = template_text.splitlines()
    if (
        template_lines.count(header_marker) != 1
        or template_lines.count(section_marker) != 1
    ):
        raise ValueError(
            "Resume template must contain each insertion marker exactly once"
        )

    builders = {
        ResumeSection.EXPERIENCE: _experience,
        ResumeSection.EDUCATION: _education,
        ResumeSection.SKILLS: _skills,
        ResumeSection.ACHIEVEMENTS: _achievements,
    }
    blocks: list[str] = []
    for section in sections:
        lines = builders[section](profile)
        if not lines:
            lines = [r"\textit{[Add verified " + section.value + ".]}"]
        blocks.extend([r"\section*{" + section.value.title() + "}", *lines])
    header = _header(profile)
    rendered_sections = "\n".join(blocks)
    return re.sub(
        r"(?m)^% CAREERPILOT_(HEADER|SECTIONS)$",
        lambda match: header if match.group(1) == "HEADER" else rendered_sections,
        template_text,
    )
