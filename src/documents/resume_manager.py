import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from src.documents.latex_renderer import ResumeSection, render_resume
from src.profile.models import CandidateProfile

MASTER_DIR = Path(__file__).resolve().parents[2] / "data" / "master_profile"
MASTER_RESUME = MASTER_DIR / "master_resume.tex"
VERSIONS_DIR = MASTER_DIR / "resume_versions"


def _save_version(content: bytes, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = directory / f"resume_{timestamp}_{uuid4().hex[:8]}.tex"
    fd, temporary_name = tempfile.mkstemp(
        prefix=".resume-", suffix=".tmp", dir=directory
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def snapshot_master(
    master: Path = MASTER_RESUME, *, directory: Path = VERSIONS_DIR
) -> Path:
    return _save_version(master.read_bytes(), directory)


def generate_profile_draft(
    profile: CandidateProfile,
    sections: tuple[ResumeSection, ...],
    *,
    directory: Path = VERSIONS_DIR,
) -> Path:
    return _save_version(render_resume(profile, sections).encode("utf-8"), directory)
