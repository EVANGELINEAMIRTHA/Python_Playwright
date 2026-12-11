import hashlib
import json
import os
import re
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Annotated, Iterator

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    StringConstraints,
    model_validator,
)

from src.discovery.job_sources import DiscoveredJob, IncompleteListing, NonEmptyText

DEFAULT_APPLICATIONS_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "applications"
)
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class DescriptionStatus(str, Enum):
    MISSING = "missing"
    UNKNOWN = "unknown"
    INCOMPLETE = "incomplete"
    COMPLETE = "complete"


class RetrievalError(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    occurred_at: AwareDatetime
    message: NonEmptyText


class DescriptionSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sha256: Digest
    retrieved_at: AwareDatetime
    original: bool


class JobMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stable_id: Digest
    job: DiscoveredJob
    description_status: DescriptionStatus
    latest_description_sha256: Digest | None
    descriptions: tuple[DescriptionSnapshot, ...]
    retrieval_errors: tuple[RetrievalError, ...]

    @model_validator(mode="after")
    def validate_record(self) -> "JobMetadata":
        if self.stable_id != stable_job_id(self.job):
            raise ValueError("Stable job ID does not match the source identity")
        if (
            self.job.description_source is not None
            or self.job.description_text is not None
        ):
            raise ValueError("Descriptions must be stored outside metadata")
        hashes = [snapshot.sha256 for snapshot in self.descriptions]
        if len(hashes) != len(set(hashes)):
            raise ValueError("Description snapshots must have distinct hashes")
        if self.descriptions:
            if not self.descriptions[0].original or any(
                item.original for item in self.descriptions[1:]
            ):
                raise ValueError("The first description must be the only original")
            if self.latest_description_sha256 not in hashes:
                raise ValueError("Latest description must refer to a stored snapshot")
        elif self.latest_description_sha256 is not None:
            raise ValueError("Latest description has no stored snapshot")
        if (
            self.description_status != DescriptionStatus.MISSING
            and not self.descriptions
        ):
            raise ValueError("A non-missing description requires a stored snapshot")
        return self


@dataclass(frozen=True)
class StoredJob:
    directory: Path
    metadata: JobMetadata
    original_jd: str | None
    latest_jd: str | None


class JobStorageError(Exception):
    """A stored job cannot be trusted or accessed consistently."""


def stable_job_id(job: DiscoveredJob | IncompleteListing) -> str:
    identity = json.dumps(
        [job.source, job.source_instance, job.source_job_id],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(identity).hexdigest()


def _company_slug(company: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", company.lower()).strip("-")[:40].rstrip("-")
    return slug or "company"


def _status_for_content(
    content: str | None, status: DescriptionStatus
) -> DescriptionStatus:
    if not isinstance(status, DescriptionStatus):
        raise ValueError("Use a DescriptionStatus value")
    if content is None:
        if status not in {DescriptionStatus.UNKNOWN, DescriptionStatus.MISSING}:
            raise ValueError("Cannot assess a description that was not retrieved")
        return DescriptionStatus.MISSING
    if status == DescriptionStatus.MISSING:
        raise ValueError("Retrieved description cannot be marked missing")
    if not content.strip():
        if status == DescriptionStatus.COMPLETE:
            raise ValueError("An empty description cannot be marked complete")
        return DescriptionStatus.INCOMPLETE
    return status


def _write_file(path: Path, data: bytes, *, create: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".job-", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        if create:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _snapshot_path(directory: Path, snapshot: DescriptionSnapshot) -> Path:
    if snapshot.original:
        return directory / "original_jd.md"
    return directory / "jd_versions" / f"{snapshot.sha256}.md"


def _store_snapshot(
    directory: Path, snapshot: DescriptionSnapshot, data: bytes
) -> None:
    path = _snapshot_path(directory, snapshot)
    try:
        _write_file(path, data, create=True)
    except FileExistsError:
        if path.read_bytes() != data:
            raise JobStorageError(f"Existing description conflicts with {path.name}")


class JobDescriptionStore:
    """Store source descriptions and metadata locally; use a single writer."""

    def __init__(self, root: Path = DEFAULT_APPLICATIONS_PATH) -> None:
        self.root = root
        self._directory_snapshot: dict[str, Path] | None = None

    @contextmanager
    def directory_snapshot(self) -> Iterator[None]:
        if self._directory_snapshot is not None:
            raise JobStorageError("A directory snapshot is already active")
        directories: dict[str, Path] = {}
        if self.root.exists():
            for path in self.root.iterdir():
                parts = path.name.rsplit("-", 1)
                identifier = parts[-1]
                if len(parts) == 2 and path.is_dir() and _DIGEST.fullmatch(identifier):
                    if identifier in directories:
                        raise JobStorageError(
                            f"Multiple folders found for job {identifier}"
                        )
                    directories[identifier] = path
        self._directory_snapshot = directories
        try:
            yield
        finally:
            self._directory_snapshot = None

    def _find_directory(self, identifier: str) -> Path:
        if not isinstance(identifier, str) or not _DIGEST.fullmatch(identifier):
            raise ValueError("Invalid stable job ID")
        if self._directory_snapshot is not None:
            directory = self._directory_snapshot.get(identifier)
            if directory is None:
                raise FileNotFoundError(f"Job not found: {identifier}")
            if not directory.is_dir():
                raise JobStorageError(f"Job folder disappeared: {identifier}")
            return directory
        matches = [path for path in self.root.glob(f"*-{identifier}") if path.is_dir()]
        if not matches:
            raise FileNotFoundError(f"Job not found: {identifier}")
        if len(matches) != 1:
            raise JobStorageError(f"Multiple folders found for job {identifier}")
        return matches[0]

    def load(self, identifier: str) -> StoredJob:
        return self._load_directory(self._find_directory(identifier), identifier)

    def _load_directory(self, directory: Path, identifier: str) -> StoredJob:
        metadata = JobMetadata.model_validate_json(
            (directory / "job_metadata.json").read_text(encoding="utf-8")
        )
        if metadata.stable_id != identifier:
            raise JobStorageError("Folder and metadata identify different jobs")
        contents: dict[str, str] = {}
        for snapshot in metadata.descriptions:
            data = _snapshot_path(directory, snapshot).read_bytes()
            if hashlib.sha256(data).hexdigest() != snapshot.sha256:
                raise JobStorageError("Stored job description has changed")
            contents[snapshot.sha256] = data.decode("utf-8")
        original = contents[metadata.descriptions[0].sha256] if contents else None
        latest = (
            contents[metadata.latest_description_sha256]
            if metadata.latest_description_sha256 is not None
            else None
        )
        return StoredJob(directory, metadata, original, latest)

    def create(
        self,
        job: DiscoveredJob,
        *,
        status: DescriptionStatus = DescriptionStatus.UNKNOWN,
        error: RetrievalError | None = None,
    ) -> StoredJob:
        identifier = stable_job_id(job)
        status = _status_for_content(job.description_source, status)
        try:
            self._find_directory(identifier)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError(f"Job already exists: {identifier}")
        self.root.mkdir(parents=True, exist_ok=True)
        directory = self.root / f"{_company_slug(job.company)}-{identifier}"
        directory.mkdir()
        if self._directory_snapshot is not None:
            self._directory_snapshot[identifier] = directory
        metadata = self._updated_metadata(
            directory, job, status, descriptions=(), latest=None, errors=()
        )
        if error is not None:
            metadata = self._add_error(metadata, error)
        self._write_metadata(directory, metadata, create=True)
        return self.load(identifier)

    def update(
        self,
        job: DiscoveredJob,
        *,
        status: DescriptionStatus = DescriptionStatus.UNKNOWN,
        error: RetrievalError | None = None,
    ) -> StoredJob:
        status = _status_for_content(job.description_source, status)
        previous = self.load(stable_job_id(job))
        if job.retrieved_at < previous.metadata.job.retrieved_at:
            raise ValueError("Cannot replace metadata with an older retrieval")
        metadata = self._updated_metadata(
            previous.directory,
            job,
            status,
            descriptions=previous.metadata.descriptions,
            latest=previous.metadata.latest_description_sha256,
            errors=previous.metadata.retrieval_errors,
        )
        if error is not None:
            metadata = self._add_error(metadata, error)
        self._write_metadata(previous.directory, metadata, create=False)
        return self.load(metadata.stable_id)

    def record_error(self, identifier: str, error: RetrievalError) -> StoredJob:
        previous = self.load(identifier)
        metadata = self._add_error(previous.metadata, error)
        self._write_metadata(previous.directory, metadata, create=False)
        return self.load(identifier)

    @staticmethod
    def _add_error(metadata: JobMetadata, error: RetrievalError) -> JobMetadata:
        return JobMetadata.model_validate(
            {
                **metadata.model_dump(),
                "retrieval_errors": (*metadata.retrieval_errors, error),
            }
        )

    @staticmethod
    def _updated_metadata(
        directory: Path,
        job: DiscoveredJob,
        status: DescriptionStatus,
        *,
        descriptions: tuple[DescriptionSnapshot, ...],
        latest: str | None,
        errors: tuple[RetrievalError, ...],
    ) -> JobMetadata:
        if job.description_source is not None:
            data = job.description_source.encode("utf-8")
            digest = hashlib.sha256(data).hexdigest()
            if digest not in {item.sha256 for item in descriptions}:
                snapshot = DescriptionSnapshot(
                    sha256=digest,
                    retrieved_at=job.retrieved_at,
                    original=not descriptions,
                )
                _store_snapshot(directory, snapshot, data)
                descriptions = (*descriptions, snapshot)
            latest = digest
        metadata_job = job.model_copy(
            update={"description_source": None, "description_text": None}
        )
        return JobMetadata(
            stable_id=stable_job_id(job),
            job=metadata_job,
            description_status=status,
            latest_description_sha256=latest,
            descriptions=descriptions,
            retrieval_errors=errors,
        )

    @staticmethod
    def _write_metadata(
        directory: Path, metadata: JobMetadata, *, create: bool
    ) -> None:
        text = metadata.model_dump_json(
            indent=2, exclude={"job": {"description_source", "description_text"}}
        )
        _write_file(
            directory / "job_metadata.json", (text + "\n").encode(), create=create
        )
