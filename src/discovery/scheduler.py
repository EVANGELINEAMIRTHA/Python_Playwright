import logging
import os
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Iterator
from uuid import uuid4
from zoneinfo import ZoneInfo

import yaml  # type: ignore[import-untyped]
from apscheduler.schedulers.blocking import BlockingScheduler  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from src.database.index import index_files
from src.database.models import DiscoveryScanRecord, JobRecord, JobSourceRecord
from src.discovery.ats_sources import GreenhouseJobSource, PartialGreenhouseScan
from src.discovery.job_sources import IncompleteListing, JobSource, JobSourceError
from src.discovery.quarantine import add_quarantined
from src.extraction.job_descriptions import (
    DescriptionStatus,
    JobDescriptionStore,
    stable_job_id,
)
from src.profile.repository import ProfileRepository
from src.utils.metrics import configure_metrics_logging, timed_operation

logger = logging.getLogger(__name__)
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "discovery.yaml"


class BoardConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    token: str
    company: str
    access_reviewed: Annotated[bool, Field(strict=True)]

    @model_validator(mode="after")
    def validate_board(self) -> "BoardConfig":
        if not self.access_reviewed:
            raise ValueError("Each board requires an explicit access review")
        GreenhouseJobSource(self.token, self.company)
        return self


class ScheduleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    enabled: Annotated[bool, Field(strict=True)] = False
    time: str = "09:00"
    timezone: str = "Asia/Kolkata"
    boards: tuple[BoardConfig, ...] = ()
    public_sources: dict[str, bool] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_schedule(self) -> "ScheduleConfig":
        if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", self.time):
            raise ValueError("Schedule time must use HH:MM")
        ZoneInfo(self.timezone)
        if self.enabled and not self.boards:
            raise ValueError("Enabled discovery requires a reviewed board")
        if len({board.token for board in self.boards}) != len(self.boards):
            raise ValueError("Board tokens must be unique")
        return self


def load_schedule(path: Path = DEFAULT_CONFIG) -> ScheduleConfig:
    with path.open(encoding="utf-8") as file:
        return ScheduleConfig.model_validate(yaml.safe_load(file))


@timed_operation("discovery")
def run_discovery(
    sources: list[JobSource],
    store: JobDescriptionStore,
    repository: ProfileRepository,
    factory: sessionmaker[Session],
) -> tuple[int, tuple[str, ...]]:
    with store.directory_snapshot():
        return _run_discovery(sources, store, repository, factory)


def _run_discovery(
    sources: list[JobSource],
    store: JobDescriptionStore,
    repository: ProfileRepository,
    factory: sessionmaker[Session],
) -> tuple[int, tuple[str, ...]]:
    count = 0
    errors = []
    completed_scans: list[tuple[str, set[str], str, bool]] = []
    scans: list[DiscoveryScanRecord] = []
    quarantined: list[IncompleteListing] = []
    for source in sources:
        scanned_at = datetime.now(timezone.utc).isoformat()
        source_name = (
            "greenhouse"
            if isinstance(source, GreenhouseJobSource)
            else type(source).__name__
        )
        instance = source.board_token if isinstance(source, GreenhouseJobSource) else ""
        error: str | None = None
        incomplete_count = 0
        try:
            jobs = source.fetch_jobs()
            status = (
                "complete"
                if isinstance(source, GreenhouseJobSource) and source.last_scan_complete
                else "incomplete"
            )
        except PartialGreenhouseScan as exc:
            jobs = exc.jobs
            quarantined.extend(exc.incomplete)
            incomplete_count = len(exc.incomplete)
            status = "partial" if jobs or exc.incomplete else "incomplete"
            error = str(exc)
            errors.append(error)
        except JobSourceError as exc:
            logger.warning("Discovery source failed: %s", exc)
            error = str(exc)
            errors.append(error)
            status = "failed"
            jobs = []
        scans.append(
            DiscoveryScanRecord(
                source=source_name,
                instance=instance,
                scanned_at=scanned_at,
                status=status,
                listing_count=len(jobs) + incomplete_count,
                error=error,
            )
        )
        logger.info(
            "Discovery scan source=%s instance=%s status=%s listings=%d "
            "quarantined=%d error=%s",
            source_name,
            instance,
            status,
            len(jobs) + incomplete_count,
            incomplete_count,
            error,
        )
        for job in jobs:
            identifier = stable_job_id(job)
            try:
                previous = store.load(identifier)
            except FileNotFoundError:
                store.create(job, status=DescriptionStatus.UNKNOWN)
                count += 1
            else:
                excluded = {"retrieved_at", "description_source", "description_text"}
                if (
                    previous.metadata.job.model_dump(exclude=excluded)
                    != job.model_dump(exclude=excluded)
                    or previous.latest_jd != job.description_source
                ):
                    store.update(job, status=DescriptionStatus.UNKNOWN)
        if isinstance(source, GreenhouseJobSource):
            completed_scans.append(
                (
                    source.board_token,
                    {stable_job_id(job) for job in jobs},
                    scanned_at,
                    status == "complete",
                )
            )
    index_files(factory, store, repository)
    with factory.begin() as session:
        session.add_all(scans)
        for listing in quarantined:
            add_quarantined(session, listing)
        for token, seen, scanned_at, complete in completed_scans:
            records = session.scalars(
                select(JobRecord)
                .join(JobSourceRecord, JobRecord.source_id == JobSourceRecord.id)
                .where(
                    JobSourceRecord.source == "greenhouse",
                    JobSourceRecord.instance == token,
                )
            )
            for record in records:
                if record.id in seen:
                    record.vacancy_state = "seen"
                    record.last_seen_at = scanned_at
                elif complete:
                    record.vacancy_state = "not_seen"
    return count, tuple(errors)


def start_scheduler(
    config: ScheduleConfig,
    store: JobDescriptionStore,
    repository: ProfileRepository,
    factory: sessionmaker[Session],
) -> None:
    if not config.enabled:
        raise ValueError("Discovery scheduling is disabled")
    sources: list[JobSource] = [
        GreenhouseJobSource(board.token, board.company) for board in config.boards
    ]

    def run() -> None:
        count, errors = run_discovery(sources, store, repository, factory)
        logger.info(
            "Discovery completed: %d new jobs, %d source errors", count, len(errors)
        )

    hour, minute = map(int, config.time.split(":"))
    scheduler = BlockingScheduler(timezone=ZoneInfo(config.timezone))
    scheduler.add_job(
        run,
        "cron",
        hour=hour,
        minute=minute,
        max_instances=1,
        coalesce=True,
        misfire_grace_time=3600,
    )
    with scheduler_lock(store.root):
        scheduler.start()


@contextmanager
def scheduler_lock(root: Path) -> Iterator[None]:
    """Prevent accidentally running two schedulers against the same files."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / ".scheduler.lock"
    token = f"{os.getpid()}:{uuid4().hex}"
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError(
            "Scheduler lock exists; verify the previous scheduler is stopped"
        ) from exc
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(token)
        yield
    finally:
        if path.exists() and path.read_text(encoding="utf-8") == token:
            path.unlink()


if __name__ == "__main__":
    from src.config.loader import validate_configuration
    from src.database.connection import create_database

    logging.basicConfig(level=logging.INFO)
    configure_metrics_logging()
    validate_configuration()
    start_scheduler(
        load_schedule(), JobDescriptionStore(), ProfileRepository(), create_database()
    )
