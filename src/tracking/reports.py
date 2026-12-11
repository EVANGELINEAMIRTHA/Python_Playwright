import csv
import io
from datetime import date, datetime, time, timedelta, timezone
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from src.database.models import ApplicationEvent, DiscoveryScanRecord, JobRecord


def _csv_safe(value: str) -> str:
    if value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(
        ("\t", "\r")
    ):
        return "'" + value
    return value


def discovery_scan_report(factory: sessionmaker[Session]) -> str:
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(
        ("scanned_at_utc", "source", "instance", "status", "listings", "error")
    )
    with factory() as session:
        rows = session.scalars(
            select(DiscoveryScanRecord).order_by(DiscoveryScanRecord.id.desc())
        )
        for scan in rows:
            writer.writerow(
                [
                    _csv_safe(value)
                    for value in (
                        scan.scanned_at,
                        scan.source,
                        scan.instance,
                        scan.status,
                        str(scan.listing_count),
                        scan.error or "",
                    )
                ]
            )
    return output.getvalue()


def csv_report(
    factory: sessionmaker[Session], *, day: date, period: Literal["daily", "weekly"]
) -> str:
    if period == "daily":
        start = day
        end = day + timedelta(days=1)
    elif period == "weekly":
        start = day - timedelta(days=day.weekday())
        end = start + timedelta(days=7)
    else:
        raise ValueError("Unknown reporting period")
    start_time = datetime.combine(start, time.min, tzinfo=timezone.utc).isoformat()
    end_time = datetime.combine(end, time.min, tzinfo=timezone.utc).isoformat()
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(
        ("occurred_at_utc", "company", "job_title", "status", "event_type", "job_id")
    )
    with factory() as session:
        rows = session.execute(
            select(ApplicationEvent, JobRecord)
            .join(JobRecord, ApplicationEvent.job_id == JobRecord.id)
            .where(
                ApplicationEvent.occurred_at >= start_time,
                ApplicationEvent.occurred_at < end_time,
            )
            .order_by(ApplicationEvent.occurred_at, ApplicationEvent.id)
        )
        for event, job in rows:
            writer.writerow(
                [
                    _csv_safe(value)
                    for value in (
                        event.occurred_at,
                        job.company,
                        job.title,
                        event.status,
                        event.event_type,
                        job.id,
                    )
                ]
            )
    return output.getvalue()
