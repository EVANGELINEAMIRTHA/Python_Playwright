"""Local Excel tracker view; separate from the indexed application workflow."""

from pathlib import Path
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

import streamlit as st
from openpyxl.utils.exceptions import InvalidFileException  # type: ignore[import-untyped]

from src.discovery import excel_tracker as tracker
from src.discovery.job_sources import JobSourceError
from src.filtering.deduplication import canonical_job_url

TRACKER_ERRORS = (OSError, ValueError, BadZipFile, InvalidFileException, ParseError)


def read_jobs(path: Path) -> tuple[list[dict[str, object]], str]:
    fingerprint = tracker.workbook_fingerprint(path)
    if fingerprint is None:
        raise FileNotFoundError("The Excel tracker does not exist yet.")
    workbook, sheet = tracker._load_tracker(path)
    try:
        jobs = [
            dict(zip(tracker.HEADERS, row[: len(tracker.HEADERS)], strict=True))
            for row in sheet.iter_rows(min_row=2, values_only=True)
        ]
        hidden_ids = set()
        if "_Source Log" in workbook:
            log = workbook["_Source Log"]
            if tuple(log.cell(1, column).value for column in range(1, 5)) != (
                "Job ID",
                "Source",
                "Source URL",
                "Requisition",
            ):
                raise ValueError("Source log has an unsupported schema")
            hidden_ids = {
                row[0]
                for row in log.iter_rows(min_row=2, max_col=4, values_only=True)
                if isinstance(row[1], str) and row[1].casefold() == "himalayas"
            }
    finally:
        workbook.close()
    if tracker.workbook_fingerprint(path) != fingerprint:
        raise ValueError("Workbook changed while reading; reload it and try again")
    identifiers = [job["Job ID"] for job in jobs]
    if any(not isinstance(item, str) or not item.strip() for item in identifiers):
        raise ValueError("Workbook contains a missing or invalid job ID")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Workbook contains duplicate job IDs")
    return [
        job
        for job in jobs
        if job["Job ID"] not in hidden_ids
        and str(job["Source"] or "").casefold() != "himalayas"
    ], fingerprint


def read_description(path: Path, value: object) -> str:
    if not isinstance(value, str) or value in {"", "Not Available"}:
        return "No description was saved for this job."
    root = (path.parent / "job_descriptions").resolve()
    candidate = Path(value).resolve()
    if not candidate.is_relative_to(root) or candidate.suffix.lower() != ".txt":
        raise ValueError("Description path is outside the job descriptions folder")
    return candidate.read_text(encoding="utf-8")


def render() -> None:
    path = tracker.DEFAULT_TRACKER
    st.header("Excel job tracker")
    st.caption(
        "Separate from the indexed workflow. Applications are always submitted "
        "manually."
    )
    st.info(
        "Close the workbook in Excel and avoid other writers before discovery or "
        "saving a status. Keep a backup of your workbook."
    )
    st.caption(
        "Discovery covers only configured feeds and limited pages or queries; "
        "listings may be expired or unavailable. Verify each opening at its source."
    )
    st.warning(
        "Himalayas discovery is disabled and its saved listings are hidden here "
        "because expiry is not verified. Existing workbook records remain unchanged; "
        "their retention under provider terms still needs review."
    )
    if st.button("Discover jobs", key="excel-discover"):
        try:
            with st.spinner("Checking configured sources..."):
                sources = [
                    (name, source)
                    for name, source in tracker.configured_sources()
                    if name.casefold() != "himalayas"
                ]
                report = tracker.run_tracker(sources, tracker.load_settings(), path)
            st.success(
                f"Discovery finished: {report.added} added, "
                f"{report.duplicates} duplicates; {report.discovered} listings "
                "received."
            )
            if report.failures:
                st.warning(
                    "Some sources failed or were incomplete: "
                    + "; ".join(report.failures)
                )
            if report.invalid_links:
                st.warning(
                    f"{report.invalid_links} listings had invalid or missing links."
                )
        except (*TRACKER_ERRORS, JobSourceError) as exc:
            st.error(f"Discovery could not complete: {exc}")

    try:
        jobs, fingerprint = read_jobs(path)
    except TRACKER_ERRORS as exc:
        st.warning(f"Cannot load the Excel tracker: {exc}")
        return

    st.metric("Visible saved openings", len(jobs))
    query = st.text_input("Search Excel jobs", key="excel-search").strip().casefold()
    statuses = sorted({str(job["Application Status"] or "Unknown") for job in jobs})
    status_filter = st.selectbox("Excel application status", ["All", *statuses])
    filtered = [
        job
        for job in jobs
        if (
            status_filter == "All"
            or str(job["Application Status"] or "Unknown") == status_filter
        )
        and query in " ".join(
            str(job[name] or "") for name in ("Company", "Job Title", "Location")
        ).casefold()
    ]
    if not filtered:
        st.info("No Excel jobs match the current search and status filter.")
        return
    columns = ("Company", "Job Title", "Location", "Source", "Application Status")
    st.dataframe(
        [{name: str(job[name] or "") for name in columns} for job in filtered],
        hide_index=True,
        alt="Saved job openings matching the selected filters",
    )
    by_id = {str(job["Job ID"]): job for job in filtered}
    selected_id = st.selectbox(
        "Select an Excel job",
        list(by_id),
        format_func=lambda key: (
            f"{by_id[key]['Company']} - {by_id[key]['Job Title']} ({key[:10]})"
        ),
        key="excel-selected-job",
    )
    selected = by_id[selected_id]
    st.subheader("Job details")
    st.write(f"Company: {selected['Company']}")
    st.write(f"Location: {selected['Location']}")
    st.write(f"Source: {selected['Source']}")
    st.write(f"Current application status: {selected['Application Status']}")
    st.caption(
        "Posting dates can be missing or reflect a source update rather than "
        "the original posting date."
    )
    link = selected["Job Opening Link"]
    try:
        if not isinstance(link, str):
            raise ValueError("No job link was saved")
        if any(ord(char) < 32 or ord(char) == 127 for char in link):
            raise ValueError("Job link contains control characters")
        canonical_job_url(link)
        st.link_button("Open job listing", link)
    except ValueError as exc:
        st.warning(f"Job link unavailable: {exc}")
    try:
        st.text(read_description(path, selected["Job Description File"]))
    except (OSError, UnicodeError, ValueError) as exc:
        st.warning(f"Cannot read job description: {exc}")

    review_key = "excel-review-snapshot"
    snapshot = st.session_state.get(review_key)
    if not isinstance(snapshot, tuple) or snapshot[0] != selected_id:
        st.session_state[review_key] = (selected_id, fingerprint)
    if st.button("Reload workbook for status review", key="excel-reload"):
        st.session_state[review_key] = (selected_id, fingerprint)
    expected = st.session_state[review_key][1]
    if expected != fingerprint:
        st.warning("Workbook changed since review. Reload it before saving a status.")
    with st.form("excel-status-form"):
        new_status = st.selectbox(
            "New application status",
            ["Not Applied", "Applied", "Interview", "Rejected", "Offer", "Closed"],
            index=None,
            placeholder="Choose a status",
        )
        save = st.form_submit_button("Save Excel status")
    if save:
        try:
            if not isinstance(new_status, str):
                raise ValueError("Choose an application status")
            tracker.update_application_status(path, selected_id, new_status, expected)
            st.session_state.pop(review_key, None)
            st.session_state["careerpilot_success"] = "Excel application status saved."
            st.rerun()
        except TRACKER_ERRORS as exc:
            st.error(f"Cannot save Excel status: {exc}")
