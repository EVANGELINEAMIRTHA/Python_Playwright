import re
import unicodedata
from collections import Counter
from pathlib import Path

import pymupdf
from pydantic import BaseModel, ConfigDict


class PDFValidationError(Exception):
    """The PDF is unreadable or failed an automatic quality check."""

    def __init__(self, message: str, *, missing_items: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.missing_items = missing_items


class PDFQuality(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    pages: int
    words: int
    warnings: tuple[str, ...] = ("Visual review is required.",)


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def _check_overlaps(words: list[tuple[float, float, float, float]]) -> None:
    ordered = sorted(words, key=lambda word: word[1])
    for index, (x0, y0, x1, y1) in enumerate(ordered):
        area = (x1 - x0) * (y1 - y0)
        if area <= 0:
            continue
        for other_x0, other_y0, other_x1, other_y1 in ordered[index + 1 :]:
            if other_y0 >= y1:
                break
            other_area = (other_x1 - other_x0) * (other_y1 - other_y0)
            overlap = max(0, min(x1, other_x1) - max(x0, other_x0)) * max(
                0, min(y1, other_y1) - max(y0, other_y0)
            )
            if other_area > 0 and overlap >= 0.8 * min(area, other_area):
                raise PDFValidationError("PDF contains substantially overlapping text")


def inspect_pdf(
    path: Path,
    *,
    expected: tuple[str, ...],
    diagnostics: str = "",
    max_pages: int | None = None,
) -> tuple[PDFQuality, str]:
    if max_pages is not None and (type(max_pages) is not int or max_pages < 1):
        raise ValueError("Maximum page count must be a positive integer")
    if re.search(r"(?i)overfull\s+\\[hv]box", diagnostics):
        raise PDFValidationError("Compiler reported content extending past its layout")
    if re.search(r"(?i)missing character", diagnostics):
        raise PDFValidationError("Compiler reported missing characters")
    try:
        with pymupdf.open(path) as document:
            if not document.is_pdf:
                raise PDFValidationError("Document is not a PDF")
            if document.is_encrypted:
                raise PDFValidationError("Encrypted PDFs cannot be validated")
            pages = len(document)
            if pages == 0:
                raise PDFValidationError("PDF contains no pages")
            if max_pages is not None and pages > max_pages:
                raise PDFValidationError("PDF exceeds the configured page limit")
            content: list[str] = []
            for page in document:
                text = page.get_text("text", sort=True)
                if not text.strip():
                    raise PDFValidationError(
                        "PDF contains a page without extractable text"
                    )
                words = page.get_text("words")
                for x0, y0, x1, y1, *_ in words:
                    if (
                        x0 < -1
                        or y0 < -1
                        or x1 > page.rect.width + 1
                        or y1 > page.rect.height + 1
                    ):
                        raise PDFValidationError("PDF text extends outside the page")
                _check_overlaps(
                    [(word[0], word[1], word[2], word[3]) for word in words]
                )
                content.append(text)
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, OSError) as exc:
        raise PDFValidationError("PDF cannot be opened for text extraction") from exc
    text = "\n".join(content)
    if "\ufffd" in text:
        raise PDFValidationError("PDF contains unreadable replacement characters")
    if re.search(r"\[(?:your [^\]]+|add verified [^\]]+)\]", text, re.IGNORECASE):
        raise PDFValidationError("PDF contains an unresolved resume placeholder")
    normalized = _normalize(text)
    required = Counter(_normalize(item) for item in expected)
    missing = tuple(
        item
        for item, count in required.items()
        if not item or normalized.count(item) < count
    )
    if missing:
        raise PDFValidationError(
            f"PDF is missing {len(missing)} required text item(s); "
            "inspect the source and PDF",
            missing_items=missing,
        )
    return PDFQuality(pages=pages, words=len(text.split())), text
