"""Printed page numbers: the numbers on the book's pages, which citations
use, as opposed to the PDF's own page numbers (1 = first page of the file).

They come from, in order:
1. Corrections recorded in the games file (see games.PageRange), for PDFs
   whose built-in numbers are missing or wrong.
2. The PDF's built-in page labels, when it has any.
3. Nothing: the printed number is unknown (None), never guessed.

detect_printed_numbers reads the numbers printed in each page's header or
footer and proposes corrections, for a person to check and record.
"""

from __future__ import annotations

import functools
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PageRange:
    """PDF pages first_pdf_page..last_pdf_page are printed as
    first_printed_page, first_printed_page + 1, ...; or, when
    first_printed_page is None, carry no printed number (covers, art)."""

    first_pdf_page: int
    last_pdf_page: int
    first_printed_page: int | None

    def to_dict(self) -> dict:
        return {
            "first_pdf_page": self.first_pdf_page,
            "last_pdf_page": self.last_pdf_page,
            "first_printed_page": self.first_printed_page,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> PageRange:
        return cls(
            first_pdf_page=int(raw["first_pdf_page"]),
            last_pdf_page=int(raw["last_pdf_page"]),
            first_printed_page=(
                None
                if raw.get("first_printed_page") is None
                else int(raw["first_printed_page"])
            ),
        )


def validate_ranges(ranges: list[PageRange], page_count: int) -> list[PageRange]:
    """Ranges sorted by first page; ValueError if any is out of bounds or
    overlaps another."""
    ordered = sorted(ranges, key=lambda r: r.first_pdf_page)
    for r in ordered:
        if not 1 <= r.first_pdf_page <= r.last_pdf_page <= page_count:
            raise ValueError(
                f"Range {r.first_pdf_page}-{r.last_pdf_page} must be within "
                f"pages 1-{page_count}, first page first."
            )
        if r.first_printed_page is not None and r.first_printed_page < 0:
            raise ValueError("first_printed_page can't be negative.")
    for a, b in zip(ordered, ordered[1:]):
        if b.first_pdf_page <= a.last_pdf_page:
            raise ValueError(
                f"Ranges {a.first_pdf_page}-{a.last_pdf_page} and "
                f"{b.first_pdf_page}-{b.last_pdf_page} overlap."
            )
    return ordered


def _stamp(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


@functools.lru_cache(maxsize=64)
def _read_labels(stamp: tuple[str, int, int]) -> tuple[int, tuple[str, ...] | None]:
    reader = PdfReader(stamp[0])
    count = len(reader.pages)
    # pypdf numbers pages 1, 2, 3... when a PDF has no labels; that's not
    # the printed numbering, so treat it as unknown.
    if "/PageLabels" not in reader.trailer["/Root"]:
        return count, None
    try:
        return count, tuple(reader.page_labels)
    except Exception:  # malformed label tree: treat as missing
        logger.exception("Couldn't read page labels of %s", stamp[0])
        return count, None


def builtin_labels(path: Path) -> tuple[int, tuple[str, ...] | None]:
    """(page count, the PDF's own page labels or None if it has none)."""
    return _read_labels(_stamp(path))


def printed_numbers(path: Path, corrections: list[PageRange]) -> list[str | None]:
    """The printed page number of every PDF page (index 0 = PDF page 1)."""
    count, labels = builtin_labels(path)
    numbers: list[str | None] = list(labels) if labels else [None] * count
    for r in corrections:
        for pdf_page in range(r.first_pdf_page, min(r.last_pdf_page, count) + 1):
            numbers[pdf_page - 1] = (
                None
                if r.first_printed_page is None
                else str(r.first_printed_page + pdf_page - r.first_pdf_page)
            )
    return numbers


# -- detecting the numbers printed on the pages ------------------------------

_FOLIO_RE = re.compile(r"\d{1,4}")
# Lines at the top and bottom of a page's text searched for a page number.
_HEAD_LINES = 2
_FOOT_LINES = 3
# An offset (PDF page - printed page) must be seen on this many pages before
# it counts; stray numbers (table values, dice results) rarely line up.
_MIN_OFFSET_EVIDENCE = 3


def _candidates(text: str) -> list[int]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    edge = lines[:_HEAD_LINES] + lines[-_FOOT_LINES:]
    return [int(line) for line in edge if _FOLIO_RE.fullmatch(line)]


def detect_printed_numbers(pages: list[str]) -> dict:
    """Propose printed page numbering from the page numbers found in each
    page's header or footer text.

    Returns {"ranges": [...], "outliers": [...], "pages_with_number": n},
    where each range is a PageRange dict plus "evidence" (pages it was read
    from), and outliers are pages whose number disagrees with the pages
    around them (usually a misread number, not a real exception).
    """
    candidates = {
        page: _candidates(text) for page, text in enumerate(pages, start=1)
    }
    offset_counts: dict[int, int] = {}
    for page, numbers in candidates.items():
        for number in set(numbers):
            offset = page - number
            offset_counts[offset] = offset_counts.get(offset, 0) + 1
    popular = {o for o, n in offset_counts.items() if n >= _MIN_OFFSET_EVIDENCE}

    # Each page's offset: the most common of its plausible ones.
    detected: list[tuple[int, int]] = []  # (pdf page, offset)
    for page, numbers in candidates.items():
        offsets = [page - n for n in numbers if page - n in popular]
        if offsets:
            detected.append((page, max(offsets, key=lambda o: offset_counts[o])))

    # A page whose offset differs from the pages before and after it, when
    # those agree with each other, is an outlier.
    outliers: list[dict] = []
    kept: list[tuple[int, int]] = []
    for i, (page, offset) in enumerate(detected):
        before = detected[i - 1][1] if i > 0 else None
        after = detected[i + 1][1] if i + 1 < len(detected) else None
        if offset != before and offset != after and (before == after or None in (before, after)):
            outliers.append({"pdf_page": page, "read_as": page - offset})
        else:
            kept.append((page, offset))

    ranges: list[dict] = []
    for page, offset in kept:
        if ranges and ranges[-1]["_offset"] == offset:
            ranges[-1]["last_pdf_page"] = page
            ranges[-1]["evidence"] += 1
        else:
            ranges.append(
                {
                    "first_pdf_page": page,
                    "last_pdf_page": page,
                    "_offset": offset,
                    "evidence": 1,
                }
            )
    for r in ranges:
        r["first_printed_page"] = r["first_pdf_page"] - r.pop("_offset")
    return {
        "ranges": [
            {
                "first_pdf_page": r["first_pdf_page"],
                "last_pdf_page": r["last_pdf_page"],
                "first_printed_page": r["first_printed_page"],
                "evidence": r["evidence"],
            }
            for r in ranges
        ],
        "outliers": outliers,
        "pages_with_number": len(kept),
    }
