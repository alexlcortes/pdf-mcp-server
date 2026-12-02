"""A PDF's table of contents, from its bookmarks (the outline shown in a
PDF viewer's sidebar), with the page range each section covers."""

from __future__ import annotations

import functools
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OutlineEntry:
    level: int  # 1 = top level
    title: str
    start_page: int  # PDF page numbers
    end_page: int  # last page before the next section at this level or above


def _clean_title(title: str) -> str:
    # Bookmark titles sometimes carry soft hyphens, tabs, or line breaks.
    title = title.replace("­", "")
    return re.sub(r"\s+", " ", title).strip()


@functools.lru_cache(maxsize=32)
def _read(stamp: tuple[str, int, int]) -> tuple[OutlineEntry, ...]:
    reader = PdfReader(stamp[0])
    page_count = len(reader.pages)
    flat: list[tuple[int, str, int]] = []

    def walk(items: list, level: int) -> None:
        for item in items:
            if isinstance(item, list):
                walk(item, level + 1)
                continue
            try:
                page = reader.get_destination_page_number(item)
            except Exception:
                page = None
            # Bookmarks to other files or nowhere have no page here.
            if page is None or page < 0:
                continue
            flat.append((level, _clean_title(str(item.title)), page + 1))

    try:
        walk(reader.outline, 1)
    except Exception:  # malformed outline: treat as missing
        logger.exception("Couldn't read the outline of %s", stamp[0])
        return ()

    entries = []
    for i, (level, title, start) in enumerate(flat):
        end = page_count
        for next_level, _, next_start in flat[i + 1 :]:
            if next_level <= level:
                end = max(start, next_start - 1)
                break
        entries.append(OutlineEntry(level, title, start, end))
    return tuple(entries)


def read_outline(path: Path) -> list[OutlineEntry]:
    stat = path.stat()
    return list(_read((str(path), stat.st_size, stat.st_mtime_ns)))


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def select(
    entries: list[OutlineEntry], max_depth: int, section: str | None = None
) -> list[OutlineEntry]:
    """Entries down to max_depth levels; with section, only the first entry
    whose title contains it (ignoring case) and the entries under it, down to
    max_depth levels below it."""
    if section is None:
        return [e for e in entries if e.level <= max_depth]
    needle = _normalize(section)
    for i, entry in enumerate(entries):
        if needle in _normalize(entry.title):
            subtree = [entry]
            for child in entries[i + 1 :]:
                if child.level <= entry.level:
                    break
                if child.level <= entry.level + max_depth:
                    subtree.append(child)
            return subtree
    raise ValueError(f"No section title contains '{section}'.")
