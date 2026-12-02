"""Loads a PDF, splits it into overlapping chunks, and indexes the chunks
in a local vector store (see vector_store) using sentence-transformers
embeddings so they can be semantically searched.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import pdfplumber
import pdfplumber.utils
from pypdf import PdfReader

from pdf_mcp_server import page_images
from pdf_mcp_server.vector_store import SentenceTransformerEmbedder, VectorStore

logger = logging.getLogger(__name__)

# Smaller chunks keep a short lore blurb (e.g. a weapon's 1-2 sentence flavor
# text) from sharing an embedding with unrelated surrounding stat blocks or
# tables, at the cost of less surrounding context per chunk.
CHUNK_SIZE_CHARS = 700
CHUNK_OVERLAP_CHARS = 120
# How far past the target chunk size to look for a paragraph break before
# falling back to a sentence break, and then a hard cutoff.
_BOUNDARY_SEARCH_WINDOW = 150
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
VECTOR_STORE_FILE = "vectors.sqlite3"
# Bump whenever extraction or chunking changes, so existing indexes (keyed by
# PDF content hash) are rebuilt instead of serving chunks from the old logic.
INDEX_VERSION = "5"

# A page with fewer extractable words than this is treated as mostly visual
# (a map, illustration, handout, or portrait): its text alone doesn't capture
# its content, so tools point Claude at the page image instead.
VISUAL_PAGE_MAX_WORDS = 80

# Largest offset (points) at which a glyph drawn over an identical glyph is
# treated as a duplicate copy rather than a separate letter.
_DEDUPE_MAX_OFFSET = 1.0

# Letter-spaced ("tracked") text: a line counts as tracked when the gaps
# between its adjacent letters are mostly alike and between these fractions of
# the font size. pdfplumber would otherwise split every letter into its own
# word ("Y U K O N  H O T E L"). The upper bound keeps evenly spaced labels
# (grid references, table cells) from being joined up.
_TRACKING_MIN_GAP_RATIO = 0.08
_TRACKING_MAX_GAP_RATIO = 0.6
_TRACKING_MIN_GAPS = 3
_TRACKING_CONSISTENT_FRACTION = 0.75
# Chars whose bottom edges are within this many points share a line.
_LINE_BOTTOM_TOLERANCE = 1.5
# A space overlapping the following letter by more than this fraction of its
# own width is a layout artifact, not a word break (see _drop_phantom_spaces).
_PHANTOM_SPACE_OVERLAP = 0.5

# Two-column detection: look for a vertical gutter in the middle band of the
# page that only a minority of its text rows cross: full-width headings,
# tables, or boxes, which are then read as full-width rows in place.
# Single-column prose crosses the middle on nearly every row, so it doesn't
# produce a qualifying gutter.
_GUTTER_SEARCH_RANGE = (0.35, 0.65)  # fraction of page width
_GUTTER_MIN_WIDTH = 6  # points
_GUTTER_MAX_CROSSING_WORDS = 2
# Rows crossing the gutter, as a fraction of the page's rows, above which
# the page is read as a single column (when more than the absolute minimum).
_GUTTER_MAX_CROSSING_ROW_FRACTION = 0.25
_MIN_WORDS_FOR_COLUMNS = 40
_MIN_COLUMN_WORD_FRACTION = 0.15

# Custom PDF fonts sometimes use decorative glyphs (icons/bullets) with no
# Unicode mapping; pdfminer/pdfplumber then emit a raw "(cid:N)" placeholder
# instead of the glyph. These carry no searchable meaning, so strip them.
_CID_PLACEHOLDER_RE = re.compile(r"\(cid:\d+\)\s*")


def _clean_extracted_text(text: str) -> str:
    text = _CID_PLACEHOLDER_RE.sub("", text)
    # Soft hyphens mark where a word may break. At a line end the word
    # continues on the next line ("con\u00ad\nsider"); elsewhere they're
    # invisible.
    text = re.sub("\u00ad[ \t]*\n[ \t]*", "", text)
    text = text.replace("\u00ad", "")
    text = re.sub(r"[ \t]+\n", "\n", text)  # trailing spaces before newlines
    text = re.sub(r"(?m)^[ \t]+", "", text)  # leading spaces
    text = re.sub(r"\n{3,}", "\n\n", text)  # collapse excess blank lines
    return text


# Maps typographic punctuation (curly quotes, en/em dashes) to their plain
# ASCII equivalents, used only to normalize text for literal phrase matching.
# PDFs commonly use curly apostrophes (') where a typed query uses a
# straight one ('), which otherwise causes exact-phrase search to miss valid
# matches.
_NORMALIZE_FOR_MATCH = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
    }
)


# Page furniture: a purchase watermark, a navigation bar, a running title.
# A line counts as furniture when it recurs on at least _FURNITURE_MIN_FRACTION
# of the pages that have text, and either sits at a page's top or bottom edge
# in most of them, or recurs on nearly every page (a watermark can land
# mid-text once columns are put in reading order). Content that recurs, such
# as a stat block's column headings or a "[Revised Rule]" label, sits
# mid-page and is kept. Short lines are always kept.
_FURNITURE_MIN_FRACTION = 0.4
_FURNITURE_ANYWHERE_FRACTION = 0.8
_FURNITURE_MIN_PAGES = 8
_FURNITURE_EDGE_LINES = 3
_FURNITURE_MIN_CHARS = 12
# A store's purchase watermark ("<buyer's name> (Order #12345678)"): personal
# data, so it's removed wherever it appears, however few pages carry it.
_PURCHASE_WATERMARK_RE = re.compile(r"\(Order #\d+\)\s*$")


def _remove_repeated_lines(pages: list[str]) -> list[str]:
    """Drop page furniture (see above) from every page of a document."""
    pages_with_text = sum(1 for page in pages if page.strip())
    counts: dict[str, int] = {}
    at_edge: dict[str, int] = {}
    for page in pages:
        lines = [line.strip() for line in page.splitlines() if line.strip()]
        edge = set(lines[:_FURNITURE_EDGE_LINES] + lines[-_FURNITURE_EDGE_LINES:])
        for line in set(lines):
            if len(line) >= _FURNITURE_MIN_CHARS:
                counts[line] = counts.get(line, 0) + 1
                if line in edge:
                    at_edge[line] = at_edge.get(line, 0) + 1
    furniture = {
        line
        for line, n in counts.items()
        if n >= max(_FURNITURE_MIN_PAGES, _FURNITURE_MIN_FRACTION * pages_with_text)
        and (
            at_edge.get(line, 0) * 2 > n
            or n >= _FURNITURE_ANYWHERE_FRACTION * pages_with_text
        )
    }

    def keep(line: str) -> bool:
        stripped = line.strip()
        return stripped not in furniture and not _PURCHASE_WATERMARK_RE.search(stripped)

    return ["\n".join(filter(keep, page.splitlines())) for page in pages]


def _normalize_for_match(text: str) -> str:
    return text.translate(_NORMALIZE_FOR_MATCH).lower()


def _remove_letter_spacing(chars: list[dict]) -> list[dict]:
    """Return chars with the extra spacing of letter-spaced lines closed up,
    so pdfplumber joins their letters into words. Word breaks then come from
    the line's space characters, or from gaps wider than the letter spacing.
    Lines with ordinary spacing are returned unchanged.
    """
    # Group chars into lines by their bottom edge, so mixed sizes on one line
    # (small caps, a larger initial letter, punctuation) move together.
    lines: list[list[dict]] = []
    for char in sorted(chars, key=lambda c: c["bottom"]):
        if lines and char["bottom"] - lines[-1][0]["bottom"] <= _LINE_BOTTOM_TOLERANCE:
            lines[-1].append(char)
        else:
            lines.append([char])

    shifted: dict[int, dict] = {}  # id(original char) -> moved copy
    for line in lines:
        line.sort(key=lambda c: c["x0"])
        # Gaps between adjacent visible chars, as a fraction of font size.
        ratios = [
            (b["x0"] - a["x1"]) / a["size"]
            for a, b in zip(line, line[1:])
            if a["text"].strip() and b["text"].strip() and a["size"] > 0
        ]
        if len(ratios) < _TRACKING_MIN_GAPS:
            continue
        spacing = sorted(ratios)[len(ratios) // 2]
        consistent = sum(0.6 * spacing <= r <= 1.6 * spacing for r in ratios)
        if not (
            _TRACKING_MIN_GAP_RATIO <= spacing <= _TRACKING_MAX_GAP_RATIO
            and consistent >= _TRACKING_CONSISTENT_FRACTION * len(ratios)
        ):
            continue
        # Shrink every gap by the letter spacing, shifting the rest of the
        # line left to match.
        shift = 0.0
        for previous, char in zip(line, line[1:]):
            gap = max(char["x0"] - previous["x1"], 0.0)
            shift += min(gap, spacing * previous["size"])
            shifted[id(char)] = {
                **char,
                "x0": char["x0"] - shift,
                "x1": char["x1"] - shift,
            }
    # Keep the original order: pdfplumber's word building depends on it.
    return [shifted.get(id(char), char) for char in chars]


def _drop_phantom_spaces(chars: list[dict]) -> list[dict]:
    """Drop space characters drawn on top of the next letter. Some layout
    software leaves one wherever it hyphenated a word ("Player-heroes",
    "Look-outs"), and pdfplumber breaks words at every space, giving
    "Player- heroes" and "Look-o uts". A real space ends where the next
    letter starts; these overlap it by most of their width.
    """
    drop: set[int] = set()
    lines: list[list[dict]] = []
    for char in sorted(chars, key=lambda c: c["bottom"]):
        if lines and char["bottom"] - lines[-1][0]["bottom"] <= _LINE_BOTTOM_TOLERANCE:
            lines[-1].append(char)
        else:
            lines.append([char])
    for line in lines:
        visible = sorted(
            (c for c in line if c["text"].strip()), key=lambda c: c["x0"]
        )
        for space in line:
            if space["text"] != " " or space["width"] <= 0:
                continue
            # The first visible letter starting at or after the space's start.
            following = next(
                (c for c in visible if c["x0"] >= space["x0"] - 0.5), None
            )
            if following is None:
                continue
            overlap = space["x1"] - following["x0"]
            if overlap > space["width"] * _PHANTOM_SPACE_OVERLAP:
                drop.add(id(space))
    if not drop:
        return chars
    return [c for c in chars if id(c) not in drop]


def _chars_text(chars: list[dict]) -> str:
    """Text of upright chars, like pdfplumber's extract_text, but reading
    letter-spaced lines as words and ignoring phantom spaces."""
    chars = _drop_phantom_spaces(chars)
    return pdfplumber.utils.extract_text(_remove_letter_spacing(chars)) or ""


def _find_gutter(words: list[dict], page_width: float) -> tuple[float, float] | None:
    """Return the (x0, x1) span of a two-column gutter, or None if the page
    doesn't look like a two-column layout.
    """
    if len(words) < _MIN_WORDS_FOR_COLUMNS:
        return None

    # Count how many words cover each whole-point x position.
    width = int(page_width) + 2
    delta = [0] * (width + 1)
    for word in words:
        # Clamp: some PDFs place stray text partly or wholly off the page.
        start = min(max(int(word["x0"]), 0), width)
        end = min(max(int(word["x1"]) + 1, start), width)
        delta[start] += 1
        delta[end] -= 1
    coverage, running = [], 0
    for d in delta[:width]:
        running += d
        coverage.append(running)

    # Widest run of low-coverage x positions within the middle band. A word
    # crossing an x position is (nearly always) one row crossing it.
    rows = len({round(word["top"]) for word in words})
    max_crossing = max(
        _GUTTER_MAX_CROSSING_WORDS, int(rows * _GUTTER_MAX_CROSSING_ROW_FRACTION)
    )
    lo = int(page_width * _GUTTER_SEARCH_RANGE[0])
    hi = int(page_width * _GUTTER_SEARCH_RANGE[1])
    best: tuple[int, int] | None = None
    run_start = None
    for x in range(lo, hi + 1):
        if x <= hi - 1 and coverage[x] <= max_crossing:
            if run_start is None:
                run_start = x
        elif run_start is not None:
            if best is None or x - run_start > best[1] - best[0]:
                best = (run_start, x)
            run_start = None
    if best is None or best[1] - best[0] < _GUTTER_MIN_WIDTH:
        return None

    gutter_x0, gutter_x1 = best
    left = sum(1 for w in words if w["x1"] <= gutter_x0)
    right = sum(1 for w in words if w["x0"] >= gutter_x1)
    min_words = len(words) * _MIN_COLUMN_WORD_FRACTION
    if left < min_words or right < min_words:
        return None
    return float(gutter_x0), float(gutter_x1)


def _region_text(
    page: pdfplumber.page.Page, x0: float, top: float, x1: float, bottom: float
) -> str:
    """Text of the characters whose centers fall inside the given region, so
    each character lands in exactly one region regardless of partial overlap.
    """

    def inside(obj: dict) -> bool:
        cx = (obj["x0"] + obj["x1"]) / 2
        cy = (obj["top"] + obj["bottom"]) / 2
        return x0 <= cx < x1 and top <= cy < bottom

    return _chars_text(page.filter(inside).chars)


def _dedupe_chars(page: pdfplumber.page.Page) -> pdfplumber.page.Page:
    """Drop glyphs drawn on top of an identical glyph. Some PDFs draw text
    two or more times at the same spot to fake a bold or outlined look, which
    otherwise repeats every letter ("PPRROOPPEERRTTYY" for "PROPERTY").

    Copies count as duplicates only when offset by less than half the
    glyph's width (and at most _DEDUPE_MAX_OFFSET), so genuinely repeated
    letters like the "ll" in "Calling" survive even in tiny print, where
    neighboring glyphs sit under a point apart. pdfplumber's dedupe_chars
    uses a fixed tolerance that merges those, and is several times slower.
    """
    buckets: dict[tuple, list[tuple[float, float]]] = {}
    duplicates: set[int] = set()
    for char in page.chars:
        x, top = char["x0"], char["top"]
        tolerance = min(_DEDUPE_MAX_OFFSET, char["width"] / 2)
        key = (char["text"], char["fontname"], round(char["size"], 2))
        bx, by = int(x), int(top)
        is_duplicate = any(
            abs(x - other_x) < tolerance and abs(top - other_top) < tolerance
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for other_x, other_top in buckets.get((key, bx + dx, by + dy), ())
        )
        if is_duplicate:
            duplicates.add(id(char))
        else:
            buckets.setdefault((key, bx, by), []).append((x, top))
    if not duplicates:
        return page
    return page.filter(lambda obj: id(obj) not in duplicates)


def _is_rotated_char(obj: dict) -> bool:
    return obj.get("object_type") == "char" and not obj.get("upright", True)


def _rotated_text(page: pdfplumber.page.Page) -> str:
    """Text of characters rotated a quarter turn (e.g. spine text, map
    labels running along a road), read in their own direction. pdfplumber
    otherwise reads them in a fixed direction, which reverses text rotated
    the other way (".tnE noclA" for "Alcon Ent.").
    """
    parts = []
    # Counterclockwise-rotated text runs up the page; clockwise runs down.
    for char_dir, line_dir, reads_up in (("btt", "ltr", True), ("ttb", "rtl", False)):
        subset = page.filter(
            lambda obj, up=reads_up: _is_rotated_char(obj)
            and (obj["matrix"][1] > 0) == up
        )
        text = subset.extract_text(
            line_dir_rotated=line_dir, char_dir_rotated=char_dir
        )
        if text and text.strip():
            parts.append(text)
    return "\n".join(parts)


def _on_page(page: pdfplumber.page.Page) -> pdfplumber.page.Page:
    """The page without text drawn beyond its edges. A two-page spread
    often carries each page's text on both pages, off the edge of the one
    it doesn't belong to; it isn't visible there, and would read as a
    duplicate of the facing page."""
    x0, top, x1, bottom = page.bbox

    def inside(obj: dict) -> bool:
        if obj.get("object_type") != "char":
            return True
        cx = (obj["x0"] + obj["x1"]) / 2
        cy = (obj["top"] + obj["bottom"]) / 2
        return x0 <= cx <= x1 and top <= cy <= bottom

    return page.filter(inside)


def _extract_page_text(page: pdfplumber.page.Page) -> str:
    """Extract a page's text in reading order. For two-column pages, reads
    the left column then the right column, with any full-width rows that
    cross the gutter (e.g. chapter headings) kept in their vertical position.
    Rotated text is appended after the page's upright text.
    """
    page = _dedupe_chars(_on_page(page))
    rotated = _rotated_text(page)
    upright = _upright_text(page.filter(lambda obj: not _is_rotated_char(obj)))
    return "\n".join(part for part in (upright, rotated) if part.strip())


def _upright_text(page: pdfplumber.page.Page) -> str:
    """Upright text in reading order, column by column on two-column pages."""
    words = page.extract_words()
    gutter = _find_gutter(words, page.width)
    if gutter is None:
        return _chars_text(page.chars)
    gutter_x0, gutter_x1 = gutter
    split_x = (gutter_x0 + gutter_x1) / 2

    # Vertical spans of rows that cross the gutter, merged where they overlap.
    spanning: list[list[float]] = []
    for word in sorted(words, key=lambda w: w["top"]):
        if word["x0"] < gutter_x1 and word["x1"] > gutter_x0:
            if spanning and word["top"] <= spanning[-1][1]:
                spanning[-1][1] = max(spanning[-1][1], word["bottom"])
            else:
                spanning.append([word["top"], word["bottom"]])

    # Pad the outer edges so characters touching the page boundary are kept.
    left_edge, right_edge = -1.0, page.width + 1
    parts: list[str] = []
    y = -1.0
    for span_top, span_bottom in spanning + [[page.height + 1, page.height + 1]]:
        if span_top > y:
            parts.append(_region_text(page, left_edge, y, split_x, span_top))
            parts.append(_region_text(page, split_x, y, right_edge, span_top))
        if span_bottom > span_top:
            parts.append(_region_text(page, left_edge, span_top, right_edge, span_bottom))
        y = max(y, span_bottom)
    return "\n".join(part for part in parts if part.strip())


@dataclass
class Chunk:
    doc_id: str
    chunk_id: str
    page_start: int
    page_end: int
    text: str


def _text_cache_files(cache_dir: Path, doc_id: str) -> list[Path]:
    """Text cache files for a document: "<doc_id>--<16 hex>.json"."""
    if not cache_dir.is_dir():
        return []
    pattern = re.compile(re.escape(doc_id) + r"--[0-9a-f]{16}\.json")
    return [p for p in cache_dir.iterdir() if pattern.fullmatch(p.name)]


class PDFDocument:
    """Extracted, page-indexed text for a single PDF.

    Extracting a long book takes up to a minute, so the text is saved to
    text_cache (when given) and read back from there by later server runs.
    The cache file's name includes the PDF's content hash, so a changed PDF
    never reuses stale text.
    """

    def __init__(
        self,
        doc_id: str,
        path: Path,
        text_cache: Path | None = None,
        stamp: tuple[int, int] | None = None,
    ):
        self.doc_id = doc_id
        self.path = path
        self.text_cache = text_cache
        # (size, mtime_ns) of the PDF this object was made for, so the index
        # can tell when the file has changed under it.
        self.stamp = stamp
        self._pages: list[str] | None = None
        self._normalized: list[str] | None = None
        # Background indexing and tool calls can ask for the text at once;
        # extract it only once.
        self._lock = threading.Lock()

    @property
    def pages(self) -> list[str]:
        if self._pages is None:
            with self._lock:
                if self._pages is None:
                    self._pages = self._load_cached_pages() or self._extract_and_cache()
        return self._pages

    def has_text(self) -> bool:
        """Whether the text is available without extracting it."""
        return self._pages is not None or bool(
            self.text_cache and self.text_cache.exists()
        )

    @property
    def normalized_pages(self) -> list[str]:
        """Pages normalized for literal matching (see _normalize_for_match)."""
        if self._normalized is None:
            self._normalized = [_normalize_for_match(page) for page in self.pages]
        return self._normalized

    def _load_cached_pages(self) -> list[str] | None:
        if not self.text_cache:
            return None
        try:
            data = json.loads(self.text_cache.read_text(encoding="utf-8"))
            return list(data["pages"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _extract_and_cache(self) -> list[str]:
        pages = self._extract_pages()
        if self.text_cache:
            try:
                self._write_cache(pages)
            except OSError:
                logger.exception("Couldn't save extracted text for %s", self.doc_id)
        return pages

    def _write_cache(self, pages: list[str]) -> None:
        cache_dir = self.text_cache.parent
        cache_dir.mkdir(parents=True, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(dir=cache_dir, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump({"doc_id": self.doc_id, "pages": pages}, handle)
            os.replace(temp_path, self.text_cache)
        except BaseException:
            Path(temp_path).unlink(missing_ok=True)
            raise
        # Drop text cached for earlier versions of this PDF.
        for old in _text_cache_files(cache_dir, self.doc_id):
            if old != self.text_cache:
                old.unlink(missing_ok=True)

    def _extract_pages(self) -> list[str]:
        pages: list[str] = []
        try:
            with pdfplumber.open(self.path) as pdf:
                for page in pdf.pages:
                    pages.append(_extract_page_text(page))
        except Exception:
            pages = []

        # Fall back to pypdf per-page if pdfplumber produced nothing usable.
        if not any(text.strip() for text in pages):
            reader = PdfReader(self.path)
            pages = [page.extract_text() or "" for page in reader.pages]

        return _remove_repeated_lines([_clean_extracted_text(text) for text in pages])

    def full_text(self) -> str:
        return "\n\n".join(self.pages)

    def word_count(self, page_number: int) -> int:
        return len(self.page_text(page_number).split())

    def is_mostly_visual(self, page_number: int) -> bool:
        return self.word_count(page_number) < VISUAL_PAGE_MAX_WORDS

    def page_text(self, page_number: int) -> str:
        if page_number < 1 or page_number > len(self.pages):
            raise ValueError(
                f"Page {page_number} out of range (document has {len(self.pages)} pages)."
            )
        return self.pages[page_number - 1]


def _chunk_pages(pages: list[str]) -> list[tuple[int, int, str]]:
    """Concatenate page text with page-boundary markers, then split into
    overlapping character-based chunks, tracking which pages each chunk spans.
    """
    boundaries: list[tuple[int, int]] = []  # (char_start, page_number)
    full_text_parts: list[str] = []
    offset = 0
    for i, page_text in enumerate(pages, start=1):
        boundaries.append((offset, i))
        full_text_parts.append(page_text)
        offset += len(page_text) + 2  # account for the join separator below
    full_text = "\n\n".join(full_text_parts)

    def page_for_offset(char_offset: int) -> int:
        page = 1
        for start, page_num in boundaries:
            if start <= char_offset:
                page = page_num
            else:
                break
        return page

    chunks: list[tuple[int, int, str]] = []
    start = 0
    text_len = len(full_text)
    if text_len == 0:
        return chunks

    while start < text_len:
        end = min(start + CHUNK_SIZE_CHARS, text_len)
        if end < text_len:
            window_end = end + _BOUNDARY_SEARCH_WINDOW
            # Prefer a paragraph break (closest thing to an "entry boundary"
            # in extracted text) over an arbitrary mid-paragraph sentence cut.
            next_para = full_text.find("\n\n", end, window_end)
            if next_para != -1:
                end = next_para
            else:
                next_period = full_text.find(". ", end, window_end)
                if next_period != -1:
                    end = next_period + 1

        chunk_text = full_text[start:end].strip()
        if chunk_text:
            page_start = page_for_offset(start)
            page_end = page_for_offset(max(end - 1, start))
            chunks.append((page_start, page_end, chunk_text))

        if end >= text_len:
            break
        start = max(end - CHUNK_OVERLAP_CHARS, start + 1)

    return chunks


_UUID_DIR_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def remove_legacy_chroma_files(persist_dir: Path) -> None:
    """Delete the search index left by earlier versions, which kept it in
    Chroma: chroma.sqlite3 and its per-collection segment folders. The text
    cache (text/) is kept, so nothing has to be re-extracted."""
    legacy_db = persist_dir / "chroma.sqlite3"
    if not legacy_db.exists():
        return
    for child in persist_dir.iterdir():
        if (
            child.is_dir()
            and _UUID_DIR_RE.fullmatch(child.name)
            and (child / "header.bin").exists()
        ):
            shutil.rmtree(child, ignore_errors=True)
    legacy_db.unlink(missing_ok=True)
    logger.info("Removed the old Chroma search index from %s", persist_dir)


class PDFIndex:
    """Indexes one or more PDFs for semantic search, backed by a vector
    store in persist_dir that several server processes can share. Documents
    are lazily parsed, chunked, and embedded on first access, and cached both
    in memory and on disk.
    """

    def __init__(self, pdf_dir: Path, persist_dir: Path):
        self.pdf_dir = pdf_dir
        self.persist_dir = persist_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        remove_legacy_chroma_files(persist_dir)

        self._store = VectorStore(
            persist_dir / VECTOR_STORE_FILE,
            SentenceTransformerEmbedder(EMBEDDING_MODEL_NAME),
        )
        self._collection = self._store.collection("pdf_chunks")
        self._init_state(text_dir=persist_dir / "text")
        self.prune_missing_documents()

    def _init_state(self, text_dir: Path | None = None) -> None:
        """In-memory state, separate from __init__ so tests can build an
        index around a fake collection. text_dir holds extracted page text
        (None disables the cache)."""
        self._text_dir = text_dir
        self._documents: dict[str, PDFDocument] = {}
        self._indexed_doc_ids: set[str] = set()
        # Guards the dicts below and _documents; per-document locks stop two
        # threads indexing the same document at once.
        self._lock = threading.Lock()
        self._doc_locks: dict[str, threading.Lock] = {}
        # path -> ((size, mtime_ns), content hash), so a file is only
        # re-read to hash it when it changes.
        self._hashes: dict[Path, tuple[tuple[int, int], str]] = {}
        # Background indexing queue, worked by one thread while non-empty.
        self._queue: deque[str] = deque()
        self._queued: set[str] = set()
        self._worker: threading.Thread | None = None
        # doc_id -> (content hash, error) for documents that failed to index;
        # not retried until the file changes.
        self._failed: dict[str, tuple[str, str]] = {}

    def get_collection(self, name: str):
        """Another collection in this index's vector store, using the same
        embedding model (e.g. for visual notes)."""
        return self._store.collection(name)

    def check_page(self, doc_id: str, page_number: int) -> None:
        """Raise ValueError unless the document exists and has this page.
        Cheaper than page_count, which extracts all the text."""
        path = self._get_document(doc_id).path
        count = page_images.page_count(path)
        if not 1 <= page_number <= count:
            raise ValueError(
                f"Page {page_number} out of range (document has {count} pages)."
            )

    def prune_missing_documents(self) -> list[str]:
        """Delete indexed chunks for documents no longer in the PDF directory
        (e.g. a PDF that was renamed or removed), so they don't linger on disk.
        Returns the pruned document ids.
        """
        indexed = self._collection.get(include=["metadatas"])
        indexed_doc_ids = {
            (meta or {}).get("doc_id") for meta in indexed["metadatas"]
        }
        stale = sorted(
            doc_id
            for doc_id in indexed_doc_ids - set(self.list_documents())
            if doc_id
        )
        if stale:
            self._collection.delete(where={"doc_id": {"$in": stale}})
        if self._text_dir is not None:
            for doc_id in set(indexed_doc_ids) - set(self.list_documents()):
                for cached in _text_cache_files(self._text_dir, doc_id or ""):
                    cached.unlink(missing_ok=True)
        return stale

    def _doc_id_for_path(self, path: Path) -> str:
        return re.sub(r"[^a-zA-Z0-9_-]", "_", path.stem)

    def list_documents(self) -> list[str]:
        return sorted(p.stem for p in self.pdf_dir.glob("*.pdf"))

    def _get_document(self, doc_id: str) -> PDFDocument:
        if not doc_id or "/" in doc_id or "\\" in doc_id:
            raise ValueError(f"Invalid document id '{doc_id}'.")
        if doc_id not in self.list_documents():
            raise ValueError(f"Unknown document '{doc_id}'.")
        path = self.pdf_dir / f"{doc_id}.pdf"
        try:
            path.resolve().relative_to(self.pdf_dir.resolve())
        except ValueError as exc:
            raise ValueError(
                f"Document '{doc_id}' is outside the PDF directory."
            ) from exc
        stat = path.stat()
        stamp = (stat.st_size, stat.st_mtime_ns)
        with self._lock:
            document = self._documents.get(doc_id)
        if document is not None and document.stamp == stamp:
            return document
        # New, or the PDF changed since its text was loaded.
        text_cache = None
        if self._text_dir is not None:
            content_hash = self._content_hash(path)
            text_cache = self._text_dir / f"{doc_id}--{content_hash}.json"
        with self._lock:
            current = self._documents.get(doc_id)
            if current is None or current.stamp != stamp:
                current = PDFDocument(doc_id, path, text_cache, stamp)
                self._documents[doc_id] = current
            return current

    def _content_hash(self, path: Path) -> str:
        stat = path.stat()
        stamp = (stat.st_size, stat.st_mtime_ns)
        with self._lock:
            cached = self._hashes.get(path)
        if cached and cached[0] == stamp:
            return cached[1]
        digest = hashlib.sha1(path.read_bytes())
        digest.update(f"index-v{INDEX_VERSION}".encode())
        content_hash = digest.hexdigest()[:16]
        with self._lock:
            self._hashes[path] = (stamp, content_hash)
        return content_hash

    def is_indexed(self, doc_id: str) -> bool:
        """Whether the document's current content is searchable, without
        indexing it."""
        document = self._get_document(doc_id)
        content_hash = self._content_hash(document.path)
        cache_key = f"{doc_id}:{content_hash}"
        if cache_key in self._indexed_doc_ids:
            return True
        # Indexed by an earlier run of the server? One stored chunk tells.
        existing = self._collection.get(
            where={"doc_id": doc_id}, limit=1, include=["metadatas"]
        )
        if existing["ids"] and (
            (existing["metadatas"][0] or {}).get("content_hash") == content_hash
        ):
            self._indexed_doc_ids.add(cache_key)
            return True
        return False

    def ensure_indexed(self, doc_id: str) -> None:
        """Chunk and embed the document into Chroma if not already done for
        this exact file content (re-indexes automatically if the PDF changed).
        """
        document = self._get_document(doc_id)
        content_hash = self._content_hash(document.path)
        cache_key = f"{doc_id}:{content_hash}"
        if cache_key in self._indexed_doc_ids:
            return
        with self._lock:
            doc_lock = self._doc_locks.setdefault(doc_id, threading.Lock())
        with doc_lock:
            if cache_key not in self._indexed_doc_ids:
                self._index_document(document, content_hash)
                self._indexed_doc_ids.add(cache_key)

    def _index_document(self, document: PDFDocument, content_hash: str) -> None:
        doc_id = document.doc_id
        existing = self._collection.get(
            where={"doc_id": doc_id}, limit=1, include=["metadatas"]
        )
        if existing["ids"]:
            existing_hash = (existing["metadatas"][0] or {}).get("content_hash")
            if existing_hash == content_hash:
                return

        chunks = _chunk_pages(document.pages)
        if not chunks:
            # Nothing to search; just drop chunks from an earlier version.
            if existing["ids"]:
                self._collection.delete(where={"doc_id": doc_id})
            return

        ids, texts, metadatas = [], [], []
        for i, (page_start, page_end, text) in enumerate(chunks):
            ids.append(f"{doc_id}:{content_hash}:{i}")
            texts.append(text)
            metadatas.append(
                {
                    "doc_id": doc_id,
                    "content_hash": content_hash,
                    "page_start": page_start,
                    "page_end": page_end,
                }
            )
        # Swap the old chunks (if the PDF changed) for the new ones in one
        # transaction, so another server process never sees half a book.
        self._collection.replace(
            where={"doc_id": doc_id}, ids=ids, documents=texts, metadatas=metadatas
        )

    # -- background indexing -----------------------------------------------

    def request_indexing(self, doc_ids: list[str]) -> None:
        """Queue documents to be indexed by a background thread, so a search
        across many documents doesn't wait minutes for all of them."""
        with self._lock:
            for doc_id in doc_ids:
                if doc_id not in self._queued:
                    self._queue.append(doc_id)
                    self._queued.add(doc_id)
            if self._queue and self._worker is None:
                self._worker = threading.Thread(
                    target=self._index_queue, name="pdf-indexer", daemon=True
                )
                self._worker.start()

    def index_all_in_background(self) -> None:
        """Queue every document, smallest file first so small books become
        searchable soonest. Already-indexed documents are skipped quickly."""
        documents = self.list_documents()
        documents.sort(key=lambda d: (self.pdf_dir / f"{d}.pdf").stat().st_size)
        self.request_indexing(documents)

    def _index_queue(self) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    self._worker = None
                    return
                doc_id = self._queue[0]
            try:
                if not self._failed_for_current_content(doc_id):
                    self.ensure_indexed(doc_id)
                    # Also make sure its text is cached for exact search,
                    # even if it was indexed by an earlier run.
                    self._get_document(doc_id).pages
                    self._failed.pop(doc_id, None)
            except Exception as exc:  # keep indexing the other documents
                logger.exception("Indexing %s failed", doc_id)
                try:
                    content_hash = self._content_hash(self._get_document(doc_id).path)
                except Exception:
                    content_hash = ""
                self._failed[doc_id] = (content_hash, str(exc))
            finally:
                with self._lock:
                    self._queue.popleft()
                    self._queued.discard(doc_id)

    def _failed_for_current_content(self, doc_id: str) -> str | None:
        """The indexing error for this document, if indexing its current
        content already failed."""
        failure = self._failed.get(doc_id)
        if failure is None:
            return None
        try:
            current = self._content_hash(self._get_document(doc_id).path)
        except (OSError, ValueError):
            return failure[1]
        return failure[1] if failure[0] == current else None

    # -- search --------------------------------------------------------------

    def search(
        self, query: str, doc_ids: list[str] | None = None, max_results: int = 8
    ) -> dict:
        """Semantic search over one, several, or (doc_ids=None) all
        documents, ranked together. A single document is indexed first if
        needed; when searching several, documents not indexed yet are queued
        for background indexing and listed under still_indexing instead of
        making the search wait for them."""
        if doc_ids is None:
            doc_ids = self.list_documents()
        doc_ids = list(dict.fromkeys(doc_ids))  # drop duplicates, keep order
        for doc_id in doc_ids:
            self._get_document(doc_id)  # validate before doing any work

        failed: dict[str, str] = {}
        if len(doc_ids) == 1:
            self.ensure_indexed(doc_ids[0])
            ready, pending = doc_ids, []
        else:
            ready, pending = [], []
            for doc_id in doc_ids:
                if self.is_indexed(doc_id):
                    ready.append(doc_id)
                elif error := self._failed_for_current_content(doc_id):
                    failed[doc_id] = error
                else:
                    pending.append(doc_id)
            self.request_indexing(pending)

        hits = []
        if ready:
            where = (
                {"doc_id": ready[0]}
                if len(ready) == 1
                else {"doc_id": {"$in": ready}}
            )
            results = self._collection.query(
                query_texts=[query], n_results=max_results, where=where
            )
            ids = results.get("ids", [[]])[0]
            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]
            for _id, text, meta, distance in zip(ids, docs, metas, distances):
                hits.append(
                    {
                        "document": meta["doc_id"],
                        "page_start": meta["page_start"],
                        "page_end": meta["page_end"],
                        "text": text,
                        "relevance_score": round(1 - distance, 4),
                    }
                )

        response: dict = {"results": hits}
        if pending:
            response["still_indexing"] = pending
        if failed:
            response["failed_to_index"] = failed
        return response

    def get_page(self, doc_id: str, page_number: int) -> str:
        return self._get_document(doc_id).page_text(page_number)

    def get_pages(self, doc_id: str) -> list[str]:
        """Every page's extracted text (index 0 = page 1)."""
        return list(self._get_document(doc_id).pages)

    def document_path(self, doc_id: str) -> Path:
        return self._get_document(doc_id).path

    def keyword_search(
        self,
        phrase: str,
        doc_ids: list[str] | None = None,
        max_results: int = 10,
        context_chars: int = 200,
    ) -> dict:
        """Find literal occurrences of a phrase across every page of one,
        several, or (doc_ids=None) all documents, ignoring case and
        typographic punctuation differences (curly vs. straight quotes, en/em
        dashes vs. hyphens). Complements semantic search: catches exact
        proper nouns (named items, factions, NPCs) that a short flavor-text
        mention can cause semantic search to rank low or miss entirely.

        Results are interleaved across documents (each one's first match,
        then each one's second, ...), and matches_per_document counts every
        occurrence, so one book can't crowd out the rest. As with search(),
        documents whose text isn't extracted yet are queued and listed under
        still_indexing when searching several.
        """
        if doc_ids is None:
            doc_ids = self.list_documents()
        doc_ids = list(dict.fromkeys(doc_ids))
        documents = [self._get_document(doc_id) for doc_id in doc_ids]
        needle = _normalize_for_match(phrase)
        if not needle.strip():
            raise ValueError("phrase must not be empty.")

        if len(documents) == 1:
            ready, pending = documents, []
        else:
            ready = [d for d in documents if d.has_text()]
            pending = [d.doc_id for d in documents if not d.has_text()]
            self.request_indexing(pending)

        per_document: dict[str, list[dict]] = {}
        counts: dict[str, int] = {}
        for document in ready:
            hits: list[dict] = []
            for page_number, haystack in enumerate(document.normalized_pages, start=1):
                page_text = document.pages[page_number - 1]
                start = 0
                while (idx := haystack.find(needle, start)) != -1:
                    if len(hits) < max_results:
                        snippet_start = max(idx - context_chars, 0)
                        snippet_end = min(
                            idx + len(phrase) + context_chars, len(page_text)
                        )
                        hits.append(
                            {
                                "document": document.doc_id,
                                "page": page_number,
                                "snippet": page_text[snippet_start:snippet_end].strip(),
                            }
                        )
                    counts[document.doc_id] = counts.get(document.doc_id, 0) + 1
                    start = idx + len(needle)
            if hits:
                per_document[document.doc_id] = hits

        results: list[dict] = []
        for rank in range(max_results):
            for hits in per_document.values():
                if rank < len(hits) and len(results) < max_results:
                    results.append(hits[rank])

        response: dict = {"results": results, "matches_per_document": counts}
        if pending:
            response["still_indexing"] = pending
        return response

    def get_summary_text(self, doc_id: str, max_pages: int = 3) -> str:
        document = self._get_document(doc_id)
        return "\n\n".join(document.pages[:max_pages])

    def page_count(self, doc_id: str) -> int:
        return len(self._get_document(doc_id).pages)

    def is_mostly_visual(self, doc_id: str, page_number: int) -> bool:
        return self._get_document(doc_id).is_mostly_visual(page_number)

    def visual_pages(self, doc_id: str) -> list[dict]:
        """Pages with little extractable text (maps, art, handouts), with
        their word count and number of picture regions."""
        document = self._get_document(doc_id)
        numbers = [
            n
            for n in range(1, len(document.pages) + 1)
            if document.is_mostly_visual(n)
        ]
        layouts = page_images.page_layouts(document.path, numbers)
        return [
            {
                "page": n,
                "words": document.word_count(n),
                "pictures": len(layout.pictures),
            }
            for n, layout in zip(numbers, layouts)
        ]

    def page_layout(self, doc_id: str, page_number: int) -> page_images.PageLayout:
        path = self._get_document(doc_id).path
        return page_images.page_layouts(path, [page_number])[0]

    def render_thumbnails(
        self, doc_id: str, first_page: int, count: int
    ) -> tuple[page_images.RenderedImage, int, int, int]:
        path = self._get_document(doc_id).path
        return page_images.render_contact_sheet(path, first_page, count)

    def render_page(
        self, doc_id: str, page_number: int, region: list[float] | None = None
    ) -> page_images.RenderedImage:
        path = self._get_document(doc_id).path
        return page_images.render_region(path, page_number, region)
