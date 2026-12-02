"""MCP server exposing tools for Claude to search and read local PDF files."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP, Image
from pydantic import BaseModel, Field

from pdf_mcp_server import outline, page_images, page_numbers, topic
from pdf_mcp_server.games import DocumentRole, GameDocument, GameLibrary
from pdf_mcp_server.page_numbers import PageRange
from pdf_mcp_server.pdf_index import PDFIndex
from pdf_mcp_server.visual_notes import NoteKind, VisualNote, VisualNotes

logger = logging.getLogger(__name__)

PDF_DIR = Path(os.environ.get("PDF_DIR", "./pdfs")).expanduser().resolve()
PERSIST_DIR = Path(
    os.environ.get("PDF_MCP_INDEX_DIR", "./.index")
).expanduser().resolve()

# Visual notes are the user's work, not a cache, so they live outside the
# (disposable) index directory.
NOTES_FILE = Path(
    os.environ.get("PDF_MCP_NOTES_FILE", "./notes/visual_notes.json")
).expanduser().resolve()

# Which PDFs belong to which game, and printed page number corrections: the
# user's work, like the notes.
GAMES_FILE = Path(
    os.environ.get("PDF_MCP_GAMES_FILE", "./games.json")
).expanduser().resolve()

# gather_topic: how many related pages outside the matched sections to list.
MAX_RELATED_PAGES = 40

# get_page_range limits, so one call can't flood the conversation.
MAX_RANGE_PAGES = 20
MAX_RANGE_CHARS = 60_000

mcp = FastMCP("pdf-reader")
_index = PDFIndex(pdf_dir=PDF_DIR, persist_dir=PERSIST_DIR)
_notes = VisualNotes(NOTES_FILE, _index.get_collection("visual_notes"))
_library = GameLibrary(GAMES_FILE)


def _printed_numbers(document: str) -> list[str | None]:
    """Printed page number of each PDF page of a document (index 0 = page
    1), None where unknown."""
    return page_numbers.printed_numbers(
        _index.document_path(document), _library.page_numbers(document)
    )


def _printed_lookup(documents: set[str]) -> dict[str, list[str | None]]:
    """Printed page numbers for several documents. A document whose numbers
    can't be read is left out, so results are still returned without them."""
    lookup = {}
    for document in documents:
        try:
            lookup[document] = _printed_numbers(document)
        except Exception:
            logger.exception("Couldn't read printed page numbers of %s", document)
    return lookup


def _printed(lookup: dict[str, list[str | None]], document: str, page: int) -> str | None:
    numbers = lookup.get(document, [])
    return numbers[page - 1] if 1 <= page <= len(numbers) else None


def _resolve_documents(
    document: str | list[str] | None, game: str | None
) -> list[str] | None:
    """The document ids to search: those given, a game's, or None for all."""
    if game is not None:
        if document is not None:
            raise ValueError("Pass document or game, not both.")
        ids = _library.game(game).document_ids()
        available = set(_index.list_documents())
        missing = [d for d in ids if d not in available]
        if missing:
            raise ValueError(
                f"Game '{game}' lists documents that aren't in the PDF folder "
                f"(renamed or removed?): {', '.join(missing)}. Register the "
                "game again with the current document ids from list_pdfs."
            )
        return ids
    return [document] if isinstance(document, str) else document


@mcp.tool()
def list_pdfs() -> str:
    """List the PDF documents currently available to search and read.

    Returns one document id per line.
    """
    # A list return is sent as one content block per id, which some clients
    # concatenate with no separator (e.g. "BREAK" + "FAGE" -> "BREAKFAGE").
    documents = _index.list_documents()
    return "\n".join(documents) if documents else "No PDFs available."


@mcp.tool()
def search_pdf(
    query: str,
    document: str | list[str] | None = None,
    max_results: int = 8,
    game: str | None = None,
) -> dict:
    """Semantically search PDF text for passages relevant to a query: one
    document, several, or every PDF at once, ranked together.

    Args:
        query: Natural-language question or keywords to search for.
        document: A document id as returned by list_pdfs (filename without
            .pdf), a list of them (e.g. every book for one game), or omit
            to search all PDFs.
        max_results: Maximum number of matching chunks to return (default 8).
        game: Instead of document, a game id from list_games, to search all
            of that game's books.

    Returns {"results": [...]}, each with document, page_start, page_end
    (PDF pages), printed_start and printed_end (the page numbers printed in
    the book, for citations; null when unknown), text, and relevance_score
    (higher is more relevant). When searching
    several documents, any not indexed yet are listed under still_indexing:
    they're being indexed in the background, so search one by name (which
    indexes it right away, in up to a minute for a long book) or retry
    shortly. Pictures aren't covered; use search_visual_notes for those.
    """
    # Wrapped in one object: a list return is sent as one content block per
    # entry, which some clients concatenate with no separator.
    try:
        doc_ids = _resolve_documents(document, game)
        response = _index.search(query, doc_ids, max_results=max_results)
    except ValueError as exc:
        return {"error": str(exc)}
    lookup = _printed_lookup({hit["document"] for hit in response["results"]})
    for hit in response["results"]:
        hit["printed_start"] = _printed(lookup, hit["document"], hit["page_start"])
        hit["printed_end"] = _printed(lookup, hit["document"], hit["page_end"])
    return response


@mcp.tool()
def get_pdf_page(document: str, page_number: int) -> str:
    """Get the raw extracted text of a single page from a PDF. To read
    several consecutive pages (a section or chapter), use get_page_range.

    Args:
        document: Document id as returned by list_pdfs.
        page_number: 1-based PDF page number.

    When the page's printed page number is known, it's given at the end,
    for citations.
    """
    try:
        text = _index.get_page(document, page_number) + _page_hint(
            document, page_number
        )
        printed = _printed(_printed_lookup({document}), document, page_number)
        if printed is not None:
            text += f"\n\n[Printed page number: {printed}]"
        return text
    except ValueError as exc:
        return f"Error: {exc}"


def _page_hint(document: str, page_number: int) -> str:
    """Visual notes recorded for a page, or a pointer to its image when it's
    mostly pictures; empty otherwise."""
    notes = _notes.list(document, page_number)
    if notes:
        return (
            "\n\n[Visual notes recorded for this page:\n"
            + "\n".join(_describe_note(note) for note in notes)
            + "]"
        )
    if _index.is_mostly_visual(document, page_number):
        return (
            f"\n\n[Note: page {page_number} has little extractable text, "
            "so it is probably a map, illustration, portrait, or handout. "
            "Use get_page_image to look at it.]"
        )
    return ""


@mcp.tool()
def get_page_range(document: str, first_page: int, last_page: int) -> dict:
    """Read consecutive pages of a PDF in one call: a whole section or
    chapter (find its pages with get_outline), or the pages around a search
    result.

    Args:
        document: Document id as returned by list_pdfs.
        first_page: First PDF page to read (1-based).
        last_page: Last PDF page to read, at most 20 pages after first_page.

    Returns {"pages": [...]}, each with page (PDF page), printed_page (the
    number printed in the book, for citations, or null when unknown), and
    text, which ends with the page's visual notes or a pointer to its image
    when it's mostly pictures. If the pages hold a lot of text, fewer are
    returned and next_page says where to continue.
    """
    try:
        if last_page < first_page:
            raise ValueError("last_page must not be before first_page.")
        if last_page - first_page + 1 > MAX_RANGE_PAGES:
            raise ValueError(
                f"At most {MAX_RANGE_PAGES} pages per call; ask for "
                f"{first_page}-{first_page + MAX_RANGE_PAGES - 1} first."
            )
        _index.get_page(document, last_page)  # validate before reading
        lookup = _printed_lookup({document})
        pages: list[dict] = []
        used = 0
        for page in range(first_page, last_page + 1):
            text = _index.get_page(document, page) + _page_hint(document, page)
            if pages and used + len(text) > MAX_RANGE_CHARS:
                return {"document": document, "pages": pages, "next_page": page}
            used += len(text)
            pages.append(
                {
                    "page": page,
                    "printed_page": _printed(lookup, document, page),
                    "text": text,
                }
            )
        return {"document": document, "pages": pages}
    except ValueError as exc:
        return {"error": str(exc)}


@mcp.tool()
def get_outline(
    document: str, max_depth: int = 2, section: str | None = None
) -> dict:
    """A PDF's table of contents, from its bookmarks: chapter and section
    titles with the pages each covers. Use it to find where a topic's rules
    live, then read them with get_page_range. Section titles also show the
    book's own terms for things (e.g. "Journey" rather than "travel"), which
    make better search_pdf queries.

    Args:
        document: Document id as returned by list_pdfs.
        max_depth: How many levels to show (default 2: chapters and their
            sections).
        section: Optional: show only the first section whose title contains
            this (ignoring case), with max_depth levels beneath it, e.g.
            section="Journey", max_depth=3.

    Returns {"entries": [...]} in book order, each with level (1 = top),
    title, start_page and end_page (PDF pages), and printed_start and
    printed_end (the numbers printed in the book, or null). end_page is
    the page before the next section starts, so it may share a page with
    that section. Some PDFs have no bookmarks; then entries is empty.
    """
    try:
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1.")
        entries = outline.read_outline(_index.document_path(document))
        if not entries:
            return {
                "document": document,
                "entries": [],
                "note": (
                    "This PDF has no bookmarks. Look for a contents page with "
                    "get_pdf_summary or get_page_range, or search with "
                    "search_pdf."
                ),
            }
        lookup = _printed_lookup({document})
        return {
            "document": document,
            "entries": [
                {
                    "level": e.level,
                    "title": e.title,
                    "start_page": e.start_page,
                    "end_page": e.end_page,
                    "printed_start": _printed(lookup, document, e.start_page),
                    "printed_end": _printed(lookup, document, e.end_page),
                }
                for e in outline.select(entries, max_depth, section)
            ],
        }
    except ValueError as exc:
        return {"error": str(exc)}


@mcp.tool()
def gather_topic(
    game: str,
    terms: list[str],
    queries: list[str] | None = None,
    max_search_results: int = 10,
) -> dict:
    """Map where a topic is covered in one game's books, as the first step
    of researching it: the sections whose titles name it, and related pages
    elsewhere. Returns locations and snippets, not full text: then read the
    sections with get_page_range, and the related pages that matter.

    Args:
        game: Game id from list_games.
        terms: The topic's words, in the book's own vocabulary where known,
            e.g. ["journey", "travel", "fatigue"]. A section matches when a
            word in its title starts with a term ("journey" matches
            "Journeys" and "Journey Roles").
        queries: Optional extra search_pdf queries, e.g. "how far can the
            company travel in a day". The terms are searched too, both by
            meaning and as exact text.
        max_search_results: Results per search query (default 10).

    Returns:
    - sections: matching outline sections with their PDF and printed page
      ranges, ancestors (path), subsections, and visual_pages (pages in the
      section that are mostly pictures, forms, or image tables: view them
      with get_page_image, their text is incomplete).
    - headings: subsection titles under the matches: the book's own terms
      for the topic's parts. Search with them to find more.
    - related_pages: pages outside those sections that searches found, most
      corroborated first, each with its section path, printed page, what
      found it, and a snippet. Up to 40; related_total gives the full count.
      Index and contents pages are left out (reference_pages_skipped).
    - still_indexing: books not searchable yet (search results miss them).

    Books without bookmarks contribute no sections, only related pages.
    """
    try:
        documents = _resolve_documents(None, game)
        pending: set[str] = set()

        def search(query: str, docs: list[str], n: int) -> list[dict]:
            response = _index.search(query, docs, max_results=n)
            pending.update(response.get("still_indexing", []))
            return response["results"]

        def exact(phrase: str, docs: list[str], n: int) -> list[dict]:
            response = _index.keyword_search(phrase, docs, max_results=n)
            pending.update(response.get("still_indexing", []))
            return response["results"]

        result = topic.gather(
            documents,
            terms,
            queries or [],
            lambda d: outline.read_outline(_index.document_path(d)),
            search,
            exact,
            max_search_results,
        )
        lookup = _printed_lookup(set(documents))
        for section in result["sections"]:
            doc = section["document"]
            section["printed_start"] = _printed(lookup, doc, section["start_page"])
            section["printed_end"] = _printed(lookup, doc, section["end_page"])
            section["visual_pages"] = [
                page
                for page in range(section["start_page"], section["end_page"] + 1)
                if _index.is_mostly_visual(doc, page)
            ]
        related = result["related_pages"]
        for item in related:
            item["printed_page"] = _printed(lookup, item["document"], item["page"])
        result["related_total"] = len(related)
        result["related_pages"] = related[:MAX_RELATED_PAGES]
        result["game"] = game
        if pending:
            result["still_indexing"] = sorted(pending)
        return result
    except ValueError as exc:
        return {"error": str(exc)}


class GameDocumentArg(BaseModel):
    document: str = Field(description="Document id as returned by list_pdfs.")
    role: DocumentRole = Field(
        default="core",
        description=(
            "core (rulebooks), supplement, adventure, errata, handout, map, "
            "or other."
        ),
    )


@mcp.tool()
def list_games() -> dict:
    """List the games registered in the library and the PDFs that make up
    each one. Pass a game's id as search_pdf's or find_exact_text's game to
    search all of its books."""
    available = set(_index.list_documents())
    return {
        "games": [
            {
                "id": game.id,
                "title": game.title,
                "documents": [
                    {
                        "document": d.document,
                        "role": d.role,
                        "available": d.document in available,
                    }
                    for d in game.documents
                ],
            }
            for game in _library.games()
        ]
    }


@mcp.tool()
def register_game(
    game: str, title: str, documents: list[GameDocumentArg]
) -> dict:
    """Add a game to the library, or replace its entry: an id, a title, and
    the PDFs that belong to it, each with its role. Then searches can be
    limited to the game with search_pdf(game=...).

    Args:
        game: Short id: lowercase letters and digits separated by hyphens,
            e.g. "the-one-ring-2e".
        title: The game's name, e.g. "The One Ring, Second Edition".
        documents: Every PDF of the game, as {"document": id from
            list_pdfs, "role": "core" | "supplement" | "adventure" |
            "errata" | "handout" | "map" | "other"}.
    """
    try:
        available = set(_index.list_documents())
        unknown = [d.document for d in documents if d.document not in available]
        if unknown:
            raise ValueError(
                f"Unknown document(s): {', '.join(unknown)}. Use the ids from "
                "list_pdfs."
            )
        entry, replaced = _library.register_game(
            game, title, [GameDocument(d.document, d.role) for d in documents]
        )
        return {
            "game": entry.id,
            "status": "updated" if replaced else "created",
            **entry.to_dict(),
        }
    except ValueError as exc:
        return {"error": str(exc)}


class PageRangeArg(BaseModel):
    first_pdf_page: int
    last_pdf_page: int
    first_printed_page: int | None = Field(
        description=(
            "Printed number of first_pdf_page; the following pages count up "
            "from it. null for pages with no printed number (covers, art)."
        )
    )


@mcp.tool()
def check_page_numbers(document: str) -> dict:
    """Compare a PDF's printed page numbers (used for citations) with the
    page numbers actually printed on its pages, and propose corrections.
    Run it once per book before citing it: many PDFs have no printed
    numbers built in, or wrong ones.

    Args:
        document: Document id as returned by list_pdfs.

    Returns source (where the current numbers come from: "corrections",
    "built-in", or "none"), the proposed ranges read from the pages'
    headers and footers (each with how many pages it was read from),
    outliers (pages whose number disagrees with their neighbours, usually a
    misreading), and disagreements: pages whose current printed number
    differs from the proposal. To apply a proposal, check a few of its pages
    with get_pdf_page, then pass the ranges (without evidence) to
    set_page_numbers. Pages with no number in their text (art, maps) are
    covered by the range around them.
    """
    try:
        path = _index.document_path(document)
        count, builtin = page_numbers.builtin_labels(path)
        corrections = _library.page_numbers(document)
        current = _printed_numbers(document)
        proposal = page_numbers.detect_printed_numbers(_index.get_pages(document))
        disagreements = []
        for r in proposal["ranges"]:
            for page in range(r["first_pdf_page"], r["last_pdf_page"] + 1):
                expected = str(r["first_printed_page"] + page - r["first_pdf_page"])
                if current[page - 1] != expected:
                    disagreements.append(
                        {
                            "pdf_page": page,
                            "current": current[page - 1],
                            "proposed": expected,
                        }
                    )
        return {
            "document": document,
            "pages": count,
            "source": (
                "corrections" if corrections else "built-in" if builtin else "none"
            ),
            "current_corrections": [r.to_dict() for r in corrections],
            "proposed_ranges": proposal["ranges"],
            "outliers": proposal["outliers"],
            "pages_with_number_in_text": proposal["pages_with_number"],
            "disagreement_count": len(disagreements),
            "disagreements": disagreements[:20],
        }
    except ValueError as exc:
        return {"error": str(exc)}


@mcp.tool()
def set_page_numbers(document: str, ranges: list[PageRangeArg]) -> dict:
    """Record a PDF's printed page numbers, replacing earlier corrections.
    They take precedence over the numbers built into the PDF; pages outside
    every range keep the built-in number, if any. An empty list removes the
    corrections. Use check_page_numbers to propose ranges.

    Args:
        document: Document id as returned by list_pdfs.
        ranges: Non-overlapping {"first_pdf_page", "last_pdf_page",
            "first_printed_page"} ranges. E.g. a book whose page 1 is the
            5th page of the PDF: [{"first_pdf_page": 5, "last_pdf_page":
            236, "first_printed_page": 1}]; to fix a single wrong page 216:
            [{"first_pdf_page": 216, "last_pdf_page": 216,
            "first_printed_page": 212}].
    """
    try:
        count, _ = page_numbers.builtin_labels(_index.document_path(document))
        validated = page_numbers.validate_ranges(
            [
                PageRange(r.first_pdf_page, r.last_pdf_page, r.first_printed_page)
                for r in ranges
            ],
            count,
        )
        _library.set_page_numbers(document, validated)
        current = _printed_numbers(document)
        return {
            "document": document,
            "ranges": [r.to_dict() for r in validated],
            "check": [
                {"pdf_page": page, "printed_page": current[page - 1]}
                for r in validated
                for page in sorted({r.first_pdf_page, r.last_pdf_page})
            ],
        }
    except ValueError as exc:
        return {"error": str(exc)}


def _describe_note(note: VisualNote) -> str:
    line = f"- [{note.kind}] {note.title}: {note.description}"
    if note.entities:
        line += f" (Named: {', '.join(note.entities)})"
    return line


@mcp.tool()
def find_exact_text(
    phrase: str,
    document: str | list[str] | None = None,
    max_results: int = 10,
    game: str | None = None,
) -> dict:
    """Find every occurrence of an exact phrase (e.g. a proper noun: an
    item, faction, or character name) in one PDF, several, or all of them.
    Matching ignores case and typographic punctuation differences (curly vs.
    straight quotes, dashes), so you don't need to guess the PDF's exact
    character variants.

    Use this when search_pdf's semantic search doesn't turn up a specific
    named term, when you need every place a name appears rather than the
    most similar excerpts, or to find which books mention it at all.

    Args:
        phrase: The exact text to search for.
        document: A document id as returned by list_pdfs, a list of them, or
            omit to search all PDFs.
        max_results: Maximum number of occurrences to return (default 10).
        game: Instead of document, a game id from list_games, to search all
            of that game's books.

    Returns {"results": [...]} with document, page (PDF page), printed_page
    (the number printed in the book, or null), and a snippet around each
    match, taking turns between documents so one book doesn't fill the
    list, and matches_per_document with every document's total count (more
    than the results shown, when there are many). When searching several
    documents, any whose text isn't ready yet are listed under
    still_indexing; search one by name to read it right away.
    """
    try:
        doc_ids = _resolve_documents(document, game)
        response = _index.keyword_search(phrase, doc_ids, max_results=max_results)
    except ValueError as exc:
        return {"error": str(exc)}
    lookup = _printed_lookup({hit["document"] for hit in response["results"]})
    for hit in response["results"]:
        hit["printed_page"] = _printed(lookup, hit["document"], hit["page"])
    return response


@mcp.tool()
def get_pdf_summary(document: str, max_pages: int = 3) -> str:
    """Get the text of the first few pages of a PDF, useful for a quick
    overview before doing targeted searches.

    Args:
        document: Document id as returned by list_pdfs.
        max_pages: Number of leading pages to return (default 3).
    """
    try:
        return _index.get_summary_text(document, max_pages=max_pages)
    except ValueError as exc:
        return f"Error: {exc}"


@mcp.tool()
def get_pdf_page_count(document: str) -> int:
    """Get the total number of pages in a PDF."""
    return _index.page_count(document)


@mcp.tool()
def find_visual_pages(document: str) -> dict:
    """List the pages of a PDF that are mostly pictures rather than text:
    maps, full-page art, character portraits, handouts. Their text can't be
    found with search_pdf or get_pdf_page, so view them with get_page_image.

    This only finds pages with little text. Maps and illustrations on pages
    that also have text (common in rulebooks and adventures) aren't listed:
    scan the book with get_page_thumbnails to spot those.

    When asked to catalogue a document's pictures (e.g. "catalog the
    maps"), record a note for each with record_visual_note, and:
    - Name the document(s) you'll work through before starting, if the
      request didn't say.
    - Call list_visual_notes first and skip pages that already have notes,
      unless asked to redo them.
    - Only record notes for pictures you have viewed with get_page_image
      or get_image; don't infer one page's picture from another's.
    - Skip pages that repeat another, such as identical card backs or
      blank backs; mention them in the related picture's note instead.
    - For long jobs (more than about 20 pages), work through about 10
      pages at a time, then report what you recorded and ask whether to
      continue, so the conversation doesn't run out of context partway.

    Args:
        document: Document id as returned by list_pdfs.

    Returns {"pages": [...]} with one entry per page: its page number, word
    count, and how many picture regions it has (0 usually means a blank page
    or a vector drawing, which get_page_image still shows).
    """
    # Wrapped in one object: a list return is sent as one content block per
    # entry, which some clients concatenate with no separator.
    try:
        return {"pages": _index.visual_pages(document)}
    except ValueError as exc:
        return {"error": str(exc)}


@mcp.tool()
def list_page_images(document: str, page_number: int) -> dict:
    """List the picture regions on a PDF page (illustrations, maps, photos,
    and also decorative borders), so you can zoom into one with get_image.

    Pieces of one picture that a PDF splits into strips or tiles are merged
    into a single region. Pictures covering nearly the whole page are listed
    first with full_page: true; these are often background textures, but
    can be a full-page map or illustration.

    Args:
        document: Document id as returned by list_pdfs.
        page_number: 1-based page number.

    Each picture has an index (for get_image) and a region: [x0, y0, x1, y1]
    as fractions of the page, (0, 0) top-left to (1, 1) bottom-right, which
    get_page_image also accepts. source_dpi is the embedded image's
    resolution; zooming in past it adds no detail.
    """
    try:
        layout = _index.page_layout(document, page_number)
        return {
            "page": page_number,
            "mostly_visual": _index.is_mostly_visual(document, page_number),
            "pictures": [
                {
                    "index": i,
                    "region": page_images.to_fractions(
                        p.bbox, layout.width, layout.height
                    ),
                    "full_page": p.full_page,
                    "source_dpi": p.source_dpi,
                    "pieces": p.pieces,
                }
                for i, p in enumerate(layout.pictures, start=1)
            ],
        }
    except ValueError as exc:
        return {"error": str(exc)}


def _image_result(
    document: str, page_number: int, region: list[float] | None
) -> list:
    rendered = _index.render_page(document, page_number, region)
    shown = region or [0, 0, 1, 1]
    caption = (
        f"{document}, page {page_number}, region {shown}: "
        f"{rendered.width_px}x{rendered.height_px} px at {rendered.dpi} dpi. "
        "To zoom in, call get_page_image with a smaller region, given as "
        "fractions of the whole page (not of this image)."
    )
    return [Image(data=rendered.data, format="jpeg"), caption]


@mcp.tool(structured_output=False)
def get_page_image(
    document: str, page_number: int, region: list[float] | None = None
) -> list:
    """Look at a PDF page as an image: maps, artwork, portraits, handouts,
    tables, or anything whose layout or pictures the extracted text misses.

    The image is at most 1568 px on its long edge, so small labels on a
    full-page map may be unreadable; pass a region to zoom in. The smaller
    the region, the higher the resolution it is rendered at.

    Args:
        document: Document id as returned by list_pdfs.
        page_number: 1-based page number.
        region: Optional [x0, y0, x1, y1] part of the page to show, as
            fractions of the page from (0, 0) top-left to (1, 1)
            bottom-right; e.g. [0.5, 0, 1, 0.5] is the top-right quarter.
            Omit for the whole page.
    """
    try:
        return _image_result(document, page_number, region)
    except ValueError as exc:
        return [f"Error: {exc}"]


@mcp.tool(structured_output=False)
def get_page_thumbnails(
    document: str, first_page: int = 1, count: int = 40
) -> list:
    """See up to 40 pages of a PDF at once as numbered thumbnails, to find
    which pages have maps, illustrations, portraits, or handouts, including
    on pages that also have text, which find_visual_pages misses. Thumbnails
    are too small to read; view a page you spot with get_page_image.

    Scanning a whole book this way is cheap: about one image per 40 pages.

    Args:
        document: Document id as returned by list_pdfs.
        first_page: First page to show (default 1).
        count: Number of pages to show, 1 to 40 (default 40).
    """
    try:
        sheet, first, last, total = _index.render_thumbnails(
            document, first_page, count
        )
    except ValueError as exc:
        return [f"Error: {exc}"]
    caption = (
        f"{document}, pages {first}-{last} of {total}, numbered in each "
        "thumbnail's top-left corner."
    )
    if last < total:
        caption += f" Next: first_page={last + 1}."
    return [Image(data=sheet.data, format="jpeg"), caption]


@mcp.tool(structured_output=False)
def get_image(document: str, page_number: int, image_index: int) -> list:
    """Look at one picture on a PDF page, cropped and zoomed to fill the
    image. Use list_page_images first to see the page's pictures and their
    index numbers.

    Args:
        document: Document id as returned by list_pdfs.
        page_number: 1-based page number.
        image_index: The picture's index from list_page_images.
    """
    try:
        layout = _index.page_layout(document, page_number)
        if not 1 <= image_index <= len(layout.pictures):
            raise ValueError(
                f"Page {page_number} has {len(layout.pictures)} picture(s); "
                f"image_index {image_index} is out of range."
            )
        picture = layout.pictures[image_index - 1]
        region = page_images.to_fractions(picture.bbox, layout.width, layout.height)
        return _image_result(document, page_number, region)
    except ValueError as exc:
        return [f"Error: {exc}"]


@mcp.tool()
def record_visual_note(
    document: str,
    page_number: int,
    kind: NoteKind,
    title: str,
    description: str,
    entities: list[str] | None = None,
    transcription: str = "",
    tags: list[str] | None = None,
    region: list[float] | None = None,
) -> dict:
    """Save what you saw in a picture (a map, character art, a handout) so it
    can be found later with search_visual_notes without viewing it again.
    Record a note after looking at a picture with get_page_image or
    get_image, describing only what is actually visible. Never record a
    note for a picture you haven't viewed in this conversation, e.g. by
    assuming it matches similar pages.

    There is one note per page region: recording again for the same page
    and region replaces the earlier note, so use this to correct one too.

    When cataloguing many pages, skip pages list_visual_notes shows are
    already done, and pages that repeat another (identical card backs,
    blank backs); mention those in the related picture's note instead. For
    long jobs (more than about 20 pages), work in batches of about 10
    pages: after each batch, report what you recorded and ask whether to
    continue.

    Args:
        document: Document id as returned by list_pdfs.
        page_number: 1-based page number.
        kind: What the picture is: map, character, creature, scene, item,
            handout, diagram, or other. A map shows physical space: where
            places are relative to each other or how to get between them,
            to scale or not (world, region, settlement, floor plan, battle,
            hex, and point-crawl maps). Connections that aren't spatial
            (factions, leads, crime boards, procedures) are a diagram, and a
            view of a place is a scene. Tag maps with their type: world map,
            regional map, settlement map, floor plan, battle map, hex map,
            point-crawl, or strip map.
        title: Short name, e.g. "Yukon Hotel floor plan" or "Ellis Vale
            mugshot".
        description: What it shows, specifically enough to answer questions
            later. For maps: the area, scale, rooms/areas and how they
            connect, exits, hazards, secret features, and the key. For
            people and creatures: appearance, clothing, gear, mood.
        entities: Names of people, places, items, and labeled areas it
            shows, spelled as in the picture or its caption.
        transcription: Text visible in the picture (labels, handout text),
            copied exactly.
        tags: Optional extra keywords (e.g. "rooftop", "sewer", "spoiler").
        region: The part of the page the note is about, as
            [x0, y0, x1, y1] page fractions (copy it from list_page_images
            or the region you viewed). Omit for the whole page.
    """
    try:
        _index.check_page(document, page_number)
        if region is not None:
            region = list(page_images.validate_region(region))
        note, replaced = _notes.record(
            document,
            page_number,
            kind,
            title,
            description,
            entities=entities,
            transcription=transcription,
            tags=tags,
            region=region,
        )
        return {"id": note.id, "status": "updated" if replaced else "created"}
    except ValueError as exc:
        return {"error": str(exc)}


@mcp.tool()
def search_visual_notes(
    query: str,
    document: str | None = None,
    kind: NoteKind | None = None,
    max_results: int = 8,
) -> dict:
    """Search the notes recorded about maps, artwork, and handouts: e.g.
    "which map has a sewer entrance", "what does Ellis Vale look like", or
    a name. Pictures aren't covered by search_pdf, so use this for anything
    visual. Exact matches of the query (e.g. a name) come first, then the
    most similar notes.

    Args:
        query: What to look for.
        document: Optional document id to search within; omit to search
            every document.
        kind: Optional filter: map, character, creature, scene, item,
            handout, diagram, or other.
        max_results: Maximum number of notes to return (default 8).

    If nothing relevant comes back, the picture may not have been
    catalogued yet: find_visual_pages and get_page_image can still find it.
    """
    try:
        results = _notes.search(
            query, document=document, kind=kind, max_results=max_results
        )
        return {"results": results}
    except ValueError as exc:
        return {"error": str(exc)}


@mcp.tool()
def list_visual_notes(
    document: str | None = None, page_number: int | None = None
) -> dict:
    """List recorded visual notes (id, page, kind, title), e.g. to see
    which pages of a document have already been catalogued.

    Args:
        document: Optional document id; omit to list notes for every
            document.
        page_number: Optional page to list notes for.
    """
    notes = _notes.list(document, page_number)
    return {
        "count": len(notes),
        "notes": [
            {
                "id": n.id,
                "document": n.document,
                "page": n.page,
                "region": n.region,
                "kind": n.kind,
                "title": n.title,
            }
            for n in notes
        ],
    }


@mcp.tool()
def delete_visual_note(note_id: str) -> dict:
    """Delete a visual note, e.g. one recorded for a decorative picture or
    the wrong page. To correct a note, record it again instead.

    Args:
        note_id: The note's id, from list_visual_notes or
            search_visual_notes.
    """
    try:
        note = _notes.delete(note_id)
        return {"deleted": note.id, "title": note.title}
    except ValueError as exc:
        return {"error": str(exc)}


_CATALOG_STEPS = """\
Catalogue {subject} in the PDF "{document}" ({scope}).

How to work:
1. {find_pages}
2. Call list_visual_notes for "{document}" and skip pages that already have
   notes, unless asked to redo them.
3. For each page: call get_page_image to see it. Use list_page_images and
   get_image, or a smaller region, to zoom in where detail matters. Call
   get_pdf_page for the page's caption or nearby text, to get names right.
4. Record one note per distinct picture with record_visual_note, passing
   the region you looked at (omit it for a whole-page picture). Skip
   decorative borders, backgrounds, and ornaments, and pages that repeat
   another (identical card backs, blank backs). Only record what you have
   viewed yourself.
5. Work in batches of about 10 pages. After each batch, report what you
   recorded in a line per note and ask whether to continue.

{guidance}
Describe only what you can see or what the book's text states; if a
label is unreadable even zoomed in, say so rather than guessing.
"""


def _catalog_prompt(document: str, pages: str, subject: str, guidance: str) -> str:
    if pages.strip():
        scope = f"pages {pages.strip()}"
        find_pages = f"Work through pages {pages.strip()}."
    else:
        scope = "the whole book"
        find_pages = (
            f'Find the pages to work through: call find_visual_pages for '
            f'"{document}" (pages that are mostly pictures), and scan the book '
            "with get_page_thumbnails, 40 pages per image, to spot pictures on "
            "pages that also have text. Say which pages you found before "
            "viewing them."
        )
    return _CATALOG_STEPS.format(
        subject=subject,
        document=document,
        scope=scope,
        find_pages=find_pages,
        guidance=guidance,
    )


@mcp.prompt()
def catalog_maps(document: str, pages: str = "") -> str:
    """Walk through a PDF's maps and record a searchable note for each."""
    return _catalog_prompt(
        document,
        pages,
        "the maps",
        """\
What counts as a map: a picture of physical space, showing where places
are relative to each other or how to get between them, whether or not
it's to scale. That includes world and regional maps, settlement and city
maps, building and dungeon floor plans, battle maps with zones or a grid,
hex maps, point-crawl maps (places joined by paths), and strip maps of a
route. It doesn't include pictures of non-spatial connections such as
faction webs, crime boards, or procedure flowcharts (record those as kind
"diagram" only if asked), or art showing a view of a place (kind "scene").

For each map, use kind "map" and record:
- title: what the map is of (e.g. "Yukon Hotel, room 314 floor plan").
- description: the area shown; scale and orientation if given; each
  labeled room or area and what is in it; how areas connect (doors,
  stairs, ladders, roads); entrances and exits; hazards, traps, secret
  doors; anything notable for play (cover, vantage points, loot).
- entities: every place name, labeled area, and map key entry.
- transcription: all text on the map, including the key, exactly.
- tags: its type, one or more of: world map, regional map, settlement
  map, floor plan, battle map, hex map, point-crawl, strip map. Add
  others that help find it (e.g. "player handout", "GM only").
""",
    )


@mcp.prompt()
def catalog_art(document: str, pages: str = "") -> str:
    """Walk through a PDF's illustrations and portraits and record a
    searchable note for each."""
    return _catalog_prompt(
        document,
        pages,
        "the artwork (character portraits, creatures, scenes, and items)",
        """\
For each picture, use kind "character", "creature", "scene", or "item" and
record:
- title: who or what it depicts; take the name from the caption or the
  page text when there is one (e.g. "Ellis Vale mugshot").
- description: appearance (build, face, hair, clothing, gear, notable
  marks), pose and mood; for scenes, the setting and what is happening.
  Write it so it could be read aloud to players or used to recognise
  the subject later.
- entities: names of the people, creatures, places, and items shown.
- tags: e.g. "portrait", "NPC", "villain", "player handout".
""",
    )


@mcp.prompt()
def transcribe_handouts(document: str, pages: str = "") -> str:
    """Walk through a PDF's player handouts and record each one's full text
    and contents."""
    return _catalog_prompt(
        document,
        pages,
        "the player handouts (letters, newspapers, photos, records, notes)",
        """\
For each handout, use kind "handout" and record:
- title: what it is (e.g. "Crime scene photo, Sector 5, 06-08-2037").
- transcription: all of its text, exactly and in reading order; zoom in
  to read small print.
- description: what it is, what it shows (describe photos in detail:
  people, objects, and clues visible), and anything it reveals.
- entities: people, places, organisations, and items it mentions or
  shows.
""",
    )


def main() -> None:
    # Index every PDF in the background, so searches across all of them
    # don't have to wait. Set PDF_MCP_BACKGROUND_INDEX=0 to only index a
    # document when it's first searched.
    if os.environ.get("PDF_MCP_BACKGROUND_INDEX", "1") != "0":
        _index.index_all_in_background()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
