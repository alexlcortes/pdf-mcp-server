"""MCP server exposing tools for Claude to search and read local PDF files."""

from __future__ import annotations

import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP, Image

from pdf_mcp_server import page_images
from pdf_mcp_server.pdf_index import PDFIndex
from pdf_mcp_server.visual_notes import NoteKind, VisualNote, VisualNotes

PDF_DIR = Path(os.environ.get("PDF_DIR", "./pdfs")).expanduser().resolve()
PERSIST_DIR = Path(
    os.environ.get("PDF_MCP_INDEX_DIR", "./.index")
).expanduser().resolve()

# Visual notes are the user's work, not a cache, so they live outside the
# (disposable) index directory.
NOTES_FILE = Path(
    os.environ.get("PDF_MCP_NOTES_FILE", "./notes/visual_notes.json")
).expanduser().resolve()

mcp = FastMCP("pdf-reader")
_index = PDFIndex(pdf_dir=PDF_DIR, persist_dir=PERSIST_DIR)
_notes = VisualNotes(NOTES_FILE, _index.get_collection("visual_notes"))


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
) -> dict:
    """Semantically search PDF text for passages relevant to a query: one
    document, several, or every PDF at once, ranked together.

    Args:
        query: Natural-language question or keywords to search for.
        document: A document id as returned by list_pdfs (filename without
            .pdf), a list of them (e.g. every book for one game), or omit
            to search all PDFs.
        max_results: Maximum number of matching chunks to return (default 8).

    Returns {"results": [...]}, each with document, page_start, page_end,
    text, and relevance_score (higher is more relevant). When searching
    several documents, any not indexed yet are listed under still_indexing:
    they're being indexed in the background, so search one by name (which
    indexes it right away, in up to a minute for a long book) or retry
    shortly. Pictures aren't covered; use search_visual_notes for those.
    """
    # Wrapped in one object: a list return is sent as one content block per
    # entry, which some clients concatenate with no separator.
    doc_ids = [document] if isinstance(document, str) else document
    try:
        return _index.search(query, doc_ids, max_results=max_results)
    except ValueError as exc:
        return {"error": str(exc)}


@mcp.tool()
def get_pdf_page(document: str, page_number: int) -> str:
    """Get the raw extracted text of a single page from a PDF.

    Args:
        document: Document id as returned by list_pdfs.
        page_number: 1-based page number.
    """
    try:
        text = _index.get_page(document, page_number)
        notes = _notes.list(document, page_number)
        if notes:
            text += "\n\n[Visual notes recorded for this page:\n"
            text += "\n".join(_describe_note(note) for note in notes) + "]"
        elif _index.is_mostly_visual(document, page_number):
            text += (
                f"\n\n[Note: page {page_number} has little extractable text, "
                "so it is probably a map, illustration, portrait, or handout. "
                "Use get_page_image to look at it.]"
            )
        return text
    except ValueError as exc:
        return f"Error: {exc}"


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

    Returns {"results": [...]} with document, page, and a snippet around
    each match, taking turns between documents so one book doesn't fill the
    list, and matches_per_document with every document's total count (more
    than the results shown, when there are many). When searching several
    documents, any whose text isn't ready yet are listed under
    still_indexing; search one by name to read it right away.
    """
    doc_ids = [document] if isinstance(document, str) else document
    try:
        return _index.keyword_search(phrase, doc_ids, max_results=max_results)
    except ValueError as exc:
        return {"error": str(exc)}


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
