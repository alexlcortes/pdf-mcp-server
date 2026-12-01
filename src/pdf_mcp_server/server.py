"""MCP server exposing tools for Claude to search and read local PDF files."""

from __future__ import annotations

import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP, Image

from pdf_mcp_server import page_images
from pdf_mcp_server.pdf_index import PDFIndex

PDF_DIR = Path(os.environ.get("PDF_DIR", "./pdfs")).expanduser().resolve()
PERSIST_DIR = Path(
    os.environ.get("PDF_MCP_INDEX_DIR", "./.index")
).expanduser().resolve()

mcp = FastMCP("pdf-reader")
_index = PDFIndex(pdf_dir=PDF_DIR, persist_dir=PERSIST_DIR)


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
def search_pdf(document: str, query: str, max_results: int = 8) -> list[dict]:
    """Semantically search a PDF for chunks of text relevant to a query.

    Args:
        document: Document id as returned by list_pdfs (filename without .pdf).
        query: Natural-language question or keywords to search for.
        max_results: Maximum number of matching chunks to return (default 8).

    Returns a list of matches, each with page_start, page_end, text, and
    relevance_score (higher is more relevant).
    """
    try:
        return _index.search(document, query, max_results=max_results)
    except ValueError as exc:
        return [{"error": str(exc)}]


@mcp.tool()
def get_pdf_page(document: str, page_number: int) -> str:
    """Get the raw extracted text of a single page from a PDF.

    Args:
        document: Document id as returned by list_pdfs.
        page_number: 1-based page number.
    """
    try:
        text = _index.get_page(document, page_number)
        if _index.is_mostly_visual(document, page_number):
            text += (
                f"\n\n[Note: page {page_number} has little extractable text, "
                "so it is probably a map, illustration, portrait, or handout. "
                "Use get_page_image to look at it.]"
            )
        return text
    except ValueError as exc:
        return f"Error: {exc}"


@mcp.tool()
def find_exact_text(
    document: str, phrase: str, max_results: int = 10
) -> list[dict]:
    """Find every occurrence of an exact phrase in a PDF (e.g. a proper noun:
    an item, faction, or character name). Matching ignores case and
    typographic punctuation differences (curly vs. straight quotes, dashes),
    so you don't need to guess the PDF's exact character variants.

    Use this when search_pdf's semantic search doesn't turn up a specific
    named term you're looking for, or when you need to confirm every place a
    name appears rather than just the most semantically similar excerpts.

    Args:
        document: Document id as returned by list_pdfs.
        phrase: The exact text to search for.
        max_results: Maximum number of occurrences to return (default 10).
    """
    try:
        return _index.keyword_search(document, phrase, max_results=max_results)
    except ValueError as exc:
        return [{"error": str(exc)}]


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


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
