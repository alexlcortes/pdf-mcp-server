"""Gather where a topic is covered across one game's books: the sections
whose titles name it (read those whole), and related pages elsewhere found
by searching (rules a topic depends on, tables, advice in another chapter).

Outline first, because search alone misses pages: retrieving The One Ring's
journey rules, queries in a reader's words reached 11 of 20 key pages and
queries in the book's own terms 16, while reading the sections the outline
names covers all of theirs. Section headings also supply the book's own
terms, which make better queries.

This returns a map (sections, pages, snippets), not the text: the caller
reads what it needs with get_page_range.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from pdf_mcp_server.outline import OutlineEntry

# (query, document ids, max results) -> search_pdf-style hits.
SearchFn = Callable[[str, list[str], int], list[dict]]
# (phrase, document ids, max results) -> find_exact_text-style hits.
ExactFn = Callable[[str, list[str], int], list[dict]]

# Headings collected per section, to keep the vocabulary list short.
_MAX_HEADINGS = 40
_SNIPPET_CHARS = 240

# Reference pages list every term, so they'd top every related-pages list.
_REFERENCE_SECTIONS = re.compile(r"^(index|contents|table of contents)$", re.I)


def _term_pattern(terms: list[str]) -> re.Pattern:
    # A term matches at the start of a word: "journey" matches "Journeys"
    # and "Journey Roles", not "sojourney".
    alternatives = "|".join(re.escape(t.strip().lower()) for t in terms if t.strip())
    return re.compile(rf"\b(?:{alternatives})")


def section_path(entries: list[OutlineEntry], page: int) -> list[str]:
    """Titles of the outline entries containing a page, outermost first.
    When sibling sections share the page (one ends and the next starts on
    it), the later one is given."""
    path: list[str] = []
    for entry in entries:
        if entry.start_page <= page <= entry.end_page:
            # Entries are in book order, so a deeper entry containing the
            # page follows its ancestors; drop siblings that ended earlier.
            del path[entry.level - 1 :]
            path.append(entry.title)
    return path


@dataclass
class _Related:
    document: str
    page: int
    found_by: list[str] = field(default_factory=list)
    best_score: float = 0.0
    exact_matches: int = 0
    snippet: str = ""


def gather(
    documents: list[str],
    terms: list[str],
    queries: list[str],
    outline_for: Callable[[str], list[OutlineEntry]],
    search: SearchFn,
    exact: ExactFn,
    max_search_results: int = 10,
) -> dict:
    if not [t for t in terms if t.strip()]:
        raise ValueError("Give at least one term, e.g. ['journey', 'travel'].")
    pattern = _term_pattern(terms)

    sections: list[dict] = []
    covered: dict[str, set[int]] = {d: set() for d in documents}
    headings: list[str] = []
    outlines = {d: outline_for(d) for d in documents}
    for document, entries in outlines.items():
        i = 0
        while i < len(entries):
            entry = entries[i]
            if not pattern.search(entry.title.lower()):
                i += 1
                continue
            # A matching section, with everything under it.
            children = []
            j = i + 1
            while j < len(entries) and entries[j].level > entry.level:
                children.append(entries[j])
                j += 1
            sections.append(
                {
                    "document": document,
                    "title": entry.title,
                    "path": section_path(entries, entry.start_page)[: entry.level - 1],
                    "start_page": entry.start_page,
                    "end_page": entry.end_page,
                    "subsections": [c.title for c in children],
                }
            )
            covered[document].update(range(entry.start_page, entry.end_page + 1))
            for c in children:
                if c.title not in headings:
                    headings.append(c.title)
            i = j  # the children are covered by this section

    related: dict[tuple[str, int], _Related] = {}

    reference_pages: set[tuple[str, int]] = set()

    def note(document: str, page: int, label: str) -> _Related | None:
        if page in covered.get(document, ()):
            return None
        path = section_path(outlines[document], page)
        if path and _REFERENCE_SECTIONS.match(path[0].strip()):
            reference_pages.add((document, page))
            return None
        item = related.setdefault((document, page), _Related(document, page))
        if label not in item.found_by:
            item.found_by.append(label)
        return item

    all_queries = list(dict.fromkeys([*queries, " ".join(terms)]))
    for query in all_queries:
        for hit in search(query, documents, max_search_results):
            for page in range(hit["page_start"], hit["page_end"] + 1):
                item = note(hit["document"], page, f"search: {query}")
                if item is None:
                    continue
                score = hit.get("relevance_score", 0.0)
                if score > item.best_score:
                    item.best_score = score
                    item.snippet = hit["text"][:_SNIPPET_CHARS]
    for term in terms:
        for hit in exact(term, documents, 500):
            item = note(hit["document"], hit["page"], f"exact: {term}")
            if item is None:
                continue
            item.exact_matches += 1
            if not item.snippet:
                item.snippet = hit["snippet"][:_SNIPPET_CHARS]

    ranked = sorted(
        related.values(),
        key=lambda r: (-len(r.found_by), -r.exact_matches, -r.best_score),
    )
    return {
        "documents": documents,
        "sections": sections,
        "headings": headings[:_MAX_HEADINGS],
        "related_pages": [
            {
                "document": r.document,
                "page": r.page,
                "section": section_path(outlines[r.document], r.page),
                "found_by": r.found_by,
                "exact_matches": r.exact_matches,
                "relevance_score": round(r.best_score, 4),
                "snippet": r.snippet,
            }
            for r in ranked
        ],
        "reference_pages_skipped": len(reference_pages),
        "queries_run": all_queries,
    }
