import unittest

from pdf_mcp_server.outline import OutlineEntry
from pdf_mcp_server.topic import gather, section_path

CORE = [
    OutlineEntry(1, "Chapter 4: Characteristics", 60, 79),
    OutlineEntry(2, "Fatigue", 73, 74),
    OutlineEntry(1, "Chapter 6: Adventuring Phases", 95, 120),
    OutlineEntry(2, "Council", 108, 111),
    OutlineEntry(2, "Journey", 112, 120),
    OutlineEntry(3, "The Travelling Company", 113, 113),
    OutlineEntry(4, "Journey Roles Table", 113, 113),
    OutlineEntry(3, "Journey Sequence", 113, 114),
    OutlineEntry(1, "Index", 238, 240),
]
MORIA = [
    OutlineEntry(1, "Chapter 3: Journeys in the Dark", 37, 54),
    OutlineEntry(2, "Marching Tests", 41, 41),
]


def outline_for(document: str) -> list[OutlineEntry]:
    return {"Core": CORE, "Moria": MORIA, "Plain": []}[document]


class FakeSearch:
    def __init__(self, hits: dict[str, list[dict]], exact: dict[str, list[dict]]):
        self.hits, self.exact_hits = hits, exact
        self.queries: list[str] = []

    def search(self, query, documents, n):
        self.queries.append(query)
        return [h for h in self.hits.get(query, []) if h["document"] in documents][:n]

    def exact(self, phrase, documents, n):
        return [h for h in self.exact_hits.get(phrase, []) if h["document"] in documents][:n]


def hit(document, start, end=None, score=0.5, text="text"):
    return {
        "document": document,
        "page_start": start,
        "page_end": end or start,
        "relevance_score": score,
        "text": text,
    }


class SectionPathTests(unittest.TestCase):
    def test_nested_and_sibling_sections(self) -> None:
        # Page 113 holds two sibling sections; the later one is reported.
        self.assertEqual(
            section_path(CORE, 113),
            ["Chapter 6: Adventuring Phases", "Journey", "Journey Sequence"],
        )
        self.assertEqual(
            section_path(CORE, 114),
            ["Chapter 6: Adventuring Phases", "Journey", "Journey Sequence"],
        )
        self.assertEqual(section_path(CORE, 109), ["Chapter 6: Adventuring Phases", "Council"])
        self.assertEqual(section_path(CORE, 5), [])


class GatherTests(unittest.TestCase):
    def run_gather(self, fake: FakeSearch, documents=("Core", "Moria"), queries=()):
        return gather(
            list(documents),
            ["journey", "fatigue"],
            list(queries),
            outline_for,
            fake.search,
            fake.exact,
        )

    def test_matching_sections_with_their_subsections(self) -> None:
        result = self.run_gather(FakeSearch({}, {}))

        self.assertEqual(
            [(s["document"], s["title"], s["start_page"], s["end_page"]) for s in result["sections"]],
            [
                ("Core", "Fatigue", 73, 74),
                ("Core", "Journey", 112, 120),
                ("Moria", "Chapter 3: Journeys in the Dark", 37, 54),
            ],
        )
        journey = result["sections"][1]
        self.assertEqual(journey["path"], ["Chapter 6: Adventuring Phases"])
        self.assertEqual(
            journey["subsections"],
            ["The Travelling Company", "Journey Roles Table", "Journey Sequence"],
        )
        self.assertIn("Marching Tests", result["headings"])

    def test_related_pages_exclude_covered_pages_and_rank_by_corroboration(self) -> None:
        fake = FakeSearch(
            {
                "journey fatigue": [
                    hit("Core", 113, score=0.9),  # inside Journey: skipped
                    hit("Core", 189, score=0.6, text="Travelling in the Chetwood"),
                    hit("Core", 130, score=0.4, text="Loremaster advice"),
                ],
                "how far in a day": [hit("Core", 130, score=0.5)],
            },
            {"journey": [{"document": "Core", "page": 130, "snippet": "journey"},
                         {"document": "Moria", "page": 40, "snippet": "x"}]},
        )

        result = self.run_gather(fake, queries=["how far in a day"])

        pages = [(r["document"], r["page"]) for r in result["related_pages"]]
        self.assertEqual(pages, [("Core", 130), ("Core", 189)])  # Moria 40 is covered
        top = result["related_pages"][0]
        self.assertEqual(
            top["found_by"],
            ["search: how far in a day", "search: journey fatigue", "exact: journey"],
        )
        self.assertEqual(top["relevance_score"], 0.5)
        self.assertEqual(top["section"], [])  # page 130 is past Chapter 6
        self.assertEqual(result["queries_run"], ["how far in a day", "journey fatigue"])

    def test_index_and_contents_pages_are_skipped(self) -> None:
        fake = FakeSearch({"journey fatigue": [hit("Core", 239), hit("Core", 130)]}, {})

        result = self.run_gather(fake)

        self.assertEqual([r["page"] for r in result["related_pages"]], [130])
        self.assertEqual(result["reference_pages_skipped"], 1)

    def test_books_without_bookmarks_only_contribute_related_pages(self) -> None:
        fake = FakeSearch({"journey fatigue": [hit("Plain", 3)]}, {})

        result = self.run_gather(fake, documents=["Plain"])

        self.assertEqual(result["sections"], [])
        self.assertEqual([r["page"] for r in result["related_pages"]], [3])

    def test_needs_a_term(self) -> None:
        with self.assertRaises(ValueError):
            gather(["Core"], [" "], [], outline_for, FakeSearch({}, {}).search, FakeSearch({}, {}).exact)


if __name__ == "__main__":
    unittest.main()
