import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pdfplumber

from pdf_builder import PageSpec, TextSpec, build_pdf
from pdf_mcp_server.pdf_index import (
    PDFDocument,
    PDFIndex,
    _clean_extracted_text,
    _extract_page_text,
    _find_gutter,
    _remove_repeated_lines,
    _text_cache_files,
)


def _word(x0: float, x1: float, top: float) -> dict:
    return {"x0": x0, "x1": x1, "top": top, "bottom": top + 10}


class FindGutterTests(unittest.TestCase):
    PAGE_WIDTH = 612

    def test_detects_two_columns_with_full_width_heading(self) -> None:
        words = [_word(200, 420, 20)]  # heading crossing the gutter
        for row in range(30):
            top = 40 + row * 12
            words += [_word(50, 120, top), _word(130, 290, top)]
            words += [_word(320, 400, top), _word(410, 560, top)]

        gutter = _find_gutter(words, self.PAGE_WIDTH)

        self.assertIsNotNone(gutter)
        x0, x1 = gutter
        self.assertGreaterEqual(x0, 290)
        self.assertLessEqual(x1, 321)

    def test_single_column_prose_has_no_gutter(self) -> None:
        words = []
        for row in range(40):
            # Word boundaries shift per line, as in justified prose.
            offset = (row * 37) % 60
            words += [
                _word(50, 200 + offset, row * 12),
                _word(205 + offset, 380, row * 12),
                _word(385, 560, row * 12),
            ]

        self.assertIsNone(_find_gutter(words, self.PAGE_WIDTH))

    def test_sparse_page_has_no_gutter(self) -> None:
        words = [_word(50, 150, 100), _word(450, 550, 100)]

        self.assertIsNone(_find_gutter(words, self.PAGE_WIDTH))


class ExtractPageTextTests(unittest.TestCase):
    def extract(self, *texts: TextSpec) -> str:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = build_pdf(Path(temp_dir) / "page.pdf", [PageSpec(texts=list(texts))])
            with pdfplumber.open(path) as pdf:
                return _extract_page_text(pdf.pages[0])

    def test_space_drawn_over_the_next_letter_is_not_a_word_break(self) -> None:
        # Helvetica 12pt "Player-" ends at x=110. Layout software left a
        # space there, drawn under the "h" of "heroes".
        text = self.extract(
            TextSpec("Player-", x=72, y=700),
            TextSpec(" ", x=110, y=700),
            TextSpec("heroes", x=110, y=700),
        )

        self.assertEqual(text, "Player-heroes")

    def test_text_beyond_the_page_edge_is_ignored(self) -> None:
        # The facing page's text in a spread, drawn past this page's edge.
        text = self.extract(
            TextSpec("This page", x=72, y=700),
            TextSpec("Facing page", x=640, y=700),
        )

        self.assertEqual(text, "This page")

    def test_real_spaces_are_kept(self) -> None:
        self.assertEqual(
            self.extract(TextSpec("Player- heroes and Look- outs", x=72, y=700)),
            "Player- heroes and Look- outs",
        )

    def test_two_columns_around_a_full_width_table(self) -> None:
        texts = []
        for row in range(30):  # two columns of prose
            y = 740 - row * 12
            texts.append(TextSpec(f"left column line {row} text", x=50, y=y))
            texts.append(TextSpec(f"right column line {row} text", x=330, y=y))
        for row in range(7):  # a full-width table below them
            y = 360 - row * 12
            texts.append(
                TextSpec(f"Table row {row} with cells spanning the whole page width", x=50, y=y, size=11)
            )

        lines = self.extract(*texts).splitlines()

        self.assertEqual(lines[29], "left column line 29 text")
        self.assertEqual(lines[30], "right column line 0 text")
        self.assertTrue(lines[60].startswith("Table row 0"))

    def test_glyphs_drawn_twice_for_a_bold_effect_are_read_once(self) -> None:
        text = self.extract(
            TextSpec("PROPERTY DATABASE", x=72, y=700),
            TextSpec("PROPERTY DATABASE", x=72.4, y=700.3),
        )

        self.assertEqual(text, "PROPERTY DATABASE")

    def test_repeated_letters_in_tiny_print_are_kept(self) -> None:
        # At 3.4pt, the two l's in "Calling" sit under a point apart.
        text = self.extract(TextSpec("Calling Shadow Path", x=72, y=700, size=3.4))

        self.assertEqual(text, "Calling Shadow Path")

    def test_rotated_text_reads_in_its_own_direction(self) -> None:
        text = self.extract(
            TextSpec("Upright heading", x=72, y=700),
            # Rotated a quarter turn counterclockwise: runs up the page.
            TextSpec("Alcon Ent.", x=300, y=200, matrix=(0, 1, -1, 0)),
            # Rotated a quarter turn clockwise: runs down the page.
            TextSpec("Sector 5", x=500, y=600, matrix=(0, -1, 1, 0)),
        )

        lines = text.splitlines()
        self.assertEqual(lines[0], "Upright heading")
        self.assertEqual(" ".join(lines[1:]), "Alcon Ent. Sector 5")


    def test_letter_spaced_text_reads_as_words(self) -> None:
        text = self.extract(
            TextSpec("YUKON HOTEL", x=72, y=700, size=28, char_spacing=12),
            TextSpec("The stars are hidden", x=72, y=600, size=16, char_spacing=3),
        )

        self.assertEqual(text.splitlines(), ["YUKON HOTEL", "The stars are hidden"])

    def test_widely_spaced_labels_are_not_joined(self) -> None:
        # Grid labels spaced more than half the font size apart, with no
        # space characters between them.
        labels = [
            TextSpec(label, x=72 + 30 * i, y=700) for i, label in enumerate("ABCDE")
        ]

        self.assertEqual(self.extract(*labels), "A B C D E")

    def test_small_caps_heading_keeps_its_words(self) -> None:
        # Small caps: a full-size initial followed by smaller, slightly
        # letter-spaced capitals.
        text = self.extract(
            TextSpec("S", x=72, y=700, size=10),
            TextSpec("TRENGTH,", x=79, y=700, size=7, char_spacing=1.2),
            TextSpec("H", x=130, y=700, size=10),
            TextSpec("EART", x=138, y=700, size=7, char_spacing=1.2),
        )

        self.assertEqual(text, "STRENGTH, HEART")


class VisualPageTests(unittest.TestCase):
    def test_pages_with_few_words_are_mostly_visual(self) -> None:
        document = PDFDocument("doc", Path("doc.pdf"))
        document._pages = ["MAP A\nSector 5", "word " * 200]

        self.assertTrue(document.is_mostly_visual(1))
        self.assertFalse(document.is_mostly_visual(2))


class GetDocumentTests(unittest.TestCase):
    def test_accepts_document_stem_and_rejects_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            pdf_dir = root / "pdfs"
            pdf_dir.mkdir()
            (pdf_dir / "rulebook.pdf").touch()
            (root / "secret.pdf").touch()
            (pdf_dir / "linked.pdf").symlink_to(root / "secret.pdf")

            index = object.__new__(PDFIndex)
            index.pdf_dir = pdf_dir
            index._init_state()

            document = index._get_document("rulebook")

            self.assertEqual(document.path, pdf_dir / "rulebook.pdf")
            with self.assertRaises(ValueError):
                index._get_document("../secret")
            with self.assertRaises(ValueError):
                index._get_document("linked")


class _FakeCollection:
    def __init__(self, doc_ids: list[str]) -> None:
        self.doc_ids = doc_ids

    def get(self, include: list[str]) -> dict:
        return {"metadatas": [{"doc_id": doc_id} for doc_id in self.doc_ids]}

    def delete(self, where: dict) -> None:
        stale = set(where["doc_id"]["$in"])
        self.doc_ids = [d for d in self.doc_ids if d not in stale]


class PruneMissingDocumentsTests(unittest.TestCase):
    def test_removes_chunks_for_renamed_or_deleted_pdfs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_dir = Path(temp_dir)
            (pdf_dir / "FAGE.pdf").touch()

            index = object.__new__(PDFIndex)
            index.pdf_dir = pdf_dir
            index._init_state()
            index._collection = _FakeCollection(
                ["FAGE", "FAGE", "GRR6101_FAGE_Core", "removed"]
            )

            pruned = index.prune_missing_documents()

            self.assertEqual(pruned, ["GRR6101_FAGE_Core", "removed"])
            self.assertEqual(index._collection.doc_ids, ["FAGE", "FAGE"])


class FakeChunks:
    """In-memory stand-in for the pdf_chunks vector store collection. query()
    ranks chunks by how many query words they contain."""

    def __init__(self) -> None:
        self.items: dict[str, tuple[str, dict]] = {}

    @staticmethod
    def _matches(meta: dict, where: dict | None) -> bool:
        if not where:
            return True
        wanted = where["doc_id"]
        if isinstance(wanted, dict):
            return meta["doc_id"] in wanted["$in"]
        return meta["doc_id"] == wanted

    def add(self, ids, documents, metadatas) -> None:
        for id_, doc, meta in zip(ids, documents, metadatas):
            self.items[id_] = (doc, meta)

    def get(self, where=None, include=None, limit=None) -> dict:
        ids = [i for i, (_, m) in self.items.items() if self._matches(m, where)]
        ids = ids[:limit] if limit else ids
        return {"ids": ids, "metadatas": [self.items[i][1] for i in ids]}

    def delete(self, where) -> None:
        for id_ in self.get(where)["ids"]:
            del self.items[id_]

    def replace(self, where, ids, documents, metadatas) -> None:
        self.delete(where)
        self.add(ids, documents, metadatas)

    def query(self, query_texts, n_results, where=None) -> dict:
        words = set(query_texts[0].lower().split())
        ranked = sorted(
            (
                (-len(words & set(doc.lower().split())), id_)
                for id_, (doc, meta) in self.items.items()
                if self._matches(meta, where)
            )
        )[:n_results]
        ids = [id_ for _, id_ in ranked]
        return {
            "ids": [ids],
            "documents": [[self.items[i][0] for i in ids]],
            "metadatas": [[self.items[i][1] for i in ids]],
            "distances": [[0.25 for _ in ids]],
        }


class SearchTests(unittest.TestCase):
    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.pdf_dir = Path(temp_dir.name)
        for name, text in (
            ("CoreRules", "Replicants are stronger than humans."),
            ("Adventure", "The owl was stolen from the zoo."),
            ("Maps", "Floor plan of the hotel."),
        ):
            build_pdf(
                self.pdf_dir / f"{name}.pdf",
                [PageSpec(texts=[TextSpec(text, 72, 700)])],
            )
        self.index = object.__new__(PDFIndex)
        self.index.pdf_dir = self.pdf_dir
        self.index._init_state()
        self.index._collection = FakeChunks()

    def wait_for_background_indexing(self) -> None:
        while (worker := self.index._worker) is not None:
            worker.join(timeout=10)

    def test_single_document_is_indexed_and_searched_right_away(self) -> None:
        response = self.index.search("who stole the owl", ["Adventure"])

        self.assertEqual(
            response,
            {
                "results": [
                    {
                        "document": "Adventure",
                        "page_start": 1,
                        "page_end": 1,
                        "text": "The owl was stolen from the zoo.",
                        "relevance_score": 0.75,
                    }
                ]
            },
        )

    def test_unindexed_documents_are_indexed_in_the_background(self) -> None:
        self.index.ensure_indexed("CoreRules")

        first = self.index.search("replicants owl hotel")

        self.assertEqual([r["document"] for r in first["results"]], ["CoreRules"])
        self.assertEqual(sorted(first["still_indexing"]), ["Adventure", "Maps"])

        self.wait_for_background_indexing()
        second = self.index.search("replicants owl hotel")

        self.assertEqual(
            sorted(r["document"] for r in second["results"]),
            ["Adventure", "CoreRules", "Maps"],
        )
        self.assertNotIn("still_indexing", second)

    def test_documents_indexed_by_an_earlier_run_are_ready_immediately(
        self,
    ) -> None:
        for doc_id in ("CoreRules", "Adventure", "Maps"):
            self.index.ensure_indexed(doc_id)
        # A fresh index (as after restarting the server) over the same store.
        restarted = object.__new__(PDFIndex)
        restarted.pdf_dir = self.pdf_dir
        restarted._init_state()
        restarted._collection = self.index._collection

        with mock.patch.object(restarted, "_index_document") as reindex:
            response = restarted.search("replicants owl hotel")

        reindex.assert_not_called()
        self.assertNotIn("still_indexing", response)
        self.assertEqual(len(response["results"]), 3)

    def test_results_from_several_documents_are_ranked_together(self) -> None:
        for doc_id in ("CoreRules", "Adventure", "Maps"):
            self.index.ensure_indexed(doc_id)

        response = self.index.search(
            "the owl stolen from the zoo", ["Maps", "Adventure"], max_results=1
        )

        self.assertEqual(
            [r["document"] for r in response["results"]], ["Adventure"]
        )

    def test_a_document_that_fails_to_index_is_reported_not_retried(self) -> None:
        original = self.index._index_document

        def fail_for_maps(document, content_hash):
            if document.doc_id == "Maps":
                raise RuntimeError("corrupt PDF")
            original(document, content_hash)

        with (
            mock.patch.object(
                self.index, "_index_document", side_effect=fail_for_maps
            ),
            self.assertLogs("pdf_mcp_server.pdf_index", "ERROR"),
        ):
            self.index.index_all_in_background()
            self.wait_for_background_indexing()
            response = self.index.search("hotel")

        self.assertEqual(response["failed_to_index"], {"Maps": "corrupt PDF"})
        self.assertNotIn("still_indexing", response)
        self.assertIsNone(self.index._worker)

    def test_rejects_unknown_documents(self) -> None:
        with self.assertRaises(ValueError):
            self.index.search("anything", ["CoreRules", "Missing"])

    def test_pdf_is_only_rehashed_when_it_changes(self) -> None:
        path = self.pdf_dir / "Maps.pdf"
        with mock.patch.object(
            Path, "read_bytes", autospec=True, side_effect=Path.read_bytes
        ) as read:
            first = self.index._content_hash(path)
            self.index._content_hash(path)
            self.assertEqual(read.call_count, 1)

            build_pdf(path, [PageSpec(texts=[TextSpec("A new floor plan.", 72, 700)])])
            second = self.index._content_hash(path)

        self.assertEqual(read.call_count, 2)
        self.assertNotEqual(first, second)


class ExactSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        root = Path(temp_dir.name)
        self.pdf_dir = root / "pdfs"
        self.pdf_dir.mkdir()
        self.text_dir = root / "index" / "text"
        self.write("Adventure", ["Lok Tang runs the Yukon Hotel.", "Lok Tang is old."])
        self.write("CoreRules", ["Nobody here.", "Ask Lok Tang about rooms."])
        self.write("Maps", ["Yukon Hotel floor plan."])
        self.index = self.new_index()

    def write(self, name: str, pages: list[str]) -> Path:
        return build_pdf(
            self.pdf_dir / f"{name}.pdf",
            [PageSpec(texts=[TextSpec(text, 72, 700)]) for text in pages],
        )

    def new_index(self) -> PDFIndex:
        index = object.__new__(PDFIndex)
        index.pdf_dir = self.pdf_dir
        index._init_state(text_dir=self.text_dir)
        index._collection = FakeChunks()
        return index

    def load_all_text(self, index: PDFIndex) -> None:
        for doc_id in index.list_documents():
            index._get_document(doc_id).pages

    def test_searches_every_document_taking_turns(self) -> None:
        self.load_all_text(self.index)

        response = self.index.keyword_search("lok tang", max_results=2)

        self.assertEqual(
            [(r["document"], r["page"]) for r in response["results"]],
            [("Adventure", 1), ("CoreRules", 2)],
        )
        self.assertEqual(
            response["matches_per_document"], {"Adventure": 2, "CoreRules": 1}
        )
        self.assertIn(
            "Lok Tang runs the Yukon Hotel.", response["results"][0]["snippet"]
        )

    def test_single_document_is_read_right_away(self) -> None:
        response = self.index.keyword_search("yukon hotel", ["Maps"])

        self.assertEqual([r["page"] for r in response["results"]], [1])
        self.assertNotIn("still_indexing", response)

    def test_documents_without_text_yet_are_queued(self) -> None:
        self.index._get_document("Adventure").pages

        with mock.patch.object(self.index, "request_indexing") as queue:
            response = self.index.keyword_search("yukon hotel")

        queue.assert_called_once_with(["CoreRules", "Maps"])
        self.assertEqual(response["still_indexing"], ["CoreRules", "Maps"])
        self.assertEqual([r["document"] for r in response["results"]], ["Adventure"])

    def test_rejects_an_empty_phrase(self) -> None:
        with self.assertRaises(ValueError):
            self.index.keyword_search("  ", ["Maps"])

    def test_text_is_cached_for_the_next_server_run(self) -> None:
        self.load_all_text(self.index)
        restarted = self.new_index()

        with mock.patch.object(
            PDFDocument, "_extract_pages", side_effect=AssertionError("re-extracted")
        ):
            response = restarted.keyword_search("lok tang")

        self.assertNotIn("still_indexing", response)
        self.assertEqual(sum(response["matches_per_document"].values()), 3)

    def test_a_changed_pdf_is_read_again(self) -> None:
        self.assertEqual(self.index.get_page("Maps", 1), "Yukon Hotel floor plan.")
        old_cache = _text_cache_files(self.text_dir, "Maps")

        self.write("Maps", ["Runciter Zoological floor plan."])

        self.assertEqual(
            self.index.get_page("Maps", 1), "Runciter Zoological floor plan."
        )
        new_cache = _text_cache_files(self.text_dir, "Maps")
        self.assertEqual(len(new_cache), 1)
        self.assertNotEqual(new_cache, old_cache)

    def test_removed_pdfs_lose_their_cached_text(self) -> None:
        self.load_all_text(self.index)
        self.index._collection.add(
            ["x"], ["text"], [{"doc_id": "Maps", "content_hash": "h"}]
        )
        (self.pdf_dir / "Maps.pdf").unlink()

        self.index.prune_missing_documents()

        self.assertEqual(_text_cache_files(self.text_dir, "Maps"), [])
        self.assertEqual(len(_text_cache_files(self.text_dir, "Adventure")), 1)


if __name__ == "__main__":
    unittest.main()

class CleanTextTests(unittest.TestCase):
    def test_soft_hyphens(self) -> None:
        self.assertEqual(
            _clean_extracted_text("must con\u00ad\nsider the Look\u00adout"),
            "must consider the Lookout",
        )


class RemoveRepeatedLinesTests(unittest.TestCase):
    WATERMARK = "A. Buyer (Order #12345678)"

    def pages(self, count: int, body: str = "Rules text {n}.") -> list[str]:
        return [body.format(n=n) for n in range(count)]

    def test_removes_running_lines_at_page_edges(self) -> None:
        pages = [
            f"CHAPTER ONE • CHAPTER TWO\nRules text {n}.\nMore rules." for n in range(10)
        ]

        cleaned = _remove_repeated_lines(pages)

        self.assertEqual(cleaned[3], "Rules text 3.\nMore rules.")

    def test_removes_lines_on_nearly_every_page_wherever_they_are(self) -> None:
        # A running title that column ordering put mid-page.
        body = "Intro.\nLeft 1.\nLeft 2.\nLeft 3.\n{title}\nRight 1.\nRight 2.\nRight 3."
        pages = [body.format(title="THE ONE RING ROLEPLAYING") for _ in range(9)]
        pages.append(body.format(title="Other text here"))

        cleaned = _remove_repeated_lines(pages)

        self.assertNotIn("THE ONE RING ROLEPLAYING", cleaned[0])
        self.assertIn("Other text here", cleaned[9])

    def test_removes_purchase_watermarks_even_on_few_pages(self) -> None:
        pages = [f"Map {n}\n{self.WATERMARK}" for n in range(3)] + ["", ""]

        self.assertEqual(_remove_repeated_lines(pages), ["Map 0", "Map 1", "Map 2", "", ""])

    def test_keeps_recurring_content_mid_page(self) -> None:
        # A stat block heading on half the pages, never at an edge.
        stat_block = "Monster\nSize\nAC 12\nMOD SAVE MOD SAVE MOD SAVE\nSTR 10\nDEX 12\nCON 8\nActions."
        pages = [stat_block if n % 2 else "Prose.\nMore prose." for n in range(20)]

        self.assertEqual(_remove_repeated_lines(pages), pages)

    def test_keeps_short_lines_and_small_documents(self) -> None:
        short = [f"Name\nRules {n}." for n in range(10)]
        small = [f"page ¶ incorrect correct\nFix {n}." for n in range(6)]

        self.assertEqual(_remove_repeated_lines(short), short)
        self.assertEqual(_remove_repeated_lines(small), small)
