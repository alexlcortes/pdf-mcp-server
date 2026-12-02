import asyncio
import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pdf_builder import PageSpec, build_pdf
from pdf_mcp_server.games import GameDocument, GameLibrary
from pdf_mcp_server.page_images import PageLayout, PictureRegion, RenderedImage
from pdf_mcp_server.visual_notes import VisualNotes
from test_visual_notes import FakeCollection

# server builds a real PDFIndex (vector store + embedding model) at import time.
with mock.patch("pdf_mcp_server.pdf_index.PDFIndex"):
    from pdf_mcp_server import server


class ListPdfsTests(unittest.TestCase):
    def call_list_pdfs(self, documents: list[str]):
        index = mock.Mock()
        index.list_documents.return_value = documents
        with mock.patch.object(server, "_index", index):
            content, _ = asyncio.run(server.mcp.call_tool("list_pdfs", {}))
        return content

    def test_returns_ids_in_a_single_newline_separated_block(self) -> None:
        content = self.call_list_pdfs(["BREAK", "FAGE"])

        self.assertEqual(len(content), 1)
        self.assertEqual(content[0].text, "BREAK\nFAGE")

    def test_reports_when_no_pdfs_are_available(self) -> None:
        content = self.call_list_pdfs([])

        self.assertEqual(len(content), 1)
        self.assertEqual(content[0].text, "No PDFs available.")



# Removed when the test process exits.
_NOTES_ROOT = tempfile.TemporaryDirectory()


def empty_notes() -> VisualNotes:
    temp_dir = tempfile.mkdtemp(dir=_NOTES_ROOT.name)
    return VisualNotes(Path(temp_dir) / "visual_notes.json", FakeCollection())


def empty_library() -> GameLibrary:
    return GameLibrary(Path(tempfile.mkdtemp(dir=_NOTES_ROOT.name)) / "games.json")


def call_tool(
    index: mock.Mock,
    name: str,
    args: dict,
    notes: VisualNotes | None = None,
    library: GameLibrary | None = None,
    printed: dict[str, list[str | None]] | None = None,
) -> list:
    """Call a tool with the index, notes, and game library replaced.
    printed gives each document's printed page numbers (default: none
    known)."""
    printed = printed or {}
    with (
        mock.patch.object(server, "_index", index),
        mock.patch.object(server, "_notes", notes or empty_notes()),
        mock.patch.object(server, "_library", library or empty_library()),
        mock.patch.object(
            server, "_printed_numbers", lambda doc: printed.get(doc, [])
        ),
    ):
        result = asyncio.run(server.mcp.call_tool(name, args))
    # Tools with structured output return (content, structured); others
    # return the content alone.
    return result[0] if isinstance(result, tuple) else result


def image_index() -> mock.Mock:
    index = mock.Mock()
    index.render_page.return_value = RenderedImage(
        data=b"jpeg-bytes", width_px=1200, height_px=1568, dpi=143
    )
    index.page_layout.return_value = PageLayout(
        width=600,
        height=800,
        pictures=[
            PictureRegion(
                bbox=(60, 200, 540, 600), pieces=2, source_dpi=150, full_page=False
            )
        ],
    )
    return index


class GetPageImageTests(unittest.TestCase):
    def test_returns_the_image_and_a_caption(self) -> None:
        index = image_index()

        content = call_tool(
            index,
            "get_page_image",
            {"document": "FAGE", "page_number": 3, "region": [0, 0, 0.5, 0.5]},
        )

        index.render_page.assert_called_once_with("FAGE", 3, [0, 0, 0.5, 0.5])
        self.assertEqual([block.type for block in content], ["image", "text"])
        self.assertEqual(content[0].mimeType, "image/jpeg")
        self.assertEqual(base64.b64decode(content[0].data), b"jpeg-bytes")
        self.assertIn("1200x1568 px at 143 dpi", content[1].text)

    def test_reports_invalid_region_as_text(self) -> None:
        index = image_index()
        index.render_page.side_effect = ValueError("region must be four numbers")

        content = call_tool(
            index,
            "get_page_image",
            {"document": "FAGE", "page_number": 3, "region": [0, 0, 1]},
        )

        self.assertEqual([block.type for block in content], ["text"])
        self.assertEqual(content[0].text, "Error: region must be four numbers")


class GetPageThumbnailsTests(unittest.TestCase):
    def test_returns_the_sheet_and_where_to_continue(self) -> None:
        index = mock.Mock()
        index.render_thumbnails.return_value = (
            RenderedImage(data=b"sheet", width_px=1500, height_px=1000, dpi=24),
            41,
            80,
            248,
        )

        content = call_tool(
            index, "get_page_thumbnails", {"document": "Ring", "first_page": 41}
        )

        index.render_thumbnails.assert_called_once_with("Ring", 41, 40)
        self.assertEqual([block.type for block in content], ["image", "text"])
        self.assertIn("pages 41-80 of 248", content[1].text)
        self.assertIn("Next: first_page=81.", content[1].text)

    def test_last_sheet_has_no_next_page(self) -> None:
        index = mock.Mock()
        index.render_thumbnails.return_value = (
            RenderedImage(data=b"sheet", width_px=1500, height_px=500, dpi=24),
            241,
            248,
            248,
        )

        content = call_tool(
            index, "get_page_thumbnails", {"document": "Ring", "first_page": 241}
        )

        self.assertNotIn("Next", content[1].text)


class GetImageTests(unittest.TestCase):
    def test_renders_the_listed_picture_region(self) -> None:
        index = image_index()

        content = call_tool(
            index, "get_image", {"document": "FAGE", "page_number": 3, "image_index": 1}
        )

        index.render_page.assert_called_once_with("FAGE", 3, [0.1, 0.25, 0.9, 0.75])
        self.assertEqual([block.type for block in content], ["image", "text"])

    def test_rejects_out_of_range_index(self) -> None:
        index = image_index()

        content = call_tool(
            index, "get_image", {"document": "FAGE", "page_number": 3, "image_index": 2}
        )

        index.render_page.assert_not_called()
        self.assertIn("has 1 picture(s)", content[0].text)


class SearchPdfTests(unittest.TestCase):
    def test_accepts_one_document_a_list_or_none(self) -> None:
        for document, doc_ids in (
            ("FAGE", ["FAGE"]),
            (["FAGE", "BREAK"], ["FAGE", "BREAK"]),
            (None, None),
        ):
            with self.subTest(document=document):
                index = mock.Mock()
                index.search.return_value = {"results": []}
                args = {"query": "initiative"}
                if document is not None:
                    args["document"] = document

                content = call_tool(index, "search_pdf", args)

                index.search.assert_called_once_with(
                    "initiative", doc_ids, max_results=8
                )
                self.assertEqual(len(content), 1)
                self.assertEqual(json.loads(content[0].text), {"results": []})


class FindExactTextTests(unittest.TestCase):
    def test_accepts_one_document_a_list_or_none(self) -> None:
        for document, doc_ids in (
            ("FAGE", ["FAGE"]),
            (["FAGE", "BREAK"], ["FAGE", "BREAK"]),
            (None, None),
        ):
            with self.subTest(document=document):
                index = mock.Mock()
                index.keyword_search.return_value = {"results": []}
                args = {"phrase": "Lok Tang"}
                if document is not None:
                    args["document"] = document

                content = call_tool(index, "find_exact_text", args)

                index.keyword_search.assert_called_once_with(
                    "Lok Tang", doc_ids, max_results=10
                )
                self.assertEqual(len(content), 1)


class FindVisualPagesTests(unittest.TestCase):
    def test_returns_all_pages_in_a_single_block(self) -> None:
        index = mock.Mock()
        index.visual_pages.return_value = [
            {"page": 1, "words": 12, "pictures": 1},
            {"page": 2, "words": 0, "pictures": 0},
        ]

        content = call_tool(index, "find_visual_pages", {"document": "Maps"})

        self.assertEqual(len(content), 1)
        self.assertIn('"page": 2', content[0].text)


class GetPdfPageTests(unittest.TestCase):
    def test_points_to_the_page_image_for_mostly_visual_pages(self) -> None:
        index = mock.Mock()
        index.get_page.return_value = "MAP A"
        index.is_mostly_visual.return_value = True

        content = call_tool(
            index, "get_pdf_page", {"document": "Maps", "page_number": 2}
        )

        self.assertTrue(content[0].text.startswith("MAP A\n\n[Note: page 2"))
        self.assertIn("get_page_image", content[0].text)

    def test_returns_plain_text_for_text_pages(self) -> None:
        index = mock.Mock()
        index.get_page.return_value = "Initiative works like this."
        index.is_mostly_visual.return_value = False

        content = call_tool(
            index, "get_pdf_page", {"document": "FAGE", "page_number": 2}
        )

        self.assertEqual(content[0].text, "Initiative works like this.")


    def test_includes_visual_notes_recorded_for_the_page(self) -> None:
        index = mock.Mock()
        index.get_page.return_value = "Map A"
        notes = empty_notes()
        notes.record(
            "Maps",
            2,
            "map",
            "Runciter's Zoo floor plan",
            "Animal enclosures around a central office.",
            entities=["Runciter's Zoological"],
        )

        content = call_tool(
            index, "get_pdf_page", {"document": "Maps", "page_number": 2}, notes
        )

        self.assertIn("[Visual notes recorded for this page:", content[0].text)
        self.assertIn(
            "- [map] Runciter's Zoo floor plan: Animal enclosures around a "
            "central office. (Named: Runciter's Zoological)",
            content[0].text,
        )


class VisualNoteToolTests(unittest.TestCase):
    def test_records_then_finds_a_note(self) -> None:
        index = mock.Mock()
        notes = empty_notes()

        recorded = call_tool(
            index,
            "record_visual_note",
            {
                "document": "Mugshots",
                "page_number": 2,
                "kind": "character",
                "title": "Ellis Vale mugshot",
                "description": "Gaunt man with a shaved head.",
                "entities": ["Ellis Vale"],
                "region": [0, 0, 1, 0.5],
            },
            notes,
        )
        found = call_tool(
            index, "search_visual_notes", {"query": "Ellis Vale"}, notes
        )

        index.check_page.assert_called_once_with("Mugshots", 2)
        status = json.loads(recorded[0].text)
        self.assertEqual(status["status"], "created")
        results = json.loads(found[0].text)["results"]
        self.assertEqual([r["id"] for r in results], [status["id"]])
        self.assertEqual(results[0]["region"], [0, 0, 1, 0.5])

    def test_rejects_a_page_outside_the_document(self) -> None:
        index = mock.Mock()
        index.check_page.side_effect = ValueError("Page 99 out of range")
        notes = empty_notes()

        content = call_tool(
            index,
            "record_visual_note",
            {
                "document": "Maps",
                "page_number": 99,
                "kind": "map",
                "title": "t",
                "description": "d",
            },
            notes,
        )

        self.assertEqual(json.loads(content[0].text), {"error": "Page 99 out of range"})
        self.assertEqual(notes.list(), [])

    def test_lists_and_deletes_notes(self) -> None:
        notes = empty_notes()
        note, _ = notes.record("Maps", 1, "map", "Hotel", "A hotel room.")

        listed = call_tool(
            mock.Mock(), "list_visual_notes", {"document": "Maps"}, notes
        )
        deleted = call_tool(
            mock.Mock(), "delete_visual_note", {"note_id": note.id}, notes
        )

        self.assertEqual(json.loads(listed[0].text)["count"], 1)
        self.assertEqual(json.loads(deleted[0].text)["deleted"], note.id)
        self.assertEqual(notes.list(), [])


class CatalogPromptTests(unittest.TestCase):
    def get_prompt(self, name: str, args: dict) -> str:
        result = asyncio.run(server.mcp.get_prompt(name, args))
        return result.messages[0].content.text

    def test_without_pages_finds_pages_by_text_and_thumbnails(self) -> None:
        text = self.get_prompt("catalog_maps", {"document": "Maps"})

        self.assertIn('call find_visual_pages for "Maps"', text)
        self.assertIn("get_page_thumbnails", text)
        self.assertIn("record_visual_note", text)
        self.assertIn('use kind "map"', text)

    def test_catalog_maps_defines_maps_and_their_type_tags(self) -> None:
        text = self.get_prompt("catalog_maps", {"document": "Ring"})

        self.assertIn("What counts as a map: a picture of physical space", text)
        self.assertIn("crime boards", text)
        self.assertIn('kind\n"diagram"', text)
        for tag in ("world map", "floor plan", "hex map", "point-crawl"):
            self.assertIn(tag, text)

    def test_with_pages_works_through_those_pages(self) -> None:
        for name in ("catalog_maps", "catalog_art", "transcribe_handouts"):
            with self.subTest(prompt=name):
                text = self.get_prompt(name, {"document": "BR", "pages": "3-7"})

                self.assertIn("Work through pages 3-7.", text)
                self.assertNotIn("find_visual_pages", text)



def result(content: list) -> dict:
    return json.loads(content[0].text)


def tor_library() -> GameLibrary:
    library = empty_library()
    library.register_game(
        "tor",
        "The One Ring",
        [GameDocument("TOR Core", "core"), GameDocument("Moria", "adventure")],
    )
    return library


class GameSearchTests(unittest.TestCase):
    def test_search_by_game_adds_printed_pages(self) -> None:
        index = mock.Mock()
        index.list_documents.return_value = ["BREAK", "Moria", "TOR Core"]
        index.search.return_value = {
            "results": [
                {"document": "TOR Core", "page_start": 2, "page_end": 3, "text": "x"},
                {"document": "Moria", "page_start": 1, "page_end": 1, "text": "y"},
            ]
        }

        content = call_tool(
            index,
            "search_pdf",
            {"query": "journey", "game": "tor"},
            library=tor_library(),
            printed={"TOR Core": [None, "1", "2"]},
        )

        index.search.assert_called_once_with(
            "journey", ["TOR Core", "Moria"], max_results=8
        )
        hits = result(content)["results"]
        self.assertEqual((hits[0]["printed_start"], hits[0]["printed_end"]), ("1", "2"))
        self.assertEqual((hits[1]["printed_start"], hits[1]["printed_end"]), (None, None))

    def test_exact_search_by_game_adds_printed_page(self) -> None:
        index = mock.Mock()
        index.list_documents.return_value = ["Moria", "TOR Core"]
        index.keyword_search.return_value = {
            "results": [{"document": "TOR Core", "page": 3, "snippet": "Guide"}],
            "matches_per_document": {"TOR Core": 1},
        }

        content = call_tool(
            index,
            "find_exact_text",
            {"phrase": "Guide", "game": "tor"},
            library=tor_library(),
            printed={"TOR Core": [None, "1", "2"]},
        )

        self.assertEqual(result(content)["results"][0]["printed_page"], "2")

    def test_game_errors(self) -> None:
        index = mock.Mock()
        index.list_documents.return_value = ["TOR Core"]  # Moria renamed
        for args, message in (
            ({"game": "tor", "document": "TOR Core"}, "not both"),
            ({"game": "break"}, "Unknown game"),
            ({"game": "tor"}, "Moria"),
        ):
            with self.subTest(args=args):
                content = call_tool(
                    index, "search_pdf", {"query": "q", **args}, library=tor_library()
                )
                self.assertIn(message, result(content)["error"])
        index.search.assert_not_called()


class GetPdfPagePrintedNumberTests(unittest.TestCase):
    def test_gives_the_printed_page_number(self) -> None:
        index = mock.Mock()
        index.get_page.return_value = "Journey rules."
        index.is_mostly_visual.return_value = False

        content = call_tool(
            index,
            "get_pdf_page",
            {"document": "TOR Core", "page_number": 2},
            printed={"TOR Core": [None, "108"]},
        )

        self.assertEqual(
            content[0].text, "Journey rules.\n\n[Printed page number: 108]"
        )


class GetPageRangeTests(unittest.TestCase):
    def index(self, pages: list[str]) -> mock.Mock:
        index = mock.Mock()

        def get_page(document, page):
            if not 1 <= page <= len(pages):
                raise ValueError(f"Page {page} out of range")
            return pages[page - 1]

        index.get_page.side_effect = get_page
        index.is_mostly_visual.side_effect = lambda doc, page: pages[page - 1] == "MAP"
        return index

    def test_returns_pages_with_printed_numbers_and_hints(self) -> None:
        index = self.index(["cover", "rules one", "MAP", "rules two"])

        content = call_tool(
            index,
            "get_page_range",
            {"document": "TOR Core", "first_page": 2, "last_page": 4},
            printed={"TOR Core": [None, "1", "2", "3"]},
        )

        pages = result(content)["pages"]
        self.assertEqual([p["page"] for p in pages], [2, 3, 4])
        self.assertEqual([p["printed_page"] for p in pages], ["1", "2", "3"])
        self.assertEqual(pages[0]["text"], "rules one")
        self.assertIn("get_page_image", pages[1]["text"])
        self.assertNotIn("next_page", result(content))

    def test_stops_at_the_character_budget(self) -> None:
        big = "x" * (server.MAX_RANGE_CHARS // 2 + 1)
        index = self.index([big, big, big])

        content = call_tool(
            index,
            "get_page_range",
            {"document": "D", "first_page": 1, "last_page": 3},
        )

        self.assertEqual(len(result(content)["pages"]), 1)
        self.assertEqual(result(content)["next_page"], 2)

    def test_rejects_bad_ranges(self) -> None:
        index = self.index(["a"] * 30)
        for first, last, message in (
            (3, 2, "must not be before"),
            (1, 21, "At most 20"),
            (25, 31, "out of range"),
        ):
            with self.subTest(first=first, last=last):
                content = call_tool(
                    index,
                    "get_page_range",
                    {"document": "D", "first_page": first, "last_page": last},
                )
                self.assertIn(message, result(content)["error"])


class OutlineToolTests(unittest.TestCase):
    def test_returns_entries_with_printed_pages(self) -> None:
        from test_outline import book_with_outline

        with tempfile.TemporaryDirectory() as temp_dir:
            index = mock.Mock()
            index.document_path.return_value = book_with_outline(Path(temp_dir))
            printed = {"Book": [str(n) for n in range(1, 21)]}

            top = result(
                call_tool(index, "get_outline", {"document": "Book", "max_depth": 1}, printed=printed)
            )
            section = result(
                call_tool(
                    index,
                    "get_outline",
                    {"document": "Book", "section": "journey roles"},
                    printed=printed,
                )
            )
            missing = result(
                call_tool(index, "get_outline", {"document": "Book", "section": "Combat"})
            )

        self.assertEqual([e["title"] for e in top["entries"]], ["Chapter 1: Rules", "Chapter 2: World", "Index"])
        self.assertEqual(
            section["entries"],
            [
                {
                    "level": 3,
                    "title": "B.1 Journey Roles",
                    "start_page": 6,
                    "end_page": 9,
                    "printed_start": "6",
                    "printed_end": "9",
                }
            ],
        )
        self.assertIn("Combat", missing["error"])

    def test_explains_missing_bookmarks(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            index = mock.Mock()
            index.document_path.return_value = build_pdf(
                Path(temp_dir) / "plain.pdf", [PageSpec()]
            )
            content = call_tool(index, "get_outline", {"document": "Plain"})

        self.assertEqual(result(content)["entries"], [])
        self.assertIn("no bookmarks", result(content)["note"])


class RegisterGameToolTests(unittest.TestCase):
    def test_registers_and_lists_a_game(self) -> None:
        index = mock.Mock()
        index.list_documents.return_value = ["Moria", "TOR Core"]
        library = empty_library()

        created = result(
            call_tool(
                index,
                "register_game",
                {
                    "game": "tor",
                    "title": "The One Ring",
                    "documents": [
                        {"document": "TOR Core"},
                        {"document": "Moria", "role": "adventure"},
                    ],
                },
                library=library,
            )
        )
        listed = result(call_tool(index, "list_games", {}, library=library))

        self.assertEqual(created["status"], "created")
        self.assertEqual(
            listed["games"][0]["documents"],
            [
                {"document": "TOR Core", "role": "core", "available": True},
                {"document": "Moria", "role": "adventure", "available": True},
            ],
        )

    def test_rejects_unknown_documents(self) -> None:
        index = mock.Mock()
        index.list_documents.return_value = ["TOR Core"]

        content = call_tool(
            index,
            "register_game",
            {"game": "tor", "title": "TOR", "documents": [{"document": "TOR"}]},
        )

        self.assertIn("Unknown document(s): TOR", result(content)["error"])


class PageNumberToolTests(unittest.TestCase):
    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        # 12 blank pages; the text below has printed numbers from PDF page 3.
        self.path = build_pdf(
            Path(temp_dir.name) / "book.pdf", [PageSpec() for _ in range(12)]
        )
        self.index = mock.Mock()
        self.index.document_path.return_value = self.path
        self.index.get_pages.return_value = ["cover", "credits"] + [
            f"rules\nmore\n{n - 2}" for n in range(3, 13)
        ]
        self.library = empty_library()

    def call(self, name: str, args: dict) -> dict:
        # Calls the tool function directly, so the real printed number
        # lookup reads the test PDF and the test library.
        with (
            mock.patch.object(server, "_library", self.library),
            mock.patch.object(server, "_index", self.index),
        ):
            return getattr(server, name)(**args)

    def test_check_proposes_and_set_applies(self) -> None:
        check = self.call("check_page_numbers", {"document": "Book"})

        self.assertEqual(check["source"], "none")
        self.assertEqual(
            check["proposed_ranges"],
            [{"first_pdf_page": 3, "last_pdf_page": 12, "first_printed_page": 1, "evidence": 10}],
        )
        self.assertEqual(check["disagreement_count"], 10)

        ranges = [
            server.PageRangeArg(first_pdf_page=1, last_pdf_page=2, first_printed_page=None),
            server.PageRangeArg(first_pdf_page=3, last_pdf_page=12, first_printed_page=1),
        ]
        applied = self.call("set_page_numbers", {"document": "Book", "ranges": ranges})
        recheck = self.call("check_page_numbers", {"document": "Book"})

        self.assertIn({"pdf_page": 12, "printed_page": "10"}, applied["check"])
        self.assertEqual(recheck["source"], "corrections")
        self.assertEqual(recheck["disagreement_count"], 0)

    def test_set_rejects_out_of_range_pages(self) -> None:
        bad = [server.PageRangeArg(first_pdf_page=3, last_pdf_page=13, first_printed_page=1)]

        response = self.call("set_page_numbers", {"document": "Book", "ranges": bad})

        self.assertIn("within pages 1-12", response["error"])
        self.assertEqual(self.library.page_numbers("Book"), [])


if __name__ == "__main__":
    unittest.main()
