import asyncio
import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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


def call_tool(
    index: mock.Mock, name: str, args: dict, notes: VisualNotes | None = None
) -> list:
    with (
        mock.patch.object(server, "_index", index),
        mock.patch.object(server, "_notes", notes or empty_notes()),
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


if __name__ == "__main__":
    unittest.main()
