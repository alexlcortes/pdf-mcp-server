import asyncio
import base64
import unittest
from unittest import mock

from pdf_mcp_server.page_images import PageLayout, PictureRegion, RenderedImage

# server builds a real PDFIndex (Chroma + embedding model) at import time.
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



def call_tool(index: mock.Mock, name: str, args: dict) -> list:
    with mock.patch.object(server, "_index", index):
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


if __name__ == "__main__":
    unittest.main()
