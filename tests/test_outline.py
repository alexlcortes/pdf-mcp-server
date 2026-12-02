import tempfile
import unittest
from pathlib import Path

from pypdf import PdfWriter

from pdf_builder import PageSpec, build_pdf
from pdf_mcp_server.outline import OutlineEntry, read_outline, select


def book_with_outline(directory: Path) -> Path:
    """20 pages: Chapter 1 (p1, sections A p2 and B p5, B.1 p6),
    Chapter 2 (p10, section C p10), Index (p18)."""
    path = build_pdf(directory / "book.pdf", [PageSpec() for _ in range(20)])
    writer = PdfWriter(clone_from=path)
    ch1 = writer.add_outline_item("Chapter 1: Rules", 0)
    writer.add_outline_item("Section A", 1, parent=ch1)
    b = writer.add_outline_item("Section­B\n Travel", 4, parent=ch1)
    writer.add_outline_item("B.1 Journey Roles", 5, parent=b)
    ch2 = writer.add_outline_item("Chapter 2: World", 9)
    writer.add_outline_item("Section C", 9, parent=ch2)
    writer.add_outline_item("Index", 17)
    with open(path, "wb") as handle:
        writer.write(handle)
    return path


class OutlineTests(unittest.TestCase):
    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.dir = Path(temp_dir.name)

    def test_reads_levels_titles_and_page_ranges(self) -> None:
        entries = read_outline(book_with_outline(self.dir))

        self.assertEqual(
            entries,
            [
                OutlineEntry(1, "Chapter 1: Rules", 1, 9),
                OutlineEntry(2, "Section A", 2, 4),
                OutlineEntry(2, "SectionB Travel", 5, 9),
                OutlineEntry(3, "B.1 Journey Roles", 6, 9),
                OutlineEntry(1, "Chapter 2: World", 10, 17),
                # Starts on its parent's page: ends there at the earliest.
                OutlineEntry(2, "Section C", 10, 17),
                OutlineEntry(1, "Index", 18, 20),
            ],
        )

    def test_no_bookmarks(self) -> None:
        path = build_pdf(self.dir / "plain.pdf", [PageSpec(), PageSpec()])

        self.assertEqual(read_outline(path), [])

    def test_select_by_depth_and_section(self) -> None:
        entries = read_outline(book_with_outline(self.dir))

        self.assertEqual(
            [e.title for e in select(entries, max_depth=1)],
            ["Chapter 1: Rules", "Chapter 2: World", "Index"],
        )
        self.assertEqual(
            [e.title for e in select(entries, max_depth=1, section="sectionb")],
            ["SectionB Travel", "B.1 Journey Roles"],
        )
        self.assertEqual(
            [e.title for e in select(entries, max_depth=1, section="chapter 1")],
            ["Chapter 1: Rules", "Section A", "SectionB Travel"],
        )
        with self.assertRaises(ValueError):
            select(entries, max_depth=2, section="Combat")


if __name__ == "__main__":
    unittest.main()
