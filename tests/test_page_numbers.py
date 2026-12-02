import tempfile
import unittest
from pathlib import Path

from pypdf import PdfWriter

from pdf_builder import PageSpec, build_pdf
from pdf_mcp_server.page_numbers import (
    PageRange,
    builtin_labels,
    detect_printed_numbers,
    printed_numbers,
    validate_ranges,
)


def blank_pdf(directory: Path, pages: int, labelled: bool = False) -> Path:
    """A PDF of blank pages; labelled ones have two unnumbered cover pages
    ("Cover", "Inside") and then printed pages 1, 2, 3..."""
    path = build_pdf(directory / "book.pdf", [PageSpec() for _ in range(pages)])
    if labelled:
        writer = PdfWriter(clone_from=path)
        writer.set_page_label(0, 0, prefix="Cover")
        writer.set_page_label(1, 1, prefix="Inside")
        writer.set_page_label(2, pages - 1, style="/D", start=1)
        with open(path, "wb") as handle:
            writer.write(handle)
    return path


class PrintedNumbersTests(unittest.TestCase):
    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.dir = Path(temp_dir.name)

    def test_unknown_without_builtin_labels(self) -> None:
        path = blank_pdf(self.dir, 4)

        self.assertEqual(builtin_labels(path), (4, None))
        self.assertEqual(printed_numbers(path, []), [None] * 4)

    def test_uses_builtin_labels(self) -> None:
        path = blank_pdf(self.dir, 5, labelled=True)

        self.assertEqual(
            printed_numbers(path, []), ["Cover", "Inside", "1", "2", "3"]
        )

    def test_corrections_take_precedence(self) -> None:
        path = blank_pdf(self.dir, 6, labelled=True)
        corrections = [PageRange(1, 2, None), PageRange(5, 6, 40)]

        self.assertEqual(
            printed_numbers(path, corrections), [None, None, "1", "2", "40", "41"]
        )


class ValidateRangesTests(unittest.TestCase):
    def test_sorts_valid_ranges(self) -> None:
        ranges = [PageRange(10, 12, 5), PageRange(1, 9, None)]

        self.assertEqual(
            validate_ranges(ranges, 12), [PageRange(1, 9, None), PageRange(10, 12, 5)]
        )

    def test_rejects_bad_ranges(self) -> None:
        for ranges in (
            [PageRange(0, 3, 1)],
            [PageRange(3, 2, 1)],
            [PageRange(1, 13, 1)],
            [PageRange(1, 5, 1), PageRange(5, 6, 9)],
            [PageRange(1, 2, -1)],
        ):
            with self.subTest(ranges=ranges), self.assertRaises(ValueError):
                validate_ranges(ranges, 12)

    def test_round_trips_through_dicts(self) -> None:
        r = PageRange(5, 236, 1)
        self.assertEqual(PageRange.from_dict(r.to_dict()), r)
        self.assertIsNone(PageRange.from_dict({"first_pdf_page": 1, "last_pdf_page": 2}).first_printed_page)


def page(body: str, footer: str | None) -> str:
    return body if footer is None else f"{body}\nmore rules text\n{footer}"


class DetectPrintedNumbersTests(unittest.TestCase):
    def test_finds_an_offset_with_unnumbered_pages_and_an_outlier(self) -> None:
        pages = ["COVER", "Credits", "Contents 4 9 12", "Map"]  # pdf 1-4
        for pdf_page in range(5, 31):
            printed = pdf_page - 4
            if pdf_page in (12, 13):  # full-page art, no number
                pages.append("A lone picture caption")
            elif pdf_page == 20:  # misread folio
                pages.append(page("Journey rules", "61"))
            else:
                pages.append(page("Journey rules", str(printed)))

        result = detect_printed_numbers(pages)

        self.assertEqual(
            result["ranges"],
            [
                {
                    "first_pdf_page": 5,
                    "last_pdf_page": 30,
                    "first_printed_page": 1,
                    "evidence": 23,
                }
            ],
        )
        self.assertEqual(result["outliers"], [])  # 61 fits no common offset
        self.assertEqual(result["pages_with_number"], 23)

    def test_reports_a_disagreeing_page_between_agreeing_ones(self) -> None:
        pages = ["cover"] * 4 + [page("text", str(n - 4)) for n in range(5, 21)]
        pages += [page("text", str(n)) for n in range(21, 25)]  # offset 0 x4
        pages[9] = page("text", "10")  # pdf 10: offset 0, between offset-4 pages

        result = detect_printed_numbers(pages)

        self.assertIn({"pdf_page": 10, "read_as": 10}, result["outliers"])
        self.assertEqual(
            [(r["first_pdf_page"], r["last_pdf_page"], r["first_printed_page"]) for r in result["ranges"]],
            [(5, 20, 1), (21, 24, 21)],
        )

    def test_number_in_header(self) -> None:
        pages = [f"{n + 10}\nChapter heading\nbody text" for n in range(1, 8)]

        result = detect_printed_numbers(pages)

        self.assertEqual(result["ranges"][0]["first_printed_page"], 11)

    def test_no_numbers(self) -> None:
        self.assertEqual(
            detect_printed_numbers(["just prose", "more prose"]),
            {"ranges": [], "outliers": [], "pages_with_number": 0},
        )


if __name__ == "__main__":
    unittest.main()
