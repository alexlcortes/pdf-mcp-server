import tempfile
import unittest
from pathlib import Path

import pdfplumber

from pdf_builder import PageSpec, TextSpec, build_pdf
from pdf_mcp_server.pdf_index import (
    PDFDocument,
    PDFIndex,
    _extract_page_text,
    _find_gutter,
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
            index._documents = {}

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
            index._collection = _FakeCollection(
                ["FAGE", "FAGE", "GRR6101_FAGE_Core", "removed"]
            )

            pruned = index.prune_missing_documents()

            self.assertEqual(pruned, ["GRR6101_FAGE_Core", "removed"])
            self.assertEqual(index._collection.doc_ids, ["FAGE", "FAGE"])


if __name__ == "__main__":
    unittest.main()