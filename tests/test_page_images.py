import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from pdf_mcp_server import page_images
from pdf_builder import ImageSpec, PageSpec, build_pdf

RED = (255, 0, 0)
BLUE = (0, 0, 255)


class PdfTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp_dir.cleanup)

    def pdf(self, *pages: PageSpec) -> Path:
        return build_pdf(Path(self._temp_dir.name) / "test.pdf", list(pages))


class PageLayoutTests(PdfTestCase):
    def test_reports_picture_positions_as_shown_for_each_page_rotation(self) -> None:
        # A 200x100pt picture near the top-left of an unrotated 612x792 page.
        image = ImageSpec(x=100, y=600, width=200, height=100)
        path = self.pdf(
            *(PageSpec(images=[image], rotate=rotate) for rotate in (0, 90, 180, 270))
        )

        layouts = page_images.page_layouts(path, [1, 2, 3, 4])

        expected = {
            0: (100, 92, 300, 192),
            90: (600, 100, 700, 300),
            180: (312, 600, 512, 700),
            270: (92, 312, 192, 512),
        }
        for layout, (rotate, bbox) in zip(layouts, expected.items()):
            with self.subTest(rotate=rotate):
                self.assertEqual(len(layout.pictures), 1)
                self.assertEqual(
                    tuple(round(v) for v in layout.pictures[0].bbox), bbox
                )

    def test_positions_are_relative_to_the_crop_box(self) -> None:
        path = self.pdf(
            PageSpec(
                images=[ImageSpec(x=100, y=600, width=200, height=100)],
                cropbox=(50, 50, 562, 742),
            )
        )

        layout = page_images.page_layouts(path, [1])[0]

        self.assertEqual((layout.width, layout.height), (512, 692))
        self.assertEqual(
            tuple(round(v) for v in layout.pictures[0].bbox), (50, 42, 250, 142)
        )

    def test_merges_tiles_of_one_picture_and_skips_tiny_ornaments(self) -> None:
        path = self.pdf(
            PageSpec(
                images=[
                    # One illustration sliced into two touching strips.
                    ImageSpec(x=100, y=500, width=200, height=50),
                    ImageSpec(x=100, y=550, width=200, height=50),
                    # A separate picture elsewhere on the page.
                    ImageSpec(x=100, y=100, width=150, height=150),
                    # A small bullet icon.
                    ImageSpec(x=400, y=400, width=10, height=10),
                ]
            )
        )

        pictures = page_images.page_layouts(path, [1])[0].pictures

        self.assertEqual(len(pictures), 2)
        top, bottom = pictures
        self.assertEqual(top.pieces, 2)
        self.assertEqual(tuple(round(v) for v in top.bbox), (100, 192, 300, 292))
        self.assertEqual(bottom.pieces, 1)
        self.assertFalse(top.full_page or bottom.full_page)

    def test_lists_full_page_pictures_first_without_merging_them(self) -> None:
        path = self.pdf(
            PageSpec(
                images=[
                    ImageSpec(x=100, y=100, width=150, height=150, color=BLUE),
                    ImageSpec(x=0, y=0, width=612, height=792),  # background
                ]
            )
        )

        pictures = page_images.page_layouts(path, [1])[0].pictures

        self.assertEqual([p.full_page for p in pictures], [True, False])
        self.assertEqual(pictures[1].pieces, 1)

    def test_rejects_out_of_range_page(self) -> None:
        path = self.pdf(PageSpec())

        with self.assertRaises(ValueError):
            page_images.page_layouts(path, [2])


class RenderRegionTests(PdfTestCase):
    def decode(self, rendered: page_images.RenderedImage) -> Image.Image:
        image = Image.open(io.BytesIO(rendered.data))
        self.assertEqual(image.format, "JPEG")
        self.assertEqual(image.size, (rendered.width_px, rendered.height_px))
        return image.convert("RGB")

    def test_whole_page_fits_the_size_limit(self) -> None:
        path = self.pdf(PageSpec())

        rendered = page_images.render_region(path, 1)

        image = self.decode(rendered)
        self.assertLessEqual(max(image.size), page_images.MAX_IMAGE_EDGE_PX)
        self.assertGreaterEqual(max(image.size), page_images.MAX_IMAGE_EDGE_PX - 2)
        self.assertAlmostEqual(image.width / image.height, 612 / 792, places=2)

    def test_region_crops_to_that_part_of_the_page(self) -> None:
        # Red fills the top-left quarter of the page, blue the bottom-right.
        path = self.pdf(
            PageSpec(
                images=[
                    ImageSpec(x=0, y=396, width=306, height=396, color=RED),
                    ImageSpec(x=306, y=0, width=306, height=396, color=BLUE),
                ]
            )
        )

        top_left = self.decode(page_images.render_region(path, 1, [0, 0, 0.5, 0.5]))
        bottom_right = self.decode(
            page_images.render_region(path, 1, [0.5, 0.5, 1, 1])
        )

        for image, color in ((top_left, RED), (bottom_right, BLUE)):
            center = image.getpixel((image.width // 2, image.height // 2))
            for got, want in zip(center, color):
                self.assertAlmostEqual(got, want, delta=20)

    def test_smaller_regions_render_at_higher_resolution_up_to_a_cap(self) -> None:
        path = self.pdf(PageSpec())

        whole = page_images.render_region(path, 1)
        quarter = page_images.render_region(path, 1, [0, 0, 0.5, 0.5])
        tiny = page_images.render_region(path, 1, [0, 0, 0.01, 0.01])

        self.assertAlmostEqual(quarter.dpi, whole.dpi * 2, delta=1)
        self.assertEqual(tiny.dpi, page_images.MAX_RENDER_DPI)

    def test_rejects_invalid_regions(self) -> None:
        path = self.pdf(PageSpec())

        for region in ([0, 0, 1], [0.5, 0, 0.5, 1], [0, 0, 1.5, 1], [-0.1, 0, 1, 1]):
            with self.subTest(region=region), self.assertRaises(ValueError):
                page_images.render_region(path, 1, region)

    def test_rejects_out_of_range_page(self) -> None:
        path = self.pdf(PageSpec())

        with self.assertRaises(ValueError):
            page_images.render_region(path, 0)


class ContactSheetTests(PdfTestCase):
    def test_fits_the_size_limit_and_reports_the_pages_shown(self) -> None:
        path = self.pdf(*(PageSpec() for _ in range(45)))

        sheet, first, last, total = page_images.render_contact_sheet(path, 1)
        rest, next_first, next_last, _ = page_images.render_contact_sheet(path, 41)

        self.assertEqual((first, last, total), (1, 40, 45))
        self.assertEqual((next_first, next_last), (41, 45))
        for rendered in (sheet, rest):
            image = Image.open(io.BytesIO(rendered.data))
            self.assertEqual(image.format, "JPEG")
            self.assertLessEqual(max(image.size), page_images.MAX_IMAGE_EDGE_PX)

    def test_wide_pages_still_fit(self) -> None:
        path = self.pdf(*(PageSpec(width=1728, height=612) for _ in range(40)))

        sheet, *_ = page_images.render_contact_sheet(path, 1)

        self.assertLessEqual(sheet.width_px, page_images.MAX_IMAGE_EDGE_PX)
        self.assertLessEqual(sheet.height_px, page_images.MAX_IMAGE_EDGE_PX)

    def test_shows_page_content(self) -> None:
        # One red page: its thumbnail's center should be red.
        path = self.pdf(PageSpec(images=[ImageSpec(0, 0, 612, 792, color=RED)]))

        sheet, *_ = page_images.render_contact_sheet(path, 1, count=1)

        image = Image.open(io.BytesIO(sheet.data)).convert("RGB")
        center = image.getpixel((image.width // 2, image.height // 2))
        for got, want in zip(center, RED):
            self.assertAlmostEqual(got, want, delta=20)

    def test_rejects_bad_ranges(self) -> None:
        path = self.pdf(PageSpec(), PageSpec())

        for first, count in ((0, 10), (3, 10), (1, 0), (1, 41)):
            with self.subTest(first=first, count=count), self.assertRaises(ValueError):
                page_images.render_contact_sheet(path, first, count)


if __name__ == "__main__":
    unittest.main()
