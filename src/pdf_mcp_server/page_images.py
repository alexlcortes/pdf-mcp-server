"""Finds the pictures on a PDF page and renders pages (or parts of them) as
images, so Claude can look at artwork, maps, and handouts directly.

Positions are given to Claude as fractions of the page as it appears on
screen: [x0, y0, x1, y1] with (0, 0) at the top-left and (1, 1) at the
bottom-right. The same coordinates are accepted back as a `region` to zoom
into, so Claude can go straight from a listed picture to a close-up.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image, ImageDraw, ImageFont

# Claude downsamples any image whose long edge exceeds ~1568px, so rendering
# larger only costs transfer size and context without adding visible detail.
MAX_IMAGE_EDGE_PX = 1568
# Upper bound on render resolution, so zooming into a tiny region doesn't
# produce an enormous intermediate bitmap or pointlessly upscale pixels.
MAX_RENDER_DPI = 600
JPEG_QUALITY = 85

# A picture covering at least this fraction of the page is reported on its
# own as a full-page image (a background texture, or a full-page map/art)
# instead of being merged with the smaller pictures laid on top of it.
_FULL_PAGE_FRACTION = 0.85
# Merged picture regions smaller than this fraction of the page (icons,
# bullets, divider ornaments) are not listed.
_MIN_REGION_FRACTION = 0.01
# Image pieces closer than this many points are treated as one picture: many
# PDFs slice a single illustration into strips or tiles.
_MERGE_TOLERANCE_PT = 2.0
# Contact sheets: how many page thumbnails fit in one image, and their layout.
MAX_THUMBNAILS = 40
_SHEET_COLUMNS = 8
_SHEET_GAP_PX = 6
_LABEL_FONT_PX = 16

# Resolution of the grid used to measure what fraction of the page the
# (non-full-page) pictures cover.
_COVERAGE_GRID = 48

Rect = tuple[float, float, float, float]  # x0, y0, x1, y1 (top-left origin)


@dataclass
class PictureRegion:
    """One picture on a page, possibly assembled from several image pieces."""

    bbox: Rect  # visual page coordinates, in points
    pieces: int
    source_dpi: int  # resolution of the embedded image data
    full_page: bool


@dataclass
class PageLayout:
    width: float  # visual page size, in points
    height: float
    pictures: list[PictureRegion]

    def picture_coverage(self) -> float:
        """Fraction of the page covered by pictures, excluding full-page ones
        (which are usually background textures)."""
        rects = [p.bbox for p in self.pictures if not p.full_page]
        if not rects:
            return 0.0
        n = _COVERAGE_GRID
        covered = 0
        for gy in range(n):
            cy = (gy + 0.5) * self.height / n
            for gx in range(n):
                cx = (gx + 0.5) * self.width / n
                if any(r[0] <= cx < r[2] and r[1] <= cy < r[3] for r in rects):
                    covered += 1
        return covered / (n * n)


@dataclass
class RenderedImage:
    data: bytes  # JPEG
    width_px: int
    height_px: int
    dpi: int


def _to_visual(page: pdfium.PdfPage, bounds: Rect) -> Rect:
    """Convert PDF user-space bounds (origin bottom-left, unrotated) to
    on-screen page coordinates (origin top-left, after crop box and page
    rotation), clipped to the page."""
    left, bottom, x1, y1 = bounds
    crop_l, crop_b, crop_r, crop_t = page.get_cropbox()
    w, h = crop_r - crop_l, crop_t - crop_b
    xs = (left - crop_l, x1 - crop_l)
    ys = (bottom - crop_b, y1 - crop_b)
    rotation = page.get_rotation()
    if rotation == 90:
        vx, vy = ys, xs
    elif rotation == 180:
        vx, vy = (w - xs[1], w - xs[0]), ys
    elif rotation == 270:
        vx, vy = (h - ys[1], h - ys[0]), (w - xs[1], w - xs[0])
    else:
        vx, vy = xs, (h - ys[1], h - ys[0])
    page_w, page_h = page.get_size()
    return (
        min(max(vx[0], 0.0), page_w),
        min(max(vy[0], 0.0), page_h),
        min(max(vx[1], 0.0), page_w),
        min(max(vy[1], 0.0), page_h),
    )


def _area(r: Rect) -> float:
    return max(r[2] - r[0], 0.0) * max(r[3] - r[1], 0.0)


def _near(a: Rect, b: Rect, tolerance: float) -> bool:
    return (
        a[0] <= b[2] + tolerance
        and b[0] <= a[2] + tolerance
        and a[1] <= b[3] + tolerance
        and b[1] <= a[3] + tolerance
    )


def _merge_pieces(pieces: list[tuple[Rect, int]]) -> list[PictureRegion]:
    """Group touching/overlapping image pieces into picture regions."""
    groups: list[tuple[Rect, int, int]] = []  # bbox, piece count, dpi
    for rect, dpi in pieces:
        bbox, count, best_dpi = rect, 1, dpi
        # Absorb every existing group this piece (or its growing bbox) touches.
        changed = True
        while changed:
            changed = False
            remaining = []
            for g_rect, g_count, g_dpi in groups:
                if _near(bbox, g_rect, _MERGE_TOLERANCE_PT):
                    bbox = (
                        min(bbox[0], g_rect[0]),
                        min(bbox[1], g_rect[1]),
                        max(bbox[2], g_rect[2]),
                        max(bbox[3], g_rect[3]),
                    )
                    count += g_count
                    best_dpi = max(best_dpi, g_dpi)
                    changed = True
                else:
                    remaining.append((g_rect, g_count, g_dpi))
            groups = remaining
        groups.append((bbox, count, best_dpi))
    return [
        PictureRegion(bbox=b, pieces=c, source_dpi=d, full_page=False)
        for b, c, d in groups
    ]


def _page_layout(page: pdfium.PdfPage) -> PageLayout:
    page_w, page_h = page.get_size()
    page_area = page_w * page_h
    full_page: list[PictureRegion] = []
    pieces: list[tuple[Rect, int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]):
        rect = _to_visual(page, obj.get_bounds())
        if _area(rect) <= 0:
            continue
        key = tuple(round(v) for v in rect)
        if key in seen:  # e.g. an image drawn twice, or image + mask
            continue
        seen.add(key)
        px_w, px_h = obj.get_px_size()
        rect_w, rect_h = rect[2] - rect[0], rect[3] - rect[1]
        # Use the unclipped placement size, so a picture partly off the page
        # doesn't look higher-resolution than it is.
        raw = obj.get_bounds()
        span = max(raw[2] - raw[0], raw[3] - raw[1], rect_w, rect_h)
        dpi = round(max(px_w, px_h) / span * 72) if span else 0
        if _area(rect) >= _FULL_PAGE_FRACTION * page_area:
            full_page.append(
                PictureRegion(bbox=rect, pieces=1, source_dpi=dpi, full_page=True)
            )
        else:
            pieces.append((rect, dpi))

    merged = [
        region
        for region in _merge_pieces(pieces)
        if _area(region.bbox) >= _MIN_REGION_FRACTION * page_area
    ]
    # Full-page pictures first, then reading order: top-to-bottom, left-to-right.
    merged.sort(key=lambda r: (round(r.bbox[1]), r.bbox[0]))
    return PageLayout(width=page_w, height=page_h, pictures=full_page + merged)


def _open(path: Path) -> pdfium.PdfDocument:
    return pdfium.PdfDocument(str(path))


def _check_page(pdf: pdfium.PdfDocument, page_number: int) -> None:
    if page_number < 1 or page_number > len(pdf):
        raise ValueError(
            f"Page {page_number} out of range (document has {len(pdf)} pages)."
        )


def page_count(path: Path) -> int:
    pdf = _open(path)
    try:
        return len(pdf)
    finally:
        pdf.close()


def page_layouts(path: Path, page_numbers: list[int]) -> list[PageLayout]:
    """Pictures on each of the given pages (1-based page numbers)."""
    pdf = _open(path)
    try:
        for number in page_numbers:
            _check_page(pdf, number)
        return [_page_layout(pdf[number - 1]) for number in page_numbers]
    finally:
        pdf.close()


def to_fractions(rect: Rect, width: float, height: float) -> list[float]:
    return [
        round(rect[0] / width, 4),
        round(rect[1] / height, 4),
        round(rect[2] / width, 4),
        round(rect[3] / height, 4),
    ]


def validate_region(region: list[float] | None) -> Rect:
    if region is None:
        return (0.0, 0.0, 1.0, 1.0)
    if len(region) != 4:
        raise ValueError(
            "region must be four numbers [x0, y0, x1, y1] as fractions of "
            "the page (0 to 1, top-left origin)."
        )
    x0, y0, x1, y1 = (float(v) for v in region)
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError(
            "region must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1 "
            f"(got {list(region)})."
        )
    return (x0, y0, x1, y1)


def render_region(
    path: Path, page_number: int, region: list[float] | None = None
) -> RenderedImage:
    """Render a page, or a region of it (fractions of the page, top-left
    origin), as a JPEG whose long edge is at most MAX_IMAGE_EDGE_PX. Smaller
    regions are rendered at higher resolution, up to MAX_RENDER_DPI."""
    x0, y0, x1, y1 = validate_region(region)
    pdf = _open(path)
    try:
        _check_page(pdf, page_number)
        page = pdf[page_number - 1]
        page_w, page_h = page.get_size()
        region_w, region_h = (x1 - x0) * page_w, (y1 - y0) * page_h
        scale = min(
            MAX_IMAGE_EDGE_PX / max(region_w, region_h), MAX_RENDER_DPI / 72
        )
        # Crop is measured inward from each edge of the on-screen page:
        # (left, bottom, right, top).
        crop = (x0 * page_w, (1 - y1) * page_h, (1 - x1) * page_w, y0 * page_h)
        bitmap = page.render(scale=scale, crop=crop)
        image = bitmap.to_pil().convert("RGB")
    finally:
        pdf.close()

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return RenderedImage(
        data=buffer.getvalue(),
        width_px=image.width,
        height_px=image.height,
        dpi=round(scale * 72),
    )


def render_contact_sheet(
    path: Path, first_page: int, count: int = MAX_THUMBNAILS
) -> tuple[RenderedImage, int, int, int]:
    """Render up to MAX_THUMBNAILS consecutive pages as numbered thumbnails
    in one JPEG, for spotting maps and artwork across a whole book cheaply.
    Returns the image, the first and last page shown, and the page count.
    """
    if not 1 <= count <= MAX_THUMBNAILS:
        raise ValueError(f"count must be between 1 and {MAX_THUMBNAILS}.")
    pdf = _open(path)
    try:
        total = len(pdf)
        _check_page(pdf, first_page)
        last_page = min(first_page + count - 1, total)
        pages = [pdf[n - 1] for n in range(first_page, last_page + 1)]
        sizes = [page.get_size() for page in pages]
        columns = min(_SHEET_COLUMNS, len(pages))
        rows = math.ceil(len(pages) / columns)
        # One cell size for every page, shaped like the widest page, scaled
        # so the whole grid fits the image size limit.
        aspect = max(w / h for w, h in sizes)
        cell_h = min(
            (MAX_IMAGE_EDGE_PX - _SHEET_GAP_PX * (columns + 1)) / (columns * aspect),
            (MAX_IMAGE_EDGE_PX - _SHEET_GAP_PX * (rows + 1)) / rows,
        )
        cell_w = cell_h * aspect
        sheet = Image.new(
            "RGB",
            (
                round(columns * cell_w + _SHEET_GAP_PX * (columns + 1)),
                round(rows * cell_h + _SHEET_GAP_PX * (rows + 1)),
            ),
            "white",
        )
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default(size=_LABEL_FONT_PX)
        for k, (page, (w, h)) in enumerate(zip(pages, sizes)):
            scale = min(cell_w / w, cell_h / h)
            thumb = page.render(scale=scale).to_pil().convert("RGB")
            x = round(_SHEET_GAP_PX + (k % columns) * (cell_w + _SHEET_GAP_PX))
            y = round(_SHEET_GAP_PX + (k // columns) * (cell_h + _SHEET_GAP_PX))
            sheet.paste(thumb, (x, y))
            label = str(first_page + k)
            left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
            draw.rectangle(
                [x, y, x + right - left + 8, y + bottom - top + 8], fill="black"
            )
            draw.text((x + 4 - left, y + 4 - top), label, fill="white", font=font)
    finally:
        pdf.close()

    buffer = io.BytesIO()
    sheet.save(buffer, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    image = RenderedImage(
        data=buffer.getvalue(),
        width_px=sheet.width,
        height_px=sheet.height,
        dpi=round(cell_h / max(h for _, h in sizes) * 72),
    )
    return image, first_page, last_page, total
