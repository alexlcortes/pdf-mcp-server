"""Builds tiny synthetic PDFs for tests, so tests never depend on real books."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ImageSpec:
    # Placement on the page in PDF user space (origin bottom-left).
    x: float
    y: float
    width: float
    height: float
    # Solid fill color of the 2x2 RGB source image.
    color: tuple[int, int, int] = (255, 0, 0)


@dataclass
class TextSpec:
    text: str
    x: float
    y: float
    size: float = 12
    # Text matrix rotation/skew terms; (1, 0, 0, 1) is upright.
    matrix: tuple[float, float, float, float] = (1, 0, 0, 1)
    # Extra space after every character (letter spacing), in points.
    char_spacing: float = 0


@dataclass
class PageSpec:
    width: float = 612
    height: float = 792
    texts: list[TextSpec] = field(default_factory=list)
    images: list[ImageSpec] = field(default_factory=list)
    rotate: int = 0
    cropbox: tuple[float, float, float, float] | None = None


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf(path: Path, pages: list[PageSpec]) -> Path:
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog = add(b"")  # placeholder, filled in below
    pages_obj = add(b"")
    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids = []
    for page in pages:
        xobjects = []
        content = []
        for i, image in enumerate(page.images):
            pixels = bytes(image.color) * 4
            image_id = add(
                b"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 "
                b"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Length %d >>\n"
                b"stream\n%s\nendstream" % (len(pixels), pixels)
            )
            xobjects.append(f"/Im{i} {image_id} 0 R")
            content.append(
                f"q {image.width} 0 0 {image.height} {image.x} {image.y} cm "
                f"/Im{i} Do Q"
            )
        for text in page.texts:
            a, b, c, d = text.matrix
            content.append(
                f"BT /F1 {text.size} Tf {text.char_spacing} Tc "
                f"{a} {b} {c} {d} {text.x} {text.y} Tm "
                f"({_escape(text.text)}) Tj ET"
            )
        stream = "\n".join(content).encode("latin-1")
        content_id = add(
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream)
        )
        extras = ""
        if page.rotate:
            extras += f" /Rotate {page.rotate}"
        if page.cropbox:
            extras += " /CropBox [%s %s %s %s]" % page.cropbox
        page_ids.append(
            add(
                (
                    f"<< /Type /Page /Parent {pages_obj} 0 R "
                    f"/MediaBox [0 0 {page.width} {page.height}]{extras} "
                    f"/Resources << /Font << /F1 {font} 0 R >> "
                    f"/XObject << {' '.join(xobjects)} >> >> "
                    f"/Contents {content_id} 0 R >>"
                ).encode()
            )
        )

    objects[catalog - 1] = f"<< /Type /Catalog /Pages {pages_obj} 0 R >>".encode()
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_obj - 1] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode()
    )

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += (
        b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n"
        % (len(objects) + 1, catalog, xref)
    )
    path.write_bytes(bytes(out))
    return path
