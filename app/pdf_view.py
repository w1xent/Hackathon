"""Render a PDF page and the saved rectangles in the same display coordinates."""

from contextlib import contextmanager
from io import BytesIO
from math import isfinite
from pathlib import Path

@contextmanager
def open_pdf(source: Path | bytes):
    import pymupdf

    try:
        document = pymupdf.open(source) if isinstance(source, Path) else pymupdf.open(
            stream=source, filetype="pdf"
        )
    except (RuntimeError, ValueError, OSError) as error:
        raise ValueError("Не удалось открыть PDF. Проверь, что файл читается.") from error
    with document:
        if document.needs_pass:
            raise ValueError("PDF защищён паролем.")
        if not document.is_pdf or not document.page_count:
            raise ValueError("В файле PDF нет доступных страниц.")
        yield document


def display_bounds(box, page_width, page_height, pixel_width, pixel_height):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    if not all(isinstance(point, (float, int)) and isfinite(point) for point in box):
        return None
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(page_width, x1), min(page_height, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0 * pixel_width / page_width, y0 * pixel_height / page_height,
            x1 * pixel_width / page_width, y1 * pixel_height / page_height)


def render_page(document, number: int, source: dict | None = None, geometry: dict | None = None):
    from PIL import Image, ImageDraw
    import pymupdf

    if not 1 <= number <= document.page_count:
        raise ValueError("В PDF нет страницы с таким номером.")
    page = document[number - 1]
    rect = page.rect
    scale = 1200 / max(rect.width, rect.height)
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB)
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    highlights = set()
    dims = (rect.width, rect.height, image.width, image.height)
    if geometry:
        width = geometry.get("width")
        height = geometry.get("height")
        if (width and height
                and abs(width - rect.width) < 1 and abs(height - rect.height) < 1):
            dims = (width, height, image.width, image.height)
        else:
            source = None
    if source and source.get("page") == number:
        draw = ImageDraw.Draw(image, "RGBA")
        categories = (
            ("region", [source.get("region")], (48, 119, 215, 225), None),
            ("bboxes", source.get("bboxes") or [], (205, 116, 27, 205), (255, 184, 64, 95)),
            ("value_bboxes", source.get("value_bboxes") or [],
             (177, 41, 70, 230), (245, 113, 143, 110)),
        )
        for category, boxes, outline, fill in categories:
            if source.get("status") == "visual_only" and category == "value_bboxes":
                continue
            for box in boxes:
                if bounds := display_bounds(box, *dims):
                    draw.rectangle(bounds, fill=fill, outline=outline, width=2)
                    highlights.add(category)
    result = BytesIO()
    image.save(result, format="PNG")
    return result.getvalue(), highlights
