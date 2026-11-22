"""Run the packaged PDF parser on a raster-only page with its offline model assets."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pymupdf

from core import tesseract
from core.parse import parse_pdf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-tesseract", action="store_true")
    args = parser.parse_args()
    assert Path(sys.base_prefix).resolve() == Path(sys.executable).resolve().parent, sys.base_prefix
    with TemporaryDirectory(prefix="sciextract-ocr-") as directory:
        scan_path = Path(directory) / "scan.pdf"
        with pymupdf.open() as native, pymupdf.open() as scan:
            page = native.new_page()
            page.insert_text((55, 100), "Solar efficiency reached 22.4 percent.", fontsize=23)
            raster = page.get_pixmap(dpi=150)
            scan_page = scan.new_page()
            scan_page.insert_image(scan_page.rect, pixmap=raster)
            scan.save(scan_path)
            assert not scan_page.get_text().strip(), "Expected a raster-only PDF"
        if not args.require_tesseract:
            result = parse_pdf(scan_path, domain="solar", set_name="acceptance")
            recognized = " ".join(word["text"] for word in result["ocr_pages"]["1"]["words"])
            assert result["status"] == "success" and "22.4" in recognized, result.get("warnings")
            print("Docling/RapidOCR: raster page recognized with bundled models", flush=True)
        if tesseract.available():
            text = tesseract.page_text(scan_path, 1, cache_dir=Path(directory) / "tess-cache")
            assert text and "22.4" in text, "Tesseract was detected but could not read English text"
            print(f"Tesseract: {tesseract.version()} detected, English OCR verified", flush=True)
        elif args.require_tesseract:
            raise RuntimeError("Tesseract not detected after installation")
        else:
            print("Tesseract: absent, optional verifier unavailable", flush=True)


if __name__ == "__main__":
    main()
