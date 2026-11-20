"""Кэш разбора и режим OCR, подозрительный текстовый слой, формат источника для ядра и UI."""
import json

import pymupdf
import pytest

from core.batch import source_payload
from core.ground import PdfDoc, ground
from core.parse import cache_ocr_ok, ocr_target_pages, text_layer_quality

from .conftest import ROOT


# ---------------------------------------------------------------- кэш учитывает режим OCR

def _cached(mode, ocr_pages, quality):
    pages = [{"page": i + 1, "has_text": q != "empty", "text_quality": {"status": q}} for i, q in enumerate(quality)]
    return {"ocr_mode": mode, "pages": pages, "ocr_pages": {str(p): {} for p in ocr_pages}}


@pytest.mark.parametrize("cached,requested,ok", [
    (_cached("auto", [2], ["ok", "empty"]), "auto", True),
    (_cached("auto", [2], ["ok", "empty"]), "off", False),     # переход auto -> off
    (_cached("off", [], ["ok", "empty"]), "on", False),        # переход off -> on
    (_cached("off", [], ["ok", "empty"]), "auto", False),      # off -> auto
    (_cached("on", [1, 2], ["ok", "empty"]), "on", True),
    (_cached("auto", [], ["ok", "garbled"]), "auto", False),   # подозрительная страница не распознана
    (_cached("auto", [2], ["ok", "garbled"]), "auto", True),
])
def test_cache_respects_ocr_mode(tmp_path, cached, requested, ok):
    assert cache_ocr_ok(cached, tmp_path / "unused.pdf", requested) is ok


def test_old_cache_without_ocr_mode_is_auto(rag_dev):
    cached = json.loads((ROOT / "data/parsed/rag/dev/D001.json").read_text(encoding="utf-8")) \
        if (ROOT / "data/parsed/rag/dev/D001.json").exists() else pytest.skip("нет кэша")
    cached.pop("ocr_mode", None)
    assert cache_ocr_ok(cached, rag_dev / "D001.pdf", "auto") and not cache_ocr_ok(cached, rag_dev / "D001.pdf", "on")


def test_ocr_targets_by_mode():
    pages = [{"page": 1, "has_text": True, "text_quality": {"status": "ok"}},
             {"page": 2, "has_text": False, "text_quality": {"status": "empty"}},
             {"page": 3, "has_text": True, "text_quality": {"status": "garbled"}}]
    assert ocr_target_pages(pages, "auto") == [2, 3]
    assert ocr_target_pages(pages, "on") == [1, 2, 3] and ocr_target_pages(pages, "off") == []


# ---------------------------------------------------------------- подозрительный текстовый слой

class _Page:
    def __init__(self, text, image_share=0.0):
        self._t, self.rect = text, pymupdf.Rect(0, 0, 100, 100)
        self._img = [{"bbox": (0, 0, 100, 100 * image_share)}] if image_share else []

    def get_text(self):
        return self._t

    def get_image_info(self):
        return self._img


@pytest.mark.parametrize("text,img,status", [
    ("Normal scientific text with PCE of 21.3 %.", 0.0, "ok"),
    ("", 0.9, "empty"),
    ("abc ���  def", 0.0, "garbled"),
    ("Page 7", 0.95, "image_little_text"),
])
def test_text_layer_quality(text, img, status):
    assert text_layer_quality(_Page(text, img))["status"] == status


def test_real_garbled_page_was_ocred():
    from core.parse import load_parsed
    c = load_parsed("solar", "test", "P026", ROOT / "data" / "parsed")
    if c is None:
        pytest.skip("нет кэша Solar test")
    assert c["pages"][18]["text_quality"]["status"] == "garbled" and "19" in c["ocr_pages"]


def test_fragment_missing_in_pdf_layer_found_in_ocr_words(tmp_path):
    """Слой PDF испорчен, цитата есть только в OCR-словах страницы — находим через OCR."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 72), "Broken layer x y z", fontsize=11)
    path = tmp_path / "garbled.pdf"
    doc.save(path)
    ocr = {1: {"width": 595, "height": 842, "words": [
        {"x0": 72, "y0": 100, "x1": 300, "y1": 112, "text": "champion PCE of 21.3%", "line": [0]}]}}
    r = ground(PdfDoc(path, ocr), 1, "champion PCE of 21.3%", "21.3")
    assert r.engine == "ocr" and r.rects and r.value_in_fragment


# ---------------------------------------------------------------- формат источника

def test_source_payload_marks_approximate_and_visual():
    rec = {"publication_id": "D1", "source_page": "3", "source_fragment": "x", "source_figure": "Figure 2"}
    exact = source_payload({"status": "verified", "page": 3, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                            "bbox_source": "pdf_words", "bbox_precision": "word", "checker_ok": True,
                            "engine": "pymupdf", "reasons": []}, rec)
    assert exact["bbox_exact"] and exact["bboxes"] == [[1, 2, 3, 4]] and exact["method"] == "native"
    approx = source_payload({"status": "verified", "page": 3, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                             "bbox_source": "approximate", "bbox_precision": "approximate", "checker_ok": True,
                             "engine": "tesseract_text", "reasons": []}, rec)
    assert not approx["bbox_exact"] and approx["method"] == "ocr" and approx["status"] == "verified"
    visual = source_payload({"status": "visual_only", "page": 3, "rects": [], "reasons": ["figure_visual_only"],
                             "region": {"x0": 0, "y0": 0, "x1": 9, "y1": 9}}, rec)
    assert visual["method"] == "visual" and visual["status"] == "visual_only" and visual["region"] == [0, 0, 9, 9]
    assert not visual["bbox_exact"] and visual["bbox_precision"] is None


def test_source_payload_matches_schema():
    schema = json.loads((ROOT / "docs/schemas/source_payload.schema.json").read_text(encoding="utf-8"))
    payload = source_payload({"status": "needs_review", "page": 1, "rects": [], "reasons": ["value_not_found"]},
                             {"publication_id": "D1", "source_page": "1"})
    assert set(payload) == set(schema["properties"]) and set(schema["required"]) <= set(payload)
    assert payload["status"] in schema["properties"]["status"]["enum"]
