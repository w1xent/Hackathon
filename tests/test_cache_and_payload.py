"""Кэш разбора и режим OCR, подозрительный текстовый слой, формат источника для ядра и UI."""
import json

import pymupdf
import pytest

from core.batch import Grounder, source_payload
from core.filehash import sha256_file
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


def _text_pdf(tmp_path, text="Broken layer x y z", name="text_layer.pdf"):
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 72), text, fontsize=11)
    path = tmp_path / name
    doc.save(path)
    return path


def test_parse_cache_does_not_save_blocks_from_a_replaced_pdf(tmp_path, monkeypatch):
    from core import parse

    path = _text_pdf(tmp_path)
    replacement = _text_pdf(tmp_path, "Replacement text", "replacement.pdf")
    cache_root = tmp_path / "parsed"
    cache_file = parse.cache_path(cache_root, "solar", "dev", path.stem)

    def replace_during_parse(pdf, **_options):
        replacement.replace(pdf)
        return {"sha256": sha256_file(pdf), "pdf": str(pdf), "blocks": []}

    monkeypatch.setattr(parse, "parse_pdf", replace_during_parse)
    with pytest.raises(OSError, match="PDF changed during parsing"):
        parse.parse_cached(path, domain="solar", set_name="dev", out_root=cache_root)
    assert not cache_file.exists()


def test_grounder_ignores_cached_geometry_from_a_replaced_pdf(tmp_path):
    from core.parse import cache_path

    path = _text_pdf(tmp_path)
    cache_root = tmp_path / "parsed"
    cache_file = cache_path(cache_root, "solar", "dev", path.stem)
    cache_file.parent.mkdir(parents=True)
    cache = {"sha256": sha256_file(path), "ocr_pages": {"1": {}}}
    cache_file.write_text(json.dumps(cache), encoding="utf-8")
    assert Grounder("solar", "dev", pdf_dir=tmp_path, parsed_root=cache_root).parsed(path.stem) == cache

    _text_pdf(tmp_path, "Replacement text", "replacement.pdf").replace(path)
    assert Grounder("solar", "dev", pdf_dir=tmp_path, parsed_root=cache_root).parsed(path.stem) is None


OCR_ONLY_WORDS = {1: {"width": 595, "height": 842, "words": [
    {"x0": 72, "y0": 100, "x1": 300, "y1": 112, "text": "champion PCE of 21.3%", "line": [0]}]}}


@pytest.mark.parametrize("profile", ["nfkc", "alnum"])
def test_quote_found_only_by_ocr_on_text_page_is_not_verified(tmp_path, profile):
    """Регрессия: на странице с текстовым слоем чекер OCR не запускает. Цитата, найденная только нашим OCR,
    показывается (место для ручной проверки), но НЕ verified и checker_ok=False."""
    r = ground(PdfDoc(_text_pdf(tmp_path), OCR_ONLY_WORDS, checker=profile), 1, "champion PCE of 21.3%", "21.3")
    assert r.engine == "ocr" and r.rects  # место нашли
    assert r.checker_ok is False and r.status == "needs_review" and "checker_mismatch" in r.reasons


def test_checker_verdict_follows_page_type(tmp_path, rag_dev):
    doc = PdfDoc(_text_pdf(tmp_path), OCR_ONLY_WORDS)
    assert doc.native_text(1) and doc.checker_verdict(1, "champion PCE of 21.3%") is False
    assert doc.checker_verdict(1, "Broken layer") is True
    scan = PdfDoc(rag_dev / "D002.pdf")
    assert not scan.native_text(1)  # скан: вердикт — по Tesseract (или None без него)


def test_refresh_keeps_pdf_text_when_ocr_on_returns_nothing(tmp_path):
    """Регрессия: --ocr on и пустой ответ OCR не должны затирать читаемый text_pdf."""
    from core.parse import refresh_pdf_text
    path = _text_pdf(tmp_path, "Champion PCE of 21.3 % under AM1.5G")
    parsed = {"pdf": str(path), "pages": [{"page": 1, "width": 595, "height": 842, "has_text": True, "ocr": True}],
              "ocr_pages": {"1": {"width": 595, "height": 842, "words": []}},
              "blocks": [{"block_id": "p1_x1", "page": 1, "bbox": [60, 55, 400, 80], "text": "Champion PCE of 21.3 %",
                          "cells": [{"cell_id": "c", "bbox": [60, 55, 400, 80], "text": "21.3"}]}]}
    out = refresh_pdf_text(parsed)
    b = out["blocks"][0]
    assert "21.3" in b["text_pdf"] and b["text_source"] == "pdf"
    assert "21.3" in b["cells"][0]["text_pdf"] and b["cells"][0]["text_source"] == "pdf"


def test_refresh_does_not_replace_pdf_text_with_ocr_words(tmp_path):
    from core.parse import refresh_pdf_text
    path = _text_pdf(tmp_path, "Champion PCE of 21.3 %")
    parsed = {"pdf": str(path), "pages": [{"page": 1, "width": 595, "height": 842, "has_text": True, "ocr": True}],
              "ocr_pages": {"1": {"width": 595, "height": 842, "words": [
                  {"x0": 60, "y0": 55, "x1": 400, "y1": 80, "text": "Chamqion PCF ot 2l.3", "line": [0]}]}},
              "blocks": [{"block_id": "p1_x1", "page": 1, "bbox": [60, 55, 400, 80], "text": "x"}]}
    b = refresh_pdf_text(parsed)["blocks"][0]
    assert b["text_pdf"].startswith("Champion PCE of 21.3") and b["text_source"] == "pdf"


def test_refresh_uses_ocr_words_on_page_without_text(tmp_path):
    from core.parse import refresh_pdf_text
    doc = pymupdf.open()
    doc.new_page(width=595, height=842)
    path = tmp_path / "blank.pdf"
    doc.save(path)
    parsed = {"pdf": str(path), "pages": [{"page": 1, "width": 595, "height": 842, "has_text": False, "ocr": True}],
              "ocr_pages": {"1": {"width": 595, "height": 842, "words": [
                  {"x0": 60, "y0": 55, "x1": 400, "y1": 80, "text": "PCE of 21.3 %", "line": [0]}]}},
              "blocks": [{"block_id": "p1_x1", "page": 1, "bbox": [60, 55, 400, 80], "text": "PCE of 21.3 %"}]}
    b = refresh_pdf_text(parsed)["blocks"][0]
    assert b["text_pdf"] == "PCE of 21.3 %" and b["text_source"] == "ocr"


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
