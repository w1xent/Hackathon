"""Сканы: расхождения RapidOCR (основное распознавание) и Tesseract (как у чекера --ocr).

Подтверждение цитаты (status, checker_ok) и точность координат (bbox_source, bbox_precision)
проверяются раздельно: приблизительные координаты никогда не выдаются за точные.
"""
import pytest

from core import tesseract
from core.ground import PdfDoc, ground
from core.parse import load_parsed, ocr_pages_of

from .conftest import ROOT

needs_tess = pytest.mark.skipif(not tesseract.available(), reason="Tesseract не установлен")


def _doc(rag_dev, pub):
    parsed = load_parsed("rag", "dev", pub, ROOT / "data" / "parsed")
    if parsed is None:
        pytest.skip(f"нет кэша разбора {pub}")
    return PdfDoc(rag_dev / f"{pub}.pdf", ocr_pages_of(parsed))


@needs_tess
def test_both_engines_agree(rag_dev):
    r = ground(_doc(rag_dev, "D002"), 8, "0.95", "0.95")
    assert r.status == "verified" and r.checker_ok is True
    assert r.engine == "ocr" and r.bbox_source == "rapidocr_lines" and r.bbox_precision == "line"


@needs_tess
def test_tesseract_only_is_verified_with_tesseract_word_boxes(rag_dev):
    """RapidOCR цитату пропустил, Tesseract (как чекер) нашёл: verified, координаты — слова Tesseract."""
    r = ground(_doc(rag_dev, "D002"), 9, "0.70\nfor correctness", "0.70")
    assert r.status == "verified" and r.checker_ok is True and r.engine == "tesseract"
    assert r.bbox_source == "tesseract_words" and r.bbox_precision == "word" and r.rects and r.value_rects


@needs_tess
def test_rapidocr_only_is_not_verified(rag_dev):
    """Наш OCR нашёл, а Tesseract — нет: чекер не засчитает, значит не verified."""
    r = ground(_doc(rag_dev, "D002"), 11, "2.492 seconds", "2.492")
    assert r.status == "needs_review" and r.checker_ok is False and "tesseract_mismatch" in r.reasons
    assert r.rects  # место для ручной проверки всё равно показываем


@needs_tess
def test_neither_engine(rag_dev):
    r = ground(_doc(rag_dev, "D021"), 11, "11 manually annotated", "11")
    assert r.status == "needs_review" and r.checker_ok is False and "ocr_unverified" in r.reasons
    assert r.bbox_precision in (None, "approximate")  # если что-то подсвечено — только как приблизительное


@needs_tess
def test_text_confirmed_but_coordinates_approximate(rag_dev, monkeypatch):
    """Чекер цитату засчитает, но последовательности слов нет ни у одного OCR: verified допустим,
    координаты обязательно помечены как приблизительные."""
    doc = _doc(rag_dev, "D002")
    monkeypatch.setattr(doc, "tesseract_page", lambda page: None)  # слова Tesseract недоступны
    r = ground(doc, 9, "0.70\nfor correctness", "0.70")
    assert r.checker_ok is True and r.engine == "tesseract_text"
    assert r.status == "verified" and r.value_in_fragment
    assert r.bbox_source == "approximate" and r.bbox_precision == "approximate"


def test_without_tesseract_scans_keep_old_behaviour(rag_dev, monkeypatch):
    """Без Tesseract: проверка не выполняется (checker_ok=None), логика RapidOCR прежняя."""
    monkeypatch.setattr(tesseract, "available", lambda: False)
    doc = _doc(rag_dev, "D002")
    both = ground(doc, 8, "0.95", "0.95")
    assert both.status == "verified" and both.checker_ok is None and both.engine == "ocr"
    missed = ground(doc, 9, "0.70\nfor correctness", "0.70")
    assert missed.status == "needs_review" and "ocr_unverified" in missed.reasons and missed.checker_ok is None


def test_pdf_text_coordinates_are_word_level(rag_dev):
    r = ground(PdfDoc(rag_dev / "D009.pdf"), 8, "+9.5 F1", "9.5")
    assert r.bbox_source == "pdf_words" and r.bbox_precision == "word"
