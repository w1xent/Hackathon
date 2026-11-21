"""Показатели OCR сканов доходят до SQLite и карточки интерфейса: ground -> source_payload ->
адаптер (core.contracts.Source) -> Store -> get_card."""
import json

import pytest

from core import adapter, tesseract
from core.contracts import Article, ArticleResult, Decision, Document, Page, Record, Review
from core.ground import PdfDoc, ground
from core.parse import load_parsed, ocr_pages_of
from core.store import Store

from .conftest import ROOT

needs_tess = pytest.mark.skipif(not tesseract.available(), reason="Tesseract не установлен")


def _d002(rag_dev):
    parsed = load_parsed("rag", "dev", "D002", ROOT / "data" / "parsed")
    if parsed is None:
        pytest.skip("нет кэша разбора D002 (Docling/RapidOCR)")
    article = Article("rag", rag_dev / "D002.pdf")
    document = adapter._document(article, parsed)
    return PdfDoc(rag_dev / "D002.pdf", ocr_pages_of(parsed)), document


def _roundtrip(tmp_path, document, source):
    record = Record("results", "R1", {"raw_value": "0.95", "extraction_status": "extracted"}, (source,))
    db = tmp_path / "results.sqlite"
    with Store(db) as store:
        store.replace_article(ArticleResult(document, Decision(True), Review((record,), ())), "ocr-fields", "pipeline")
    with Store(db) as store:
        card = store.get_card("rag", "D002", "R1", pdf_dir=document.article.path.parent)
    return card["sources"][0]


def _source(document, g):
    return adapter._source({"publication_id": "D002", "source_page": str(g["page"])}, g, document)


@needs_tess
@pytest.mark.parametrize("page,frag,raw,status,rapid,tess", [
    (8, "0.95", "0.95", "verified", True, True),                                   # Tesseract подтвердил
    (12, "Fraction of Wins (No Ties)", None, "needs_review", True, False),         # Tesseract отклонил
])
def test_scan_ocr_fields_survive_sqlite(rag_dev, tmp_path, page, frag, raw, status, rapid, tess):
    doc, document = _d002(rag_dev)
    g = ground(doc, page, frag, raw).to_dict()
    src = _source(document, g)
    assert (src.rapidocr_found, src.tesseract_found, src.checker_ok) == (rapid, tess, tess)
    stored = _roundtrip(tmp_path, document, src)
    assert stored["status"] == status
    assert stored["rapidocr_found"] is rapid and stored["tesseract_found"] is tess and stored["checker_ok"] is tess
    json.dumps(stored)  # payload остаётся сериализуемым


def test_scan_without_tesseract_fields_survive_sqlite(rag_dev, tmp_path, monkeypatch):
    """Tesseract недоступен: needs_review, rapidocr_found=True, tesseract_found=None — и так же в SQLite."""
    monkeypatch.setattr(tesseract, "available", lambda: False)
    doc, document = _d002(rag_dev)
    g = ground(doc, 8, "0.95", "0.95").to_dict()
    stored = _roundtrip(tmp_path, document, _source(document, g))
    assert stored["status"] == "needs_review" and "checker_unverified" in stored["reasons"]
    assert stored["rapidocr_found"] is True and stored["tesseract_found"] is None and stored["checker_ok"] is None


def test_text_pdf_ocr_fields_are_null_in_sqlite(rag_dev, tmp_path):
    parsed = load_parsed("rag", "dev", "D009", ROOT / "data" / "parsed")
    if parsed is None:
        pytest.skip("нет кэша разбора D009")
    document = adapter._document(Article("rag", rag_dev / "D009.pdf"), parsed)
    g = ground(PdfDoc(rag_dev / "D009.pdf"), 8, "+9.5 F1", "9.5").to_dict()
    src = adapter._source({"publication_id": "D009", "source_page": "8"}, g, document)
    record = Record("results", "R1", {"raw_value": "9.5", "extraction_status": "extracted"}, (src,))
    with Store(tmp_path / "db.sqlite") as store:
        store.replace_article(ArticleResult(document, Decision(True), Review((record,), ())), "v", "pipeline")
        stored = store.get_card("rag", "D009", "R1", pdf_dir=rag_dev)["sources"][0]
    assert stored["status"] == "verified" and stored["checker_ok"] is True
    assert stored["rapidocr_found"] is None and stored["tesseract_found"] is None


def test_source_contract_has_ocr_fields():
    from dataclasses import fields

    from core.contracts import Source
    names = {f.name for f in fields(Source)}
    assert {"rapidocr_found", "tesseract_found", "checker_ok"} <= names
    assert Page  # контракт импортируется целиком
