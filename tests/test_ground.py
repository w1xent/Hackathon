"""Критерии готовности роли 2 на реальных PDF из RAG dev."""
import pandas as pd
import pytest

from core.ground import PdfDoc, ground
from core.pdftext import Rect

TABLE_ROW = "IRCoT\n.318\n.430\n.288"  # D001, стр. 6, Table 1 (так цитирует эталон)
PARAGRAPH = "+9.5 F1"  # D009, стр. 8, текст


@pytest.fixture(scope="module")
def d001(rag_dev):
    d = PdfDoc(rag_dev / "D001.pdf")
    yield d
    d.close()


def test_number_in_table_row_page_and_rects(d001):
    r = ground(d001, 6, TABLE_ROW, ".318", kind="table")
    assert r.status == "verified" and r.page == 6 and r.mode == "table"
    assert len(r.rects) == 4  # метка строки и три ячейки
    v = r.value_rects[0]
    assert v["page"] == 6 and 120 < v["x0"] < 141 and 140 < v["y0"] < 155  # ячейка .318 под RA-CoT


def test_number_in_paragraph(rag_dev):
    d = PdfDoc(rag_dev / "D009.pdf")
    r = ground(d, 8, PARAGRAPH, "9.5")
    assert r.status == "verified" and r.mode == "text" and r.value_in_fragment
    assert r.rects and r.value_rects and r.rects[0]["page"] == 8


def test_multiline_fragment_gives_rect_per_line(d001):
    pt = d001.page_text(1)
    lines = {}
    for i, w in enumerate(pt.words):
        lines.setdefault(w.line, []).append(i)
    ids = [ids for ids in lines.values() if len(ids) >= 4]
    a, b = ids[3], ids[4]  # конец одной строки + начало следующей
    frag = " ".join(pt.words[i].text for i in a[-2:]) + "\n" + " ".join(pt.words[i].text for i in b[:2])
    r = ground(d001, 1, frag)
    assert r.status == "verified" and len(r.rects) == 2


def test_wrong_number_needs_review(d001):
    r = ground(d001, 6, TABLE_ROW, ".999", kind="table")
    assert r.status == "needs_review" and "value_not_found" in r.reasons
    assert r.rects  # место цитаты при этом найдено


def test_wrong_page_is_reported_not_fixed(d001):
    r = ground(d001, 7, TABLE_ROW, ".318", kind="table")
    assert r.status == "needs_review" and r.reasons == ["wrong_page"]
    assert r.page == 7 and r.found_pages == [6]


def test_invented_fragment(d001):
    r = ground(d001, 6, "this sentence is not in the paper", "1")
    assert r.status == "needs_review" and r.reasons == ["fragment_not_found"] and not r.rects


def test_ambiguous_fragment_and_hint_resolves_it(rag_dev):
    d = PdfDoc(rag_dev / "D020.pdf")
    r = ground(d, 6, "0.88", "0.88")
    assert r.candidates > 1 and "ambiguous_location" in r.reasons
    one = r.rects[0]
    hint = Rect(6, one["x0"] - 1, one["y0"] - 1, one["x1"] + 1, one["y1"] + 1)
    r2 = ground(d, 6, "0.88", "0.88", hint=hint)
    assert r2.status == "verified" and r2.rects[0] == one


def test_value_printed_with_trailing_zero(rag_dev):
    # в PDF «−8.80», в записи «-8.8»: это то же число
    d = PdfDoc(rag_dev / "D009.pdf")
    pt = d.page_text(21)
    assert "−8.80" in pt.text()
    r = ground(d, 21, "−8.80", "-8.8")
    assert r.value_in_fragment and r.value_match == "numeric"


def test_scan_without_any_ocr_needs_review(rag_dev, monkeypatch):
    """Скан без слов RapidOCR и без Tesseract: проверить нечем. (С Tesseract — см. test_review_fixes.)"""
    from core import tesseract
    monkeypatch.setattr(tesseract, "available", lambda: False)
    d = PdfDoc(rag_dev / "D002.pdf")
    r = ground(d, 3, "anything", "1")
    assert r.status == "needs_review" and r.reasons == ["no_text_layer"] and r.mode == "visual"


def test_scan_unknown_fragment_with_tesseract_is_not_verified(rag_dev):
    from core import tesseract
    if not tesseract.available():
        pytest.skip("Tesseract не установлен")
    r = ground(PdfDoc(rag_dev / "D002.pdf"), 3, "this sentence is not on the page", "1")
    assert r.status == "needs_review" and r.checker_ok is False and "ocr_unverified" in r.reasons


def test_figure_value_is_visual(rag_dev):
    d = PdfDoc(rag_dev / "D003.pdf")
    r = ground(d, 6, "Figure 6:", "≈59.9", kind="figure")
    assert r.rects and r.mode == "visual" and "figure_visual_only" in r.reasons


@pytest.mark.data
def test_all_gold_fragments_located_on_text_pdfs(rag_dev, rag_gold):
    """Каждая цитата эталона на текстовых PDF находится на своей странице и получает координаты."""
    r = pd.read_csv(rag_gold / "results.csv", dtype=str, keep_default_na=False,
                    usecols=["publication_id", "source_page", "source_fragment"]).drop_duplicates()
    docs = {}
    missed = []
    for pid, page, frag in r.itertuples(index=False):
        if pid not in docs:
            docs[pid] = PdfDoc(rag_dev / f"{pid}.pdf")
        if docs[pid].page_text(int(page)) is None:
            continue  # скан
        g = ground(docs[pid], int(page), frag, search_other_pages=False)
        if not g.rects:
            missed.append((pid, page, frag[:40], g.reasons))
    assert not missed, missed[:10]
