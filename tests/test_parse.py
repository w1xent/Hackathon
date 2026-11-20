"""Разбор Docling: стабильность block_id и привязка к ячейке таблицы."""
import json

import pytest

from core.ground import PdfDoc, ground
from core.parse import cache_path, find_block, find_labeled, load_parsed, parse_pdf
from core.pdftext import Rect

from .conftest import ROOT


def _parsed_or_skip(pub):
    d = load_parsed("rag", "dev", pub, ROOT / "data" / "parsed")
    if d is None:
        pytest.skip(f"нет кэша разбора {pub}: python -m core.parse data/packs/rag/dev --domain rag --set dev")
    return d


def test_table_cell_and_caption_link():
    d = _parsed_or_skip("D001")
    t = find_labeled(d, 6, "Table 1", "t")
    assert t is not None and t["block_id"] == "p6_t1"
    cell = find_block(d, "p6_t1_r4c1")
    assert cell["text_pdf"] == ".204" and cell["table_id"] == "p6_t1"
    assert t["caption_ids"] and find_block(d, t["caption_ids"][0])["text"].startswith("Table 1")


def test_value_in_table_cell_verified_by_cell_hint(rag_dev):
    """Эталон цитирует подпись «Table 1:», а число лежит в ячейке: подтверждаем по bbox ячейки."""
    d = _parsed_or_skip("D001")
    cell = find_block(d, "p6_t1_r4c1")
    doc = PdfDoc(rag_dev / "D001.pdf")
    r = ground(doc, 6, "Table 1:", ".204", kind="table", hint=Rect(6, *cell["bbox"]))
    assert r.status == "verified" and r.value_where == "block"
    v = r.value_rects[0]
    x0, y0, x1, y1 = cell["bbox"]
    tol = 2.0  # прямоугольник слова лежит внутри ячейки Docling
    assert x0 - tol <= v["x0"] and v["x1"] <= x1 + tol and y0 - tol <= v["y0"] and v["y1"] <= y1 + tol


@pytest.mark.docling
def test_reparse_keeps_block_ids(rag_dev):
    pdf = rag_dev / "D020.pdf"
    cached = cache_path(ROOT / "data" / "parsed", "rag", "dev", "D020")
    first = json.loads(cached.read_text(encoding="utf-8")) if cached.exists() else \
        parse_pdf(pdf, domain="rag", set_name="dev")
    second = parse_pdf(pdf, domain="rag", set_name="dev")
    key = lambda d: [(b["block_id"], b["kind"], b["text"]) for b in d["blocks"]]
    assert key(first) == key(second)
    cells = lambda d: [c["cell_id"] for b in d["blocks"] for c in b.get("cells", [])]
    assert cells(first) == cells(second)
