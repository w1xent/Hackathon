"""Подбор цитат, число рядом с цитатой, выбор ячейки по контексту, пакетная привязка."""
import json

import pytest

from core.batch import Grounder, pack_config
from core.ground import PdfDoc, ground
from core.parse import find_block, find_labeled, load_parsed
from core.pdftext import Rect
from core.quote import suggest_fragment

from .conftest import ROOT


def _parsed(domain, pub):
    d = load_parsed(domain, "dev", pub, ROOT / "data" / "parsed")
    if d is None:
        pytest.skip(f"нет кэша разбора {domain} {pub}")
    return d


def test_suggest_fragment_table_cell(rag_dev):
    cell = find_block(_parsed("rag", "D001"), "p6_t1_r4c1")
    s = suggest_fragment(PdfDoc(rag_dev / "D001.pdf"), 6, ".204", hint=Rect(6, *cell["bbox"]))
    assert s["status"] == "ok" and s["fragment"] == "RA-CoT .204" and s["unique"] and s["checker_ok"]


def test_suggest_fragment_is_checker_safe_and_informative(rag_dev):
    solar = ROOT / "data" / "packs" / "solar" / "dev"
    if not solar.exists():
        pytest.skip("нет комплекта Solar")
    d = PdfDoc(solar / "D003.pdf", checker="alnum")
    s = suggest_fragment(d, 6, "24.89")  # «mA/cm 2» чекер не находит — подбор его обходит
    assert s["status"] == "ok" and d.checker_engines(6, s["fragment"])
    s2 = suggest_fragment(PdfDoc(solar / "D008.pdf", checker="alnum"), 2, "17.06")
    assert s2["fragment"] != "of 17.06%" and "17.06" in s2["fragment"]  # есть содержательное слово


def test_value_right_after_fragment_is_verified():
    solar = ROOT / "data" / "packs" / "solar" / "dev"
    if not solar.exists():
        pytest.skip("нет комплекта Solar")
    r = ground(PdfDoc(solar / "D008.pdf", checker="alnum"), 2, "highest PCE of", "17.06")
    assert r.status == "verified" and r.value_where == "adjacent"


def test_table_value_resolved_by_context(rag_dev):
    """Число встречается в таблице несколько раз — выбираем ячейку по подписям строки и столбца."""
    parsed = _parsed("rag", "D018")
    t = find_labeled(parsed, 9, "Table 4", "t")
    doc = PdfDoc(rag_dev / "D018.pdf")
    plain = ground(doc, 9, "Table 4:", "11.6", kind="table", hint=Rect(9, *t["bbox"]), table=t)
    with_ctx = ground(doc, 9, "Table 4:", "11.6", kind="table", hint=Rect(9, *t["bbox"]), table=t,
                      context=["Answer accuracy", "Swallow-8B", "News"])
    if "ambiguous_value" not in plain.reasons:
        pytest.skip("значение в этой таблице уже однозначно")
    assert with_ctx.status == "verified" and with_ctx.value_where == "cell" and with_ctx.block_id


def test_figure_panel_label_matches_figure():
    parsed = load_parsed("solar", "dev", "D005", ROOT / "data" / "parsed")
    if parsed is None:
        pytest.skip("нет кэша разбора Solar D005")
    assert find_labeled(parsed, 6, "Fig. 3E", "f")["block_id"] == "p6_f1"


def test_pack_config():
    assert pack_config("solar")["checker"] == "alnum"
    assert pack_config("rag")["checker"] == "nfkc"
    assert pack_config("unknown")["checker"] == "nfkc"


def test_batch_fills_missing_fragment_and_keeps_bad_value(rag_dev, tmp_path):
    gr = Grounder("rag", "dev", packs=ROOT / "data" / "packs", parsed_root=ROOT / "data" / "parsed")
    ok = gr.ground_record({"publication_id": "D001", "source_page": 6, "source_fragment": "",
                           "raw_value": ".204", "source_block_ids": "p6_t1_r4c1"})
    assert ok["_ground"]["status"] == "verified" and ok["_ground"]["fragment_source"] == "suggested"
    assert ok["_ground"]["fragment"] == "RA-CoT .204" and ok["source_fragment"] == ""  # исходник не тронут
    bad = gr.ground_record({"publication_id": "D001", "source_page": 6, "source_fragment": "RA-CoT .204",
                            "raw_value": ".999"})
    assert bad["_ground"]["status"] == "needs_review" and "value_not_found" in bad["_ground"]["reasons"]
    gr.close()


def test_ui_examples_file_is_consistent():
    p = ROOT / "docs" / "examples" / "highlight_examples.json"
    if not p.exists():
        pytest.skip("нет docs/examples/highlight_examples.json")
    ex = {e["case"]: e for e in json.loads(p.read_text(encoding="utf-8"))}
    for case in ("text", "table_cell", "figure", "needs_review"):
        assert case in ex and ex[case]["annotations"]
    for e in ex.values():
        w, h = e["page_size"]["width"], e["page_size"]["height"]
        for a in e["annotations"]:
            assert 0 <= a["x"] <= w and 0 <= a["y"] <= h  # подсветка в пределах страницы
