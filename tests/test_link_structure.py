"""Связи, которых не дал Docling: подпись «TABLE I» без связи, строка-заголовок таблицы, ссылки из текста
на рисунок (mention_ids), числа графика без структуры (chart_unstructured -> ручная проверка)."""
import copy
import json

import pytest

from core.parse import cache_path, link_structure, refresh_pdf_text
from core.pdftext import PageText

from .conftest import ROOT


def _b(bid, kind, bbox, text="", **kw):
    return {"block_id": bid, "kind": kind, "page": int(bid[1:].split("_")[0]), "bbox": bbox,
            "text": text, "text_pdf": text, **kw}


def _ieee_page():
    return {"blocks": [
        _b("p5_x1", "text", [49, 52, 300, 85], "Clusters are listed in Table I and Table II."),
        _b("p5_c1", "caption", [422, 54, 453, 61], "TABLE I", label=None),
        _b("p5_h4", "section_header", [386, 63, 489, 70], "LABELS FOR TOPIC CLUSTERS"),
        _b("p5_t1", "table", [316, 78, 558, 313], caption_ids=[], label=None, cells=[]),
        _b("p5_x2", "text", [312, 337, 563, 358], "Table 11 is elsewhere; see Table I."),
        _b("p5_x3", "text", [312, 400, 563, 420], "Table II reports timings."),
    ]}


def _by_id(parsed):
    return {b["block_id"]: b for b in parsed["blocks"]}


def test_orphan_roman_caption_and_title_linked_to_table():
    B = _by_id(link_structure(_ieee_page()))
    t = B["p5_t1"]
    assert t["caption_ids"] == ["p5_c1", "p5_h4"] and t["caption_link"] == "layout" and t["label"] == "TABLE I"
    assert B["p5_c1"]["caption_of"] == "p5_t1" and B["p5_h4"]["caption_of"] == "p5_t1"
    assert B["p5_h4"]["kind"] == "section_header"  # тип и block_id не меняются


def test_mentions_match_exact_label_only():
    B = _by_id(link_structure(_ieee_page()))
    assert B["p5_t1"]["mention_ids"] == ["p5_x1", "p5_x2"]  # «Table II», «Table 11» — не Table I


def test_far_or_wrong_kind_caption_not_linked():
    page = _ieee_page()
    page["blocks"][1]["text"] = page["blocks"][1]["text_pdf"] = "Fig. 3"  # подпись рисунка над таблицей
    B = _by_id(link_structure(page))
    assert B["p5_t1"]["caption_ids"] == [] and "caption_of" not in B["p5_c1"]
    page = _ieee_page()
    page["blocks"][3]["bbox"] = [316, 120, 558, 313]  # таблица далеко от подписи
    assert _by_id(link_structure(page))["p5_t1"]["caption_ids"] == []


def test_docling_link_is_kept_and_rerun_is_idempotent():
    page = _ieee_page()
    once = link_structure(copy.deepcopy(page))
    twice = link_structure(copy.deepcopy(once))
    assert json.dumps(once, sort_keys=True) == json.dumps(twice, sort_keys=True)
    page["blocks"][3]["caption_ids"] = ["p5_c1"]
    page["blocks"][1]["caption_of"] = "p5_t1"
    assert _by_id(link_structure(page))["p5_t1"]["caption_link"] == "docling"


def test_caption_label_from_pdf_text_when_axis_labels_leak():
    page = {"blocks": [
        _b("p6_f2", "picture", [317, 293, 545, 444], caption_ids=["p6_c2"], label=None),
        _b("p6_c2", "caption", [312, 441, 563, 460], caption_of="p6_f2"),
    ]}
    page["blocks"][1]["text"] = "Questions Correct Questions Correct Fig. 7. Two question types"
    page["blocks"][1]["text_pdf"] = "Fig. 7. Two question types"
    B = _by_id(link_structure(page))
    assert B["p6_c2"]["label"] == "Fig. 7" and B["p6_f2"]["label"] == "Fig. 7"


def test_chart_numbers_flagged_for_manual_review():
    page = {"blocks": [
        _b("p6_f2", "picture", [317, 293, 545, 444], caption_ids=["p6_c2"], label="Fig. 7"),
        _b("p6_c2", "caption", [312, 441, 563, 460], "Fig. 7. Two question types", caption_of="p6_f2"),
        _b("p6_f3", "picture", [317, 500, 545, 600], caption_ids=[], label=None),
    ]}
    words = [{"x0": 340, "y0": 300, "x1": 360, "y1": 308, "text": "97.67"},
             {"x0": 380, "y0": 300, "x1": 420, "y1": 308, "text": "Attempted"},
             {"x0": 330, "y0": 443, "x1": 345, "y1": 451, "text": "7."}]  # в подписи — не число графика
    pt = PageText.from_words(6, 612, 792, words, "pdf")
    B = _by_id(link_structure(page, lambda p: pt))
    assert B["p6_f2"]["chart_numbers"] == [{"text": "97.67", "bbox": [340, 300, 360, 308]}]
    assert B["p6_f2"]["flags"] == ["chart_unstructured"]
    assert "flags" not in B["p6_f3"] and "chart_numbers" not in B["p6_f3"]


# ---------------------------------------------------------------- D016 (RAG dev): таблица I, рисунки 6–7

@pytest.fixture(scope="module")
def d016(rag_dev):
    cp = cache_path(ROOT / "data" / "parsed", "rag", "dev", "D016")
    if not cp.exists():
        pytest.skip("нет кэша разбора D016")
    return _by_id(refresh_pdf_text(json.loads(cp.read_text(encoding="utf-8"))))


def test_d016_table_i_caption_and_title(d016):
    t = d016["p5_t1"]
    assert t["caption_ids"] == ["p5_c1", "p5_h4"] and t["label"] == "TABLE I" and t["caption_link"] == "layout"
    assert "p5_x8" in t["mention_ids"]  # «…listed in Table I.»


def test_d016_fig6_counts_reach_figure_through_mention(d016):
    f = d016["p6_f1"]
    assert f["label"] == "Fig. 6" and f["caption_ids"] == ["p6_c1"] and f["mention_ids"][0] == "p6_x2"
    text = d016["p6_x2"]["text_pdf"]
    assert all(n in text for n in ("29 countries", "99 affiliated", "65"))
    assert "chart_numbers" not in f  # на самом рисунке текстового слоя нет


def test_d016_fig7_numbers_with_boxes_and_review_flag(d016):
    f = d016["p6_f2"]
    assert f["label"] == "Fig. 7" and d016["p6_c2"]["label"] == "Fig. 7"
    assert "chart_unstructured" in f["flags"]
    nums = [n["text"] for n in f["chart_numbers"]]
    assert {"97.67", "92.00", "36.00", "27.77"} <= set(nums) and "7." not in nums
    x0, y0, x1, y1 = f["bbox"]
    assert all(x0 - 1 <= n["bbox"][0] and n["bbox"][2] <= x1 + 1 and y0 - 1 <= n["bbox"][1] and n["bbox"][3] <= y1 + 1
               for n in f["chart_numbers"])


# ---------------------------------------------------------------- подписи таблиц на сканах по Tesseract (P0)

from core import tesseract  # noqa: E402
from core.parse import _table_caption_label, find_block, find_labeled, link_structure as _link  # noqa: E402


@pytest.mark.parametrize("text,label", [
    ("Table 1. Performance of Deepchecks", "Table 1"), ("Fable 2. Performance comparison", "Table 2"),
    ("TABLE IV", "Table IV"), ("Tab1e 3: Results", "Table 3"), ("Tab. 5 | Summary", "Table 5"),
    ("Table 7 reports the defaults.", None), ("Stable 3.", None), ("Tables 2.", None), ("Fig. 2.", None),
])
def test_table_caption_label(text, label):
    assert _table_caption_label(text) == label


def _w(x0, y0, x1, y1, text, line):
    return {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "text": text, "line": list(line), "conf": 90.0}


def _scan_page(table_bbox=(200, 470, 420, 550), has_text=False):
    return {"pages": [{"page": 11, "has_text": has_text}], "blocks": [
        {"block_id": "p11_x1", "kind": "text", "page": 11, "bbox": [50, 100, 550, 200], "text": "See Table 1.",
         "text_pdf": "See Table 1."},
        {"block_id": "p11_t1", "kind": "table", "page": 11, "bbox": list(table_bbox), "text": "", "cells": []},
    ]}


# строки таблицы попали в тот же абзац Tesseract, что и подпись (как на D021, стр. 11)
WORDS = [_w(205, 480, 300, 490, "TRUE", (17, 1, 1)), _w(305, 480, 330, 490, "0.86", (17, 1, 1)),
         _w(153, 551, 190, 561, "Table", (17, 1, 6)), _w(192, 551, 200, 561, "1.", (17, 1, 6)),
         _w(205, 551, 384, 561, "Performance", (17, 1, 6)),
         _w(153, 562, 300, 572, "of evaluators.", (17, 1, 7))]


def test_scan_caption_recovered_from_tesseract():
    parsed = _link(_scan_page(), ocr_words=lambda page: WORDS)
    B = {b["block_id"]: b for b in parsed["blocks"]}
    t, c = B["p11_t1"], B["p11_c1"]
    assert t["caption_ids"] == ["p11_c1"] and t["caption_link"] == "tesseract" and t["label"] == "Table 1"
    assert c["text"] == "Table 1. Performance of evaluators." and "TRUE" not in c["text"]
    assert c["origin"] == "tesseract" and c["text_source"] == "tesseract" and c["caption_of"] == "p11_t1"
    assert [b["block_id"] for b in parsed["blocks"]] == ["p11_x1", "p11_t1", "p11_c1"]  # подпись под таблицей
    assert t["mention_ids"] == ["p11_x1"]  # по восстановленной метке находятся и ссылки из текста


def test_scan_caption_rerun_is_identical():
    once = _link(_scan_page(), ocr_words=lambda page: WORDS)
    twice = _link(json.loads(json.dumps(once)), ocr_words=lambda page: WORDS)
    assert json.dumps(once, sort_keys=True) == json.dumps(twice, sort_keys=True)


def test_text_layer_pages_are_not_touched():
    parsed = _link(_scan_page(has_text=True), ocr_words=lambda page: WORDS)
    assert {b["block_id"] for b in parsed["blocks"]} == {"p11_x1", "p11_t1"}
    assert parsed["blocks"][1]["caption_ids"] == [] and "caption_review" not in parsed["blocks"][1]


def test_scan_caption_reasons_when_not_recovered():
    unavailable = _link(_scan_page(), ocr_words=lambda page: None)
    assert unavailable["blocks"][1]["caption_review"] == "tesseract_unavailable"
    far = _link(_scan_page(table_bbox=(200, 300, 420, 400)), ocr_words=lambda page: WORDS)
    assert far["blocks"][1]["caption_review"] == "caption_not_found" and len(far["blocks"]) == 2
    two = WORDS + [_w(205, 455, 300, 466, "Table", (16, 1, 1)), _w(302, 455, 310, 466, "9:", (16, 1, 1))]
    amb = _link(_scan_page(), ocr_words=lambda page: two)
    assert amb["blocks"][1]["caption_review"].startswith("caption_ambiguous") and len(amb["blocks"]) == 2


def test_existing_caption_label_is_not_duplicated():
    page = _scan_page()
    page["blocks"].append({"block_id": "p11_c1", "kind": "caption", "page": 11, "bbox": [400, 700, 500, 710],
                           "text": "Table 1. Elsewhere", "text_pdf": "Table 1. Elsewhere"})
    parsed = _link(page, ocr_words=lambda page: WORDS)
    assert [b["block_id"] for b in parsed["blocks"]].count("p11_c1") == 1
    assert not any(b.get("origin") == "tesseract" for b in parsed["blocks"])


needs_tess = pytest.mark.skipif(not tesseract.available(), reason="Tesseract не установлен")


@needs_tess
def test_d021_scan_tables_get_printed_labels(rag_dev):
    cp = cache_path(ROOT / "data" / "parsed", "rag", "dev", "D021")
    if not cp.exists():
        pytest.skip("нет кэша разбора D021")
    parsed = refresh_pdf_text(json.loads(cp.read_text(encoding="utf-8")))
    B = {b["block_id"]: b for b in parsed["blocks"]}
    for tid, cid, label, start in (("p11_t1", "p11_c1", "Table 1", "Table 1. Performance"),
                                   ("p13_t1", "p13_c1", "Table 2", "Fable 2. Performance comparison")):
        t = B[tid]
        assert t["label"] == label and t["caption_ids"] == [cid] and t["caption_link"] == "tesseract"
        assert B[cid]["text"].startswith(start)  # текст подписи дословно как у Tesseract (им проверяет чекер)
        # роль 3 находит таблицу по печатной метке и её ячейки по ID
        assert find_labeled(parsed, t["page"], label, "t")["block_id"] == tid
        cell = t["cells"][0]["cell_id"]
        assert find_block(parsed, cell)["table_id"] == tid


@needs_tess
def test_docling_captions_unchanged_on_scans(rag_dev):
    for pid in ("D002", "D013"):
        cp = cache_path(ROOT / "data" / "parsed", "rag", "dev", pid)
        if not cp.exists():
            continue
        before = json.loads(cp.read_text(encoding="utf-8"))
        old = {b["block_id"]: (b.get("caption_ids"), b.get("label")) for b in before["blocks"]
               if b["kind"] == "table" and b.get("caption_link") == "docling"}
        after = {b["block_id"]: b for b in refresh_pdf_text(before)["blocks"]}
        assert all((after[k].get("caption_ids"), after[k].get("label")) == v for k, v in old.items())


def test_axis_ticks_are_marked_in_chart_numbers():
    from core.parse import _mark_axis_ticks
    ticks = [{"text": str(v), "bbox": [330, 420 - 22 * i, 341, 430 - 22 * i]} for i, v in enumerate((0, 20, 40, 60, 80, 100))]
    bars = [{"text": "92.00", "bbox": [496, 313, 511, 322]}, {"text": "27.77", "bbox": [513, 384, 528, 393]},
            {"text": "60.00", "bbox": [369, 349, 384, 357]}]
    nums = ticks + bars
    _mark_axis_ticks(nums)
    assert all(n.get("axis") for n in ticks) and not any(n.get("axis") for n in bars)


def test_d016_fig7_axis_separated(d016):
    nums = d016["p6_f2"]["chart_numbers"]
    assert {n["text"] for n in nums if n.get("axis")} == {"0", "20", "40", "60", "80", "100"}
    assert len([n for n in nums if not n.get("axis")]) == 8


# ---------------------------------------------------------------- Solar D021, таблица 4: сетка по слою PDF (P1-b)

def _solar(pid, set_name="dev"):
    cp = cache_path(ROOT / "data" / "parsed", "solar", set_name, pid)
    if not cp.exists():
        pytest.skip(f"нет кэша разбора Solar {pid}")
    return refresh_pdf_text(json.loads(cp.read_text(encoding="utf-8")))


def test_solar_d021_table4_columns_rebuilt_from_pdf_layer():
    parsed = _solar("D021")
    t = next(b for b in parsed["blocks"] if b["block_id"] == "p12_t1")
    assert "regridded_from_pdf" in t["flags"] and (t["docling_n_cols"], t["n_cols"]) == (4, 9)
    header = [c["text"] for c in t["cells"] if c["row"] == 0]
    assert header == ["Sample", "VOC (mV)", "JSC (mA/cm2)", "FF (%)", "PCE (%)", "Rs (Ωcm2)", "Rsh (Ωcm2)",
                      "J0 (mA/cm2)", "n"]
    a1 = {c["col"]: c["text"] for c in t["cells"] if c["row"] == 1}
    assert a1[0] == "A1" and a1[3] == "29.3 ± 2.2 (32.0)" and a1[4] == "2.03 ± 0.66 (3.24)"
    assert all(c["text"] == c["text_pdf"] for c in t["cells"])  # проза скрытого слоя ушла из ячеек
    again = refresh_pdf_text(json.loads(json.dumps(parsed)))
    assert next(b for b in again["blocks"] if b["block_id"] == "p12_t1") == t  # повторный пересчёт — тот же результат


def test_solar_d021_table4_pce_cell_grounds():
    from core.batch import Grounder
    _solar("D021")
    gr = Grounder("solar", "dev")
    try:
        g = gr.ground_record({"publication_id": "D021", "source_page": "12", "raw_value": "3.24",
                              "source_block_ids": "p12_t1_r1c4", "source_table": "Table 4", "source_fragment": ""})["_ground"]
    finally:
        gr.close()
    assert g["status"] == "verified" and "3.24" in (g["fragment"] or "")


def test_unfixable_contaminated_table_is_flagged():
    t = next(b for b in _solar("D012")["blocks"] if b["block_id"] == "p12_t2")
    assert "cell_text_mismatch" in t["flags"] and "regridded_from_pdf" not in t["flags"]
