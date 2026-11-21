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
