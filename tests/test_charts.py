"""Чтение значений с графиков (core.charts): режимы off/cache/on, кэш, отбор рисунков, разбор ответа.
Без сети: вместо KIE — подставной reader."""
import json

import pytest

from core import charts
from core.parse import load_parsed

from .conftest import ROOT

ANSWER = {"values": [
    {"panel": None, "series": "SLIC RAG", "x": "Topic Questions", "metric": "% Correct", "value": "92.00",
     "unit": "%", "printed": True},
    {"series": "No RAG", "x": "Topic Questions", "value": 27.77, "printed": True},
]}


class FakeReader:
    def __init__(self, answer=ANSWER, fail=False):
        self.calls, self.answer, self.fail = [], answer, fail

    def __call__(self, png, prompt):
        self.calls.append(prompt)
        if self.fail:
            raise RuntimeError("KIE down")
        return {"values": charts.parse_values(json.dumps(self.answer)), "usage": {"credits_consumed": 0.25}}


@pytest.fixture()
def d016(rag_dev):
    parsed = load_parsed("rag", "dev", "D016", ROOT / "data" / "parsed")
    if parsed is None:
        pytest.skip("нет кэша разбора D016")
    return parsed, rag_dev / "D016.pdf"


def _by_id(parsed):
    return {b["block_id"]: b for b in parsed["blocks"]}


def test_off_is_default_and_changes_nothing(d016, tmp_path, monkeypatch):
    monkeypatch.delenv("VINITI_CHARTS", raising=False)
    parsed, pdf = d016
    before = json.dumps(parsed, sort_keys=True)
    reader = FakeReader()
    st = charts.enrich(parsed, pdf, reader=reader, model="m", cache_dir=tmp_path)
    assert st["mode"] == "off" and not reader.calls
    assert json.dumps(parsed, sort_keys=True) == before


def test_on_reads_then_cache_mode_reuses_without_requests(d016, tmp_path):
    parsed, pdf = d016
    reader = FakeReader()
    st = charts.enrich(parsed, pdf, mode="on", reader=reader, model="m", cache_dir=tmp_path)
    fig7 = _by_id(parsed)["p6_f2"]
    assert st["read"] == len(reader.calls) >= 1 and st["credits"] == round(0.25 * st["read"], 2)
    assert fig7["chart_values"][0] == {"panel": None, "series": "SLIC RAG", "x": "Topic Questions",
                                       "metric": "% Correct", "value": "92.00", "unit": "%", "printed": True}
    assert fig7["chart_values"][1]["value"] == "27.77"  # число -> строка, как напечатано
    assert any("Fig. 7" in p for p in reader.calls)  # подпись рисунка передана в запрос

    again = load_parsed("rag", "dev", "D016", ROOT / "data" / "parsed")
    reader2 = FakeReader(fail=True)
    st2 = charts.enrich(again, pdf, mode="cache", reader=reader2, model="m", cache_dir=tmp_path)
    assert not reader2.calls and st2["cached"] == st["read"] and st2["missing"] == 0
    assert _by_id(again)["p6_f2"]["chart_values"] == fig7["chart_values"]


def test_cache_mode_never_requests(d016, tmp_path):
    parsed, pdf = d016
    reader = FakeReader()
    st = charts.enrich(parsed, pdf, mode="cache", reader=reader, model="m", cache_dir=tmp_path)
    assert not reader.calls and st["missing"] == st["figures"] > 0
    assert not any("chart_values" in b for b in parsed["blocks"])


def test_reader_failure_is_counted_not_raised(d016, tmp_path):
    parsed, pdf = d016
    st = charts.enrich(parsed, pdf, mode="on", reader=FakeReader(fail=True), model="m", cache_dir=tmp_path)
    assert st["failed"] == st["figures"] and st["read"] == 0
    assert not list(tmp_path.rglob("*.json"))  # сбой не кэшируется: следующий запуск попробует снова


def test_domain_prompts_differ(d016, tmp_path):
    parsed, pdf = d016
    reader = FakeReader()
    charts.enrich(parsed, pdf, domain="solar", mode="on", reader=reader, model="m", cache_dir=tmp_path)
    assert reader.calls and all("Do NOT list points" in p for p in reader.calls)


def _fig(bid, bbox, label="Figure 1", caps=("p1_c1",), **kw):
    return {"block_id": bid, "kind": "picture", "page": 1, "bbox": bbox, "label": label,
            "caption_ids": list(caps), **kw}


def test_candidates_skip_unlabeled_tiny_and_diagrams():
    blocks = [
        _fig("p1_f1", [0, 0, 200, 150]),
        _fig("p1_f2", [0, 0, 200, 150], label=None, caps=()),            # без метки
        _fig("p1_f3", [0, 0, 30, 30], caps=("p1_c1",)),                   # значок
        _fig("p1_f4", [0, 0, 200, 150], caps=("p1_c2",)),                 # схема без чисел
        _fig("p1_f5", [0, 0, 200, 150], caps=("p1_c2",), chart_numbers=[{"text": "0.5"}]),  # схема, но с числами
        {"block_id": "p1_c1", "kind": "caption", "page": 1, "bbox": [0, 150, 200, 160], "text": "Figure 1: Accuracy vs k."},
        {"block_id": "p1_c2", "kind": "caption", "page": 1, "bbox": [0, 150, 200, 160],
         "text": "Figure 2: Overview of the pipeline architecture."},
    ]
    assert [b["block_id"] for b in charts.candidates({"blocks": blocks})] == ["p1_f1", "p1_f5"]


def test_parse_values_is_robust():
    text = 'Sure:\n```json\n{"values": [{"value": "~23.8", "printed": false, "series": "A"},' \
           ' {"value": "n/a"}, {"value": null}, "junk", {"value": 5, "x": "k=5"}]}\n```'
    out = charts.parse_values(text)
    assert [v["value"] for v in out] == ["~23.8", "5"] and out[0]["printed"] is False
    assert charts.parse_values("no json here") == [] and charts.parse_values("{broken") == []


def test_mode_validation(monkeypatch):
    monkeypatch.setenv("VINITI_CHARTS", "maybe")
    with pytest.raises(ValueError):
        charts.mode_from_env()
    monkeypatch.setenv("VINITI_CHARTS", "Cache")
    assert charts.mode_from_env() == "cache"
