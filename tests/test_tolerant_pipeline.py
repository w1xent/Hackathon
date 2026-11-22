"""Терпимый режим конвейера (VINITI_TOLERANT=1) и значения графиков в этапе results.

По умолчанию режим выключен — поведение прежнее (это проверяют тесты роли 3). Здесь — что меняется при
включении: сбой части не останавливает остальные части, сбой сервера повторяется один раз, лишние поля
в ответе модели отбрасываются, висячие связи снимаются; `chart_values` рисунка доходит до запроса results.
"""
import json
import os
import shutil
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

from core.extract import Extractor
from core.llm import LLMClient, LLMError, validate_answer
from core.models import DOMAINS_DIR

from .test_role3_extract import PASS_NAMES, answers, decision, document, mock_client


@pytest.fixture()
def tolerant(monkeypatch):
    monkeypatch.setenv("VINITI_TOLERANT", "1")


class _Row(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    a: int


class _Answer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    rows: list[_Row]


EXTRA = '{"rows": [{"a": 1, "junk": "x"}]}'


def test_extra_fields_rejected_by_default(monkeypatch):
    monkeypatch.delenv("VINITI_TOLERANT", raising=False)
    with pytest.raises(LLMError) as err:
        validate_answer(EXTRA, _Answer)
    assert err.value.code == "schema_validation"


def test_extra_fields_dropped_in_tolerant_mode(tolerant):
    assert validate_answer(EXTRA, _Answer) == _Answer(rows=[_Row(a=1)])
    with pytest.raises(LLMError):  # другие ошибки схемы по-прежнему отклоняют ответ
        validate_answer('{"rows": [{"a": "one", "junk": "x"}]}', _Answer)


def _flaky_client(fixtures, calls, fail_stage, error):
    """Первый вызов этапа fail_stage падает с error, следующие — отвечают фикстурой."""
    seen = {}

    def transport(_model, messages, schema, _options):
        stage = schema["title"].removeprefix("Pass_")
        calls.append(stage)
        seen[stage] = seen.get(stage, 0) + 1
        if stage == fail_stage and seen[stage] == 1:
            raise error
        return json.dumps(fixtures[stage])

    return LLMClient("test-mock", transport)


def test_server_error_retried_once_in_tolerant_mode(tolerant):
    calls = []
    result = Extractor("solar").extract(
        document(), decision(), _flaky_client(answers(), calls, PASS_NAMES[1], LLMError("service_unavailable", "5xx")),
        stop_on_llm_error=True)
    assert calls.count(PASS_NAMES[1]) == 2 and result.passes[PASS_NAMES[1]] == "completed"
    assert result.records["Device"][0].device_id == "DV1"


def test_server_error_not_retried_by_default(monkeypatch):
    monkeypatch.delenv("VINITI_TOLERANT", raising=False)
    calls = []
    result = Extractor("solar").extract(
        document(), decision(), _flaky_client(answers(), calls, PASS_NAMES[1], LLMError("service_unavailable", "5xx")),
        stop_on_llm_error=True)
    assert calls.count(PASS_NAMES[1]) == 1 and result.passes[PASS_NAMES[1]] == "failed"


def _dangling():
    fixture = answers()
    fixture[PASS_NAMES[3]]["Result"][0]["device_id"] = "DV_MISSING"
    return fixture


def test_dangling_link_makes_extraction_incomplete_by_default(monkeypatch):
    monkeypatch.delenv("VINITI_TOLERANT", raising=False)
    result = Extractor("solar").extract(document(), decision(), mock_client(_dangling(), []))
    assert result.processing(PASS_NAMES)["incomplete"]
    assert any(d.code == "unresolved_link" for d in result.diagnostics)


def test_dangling_link_dropped_in_tolerant_mode(tolerant):
    result = Extractor("solar").extract(document(), decision(), mock_client(_dangling(), []))
    r1 = next(r for r in result.records["Result"] if r.result_id == "R1")
    assert r1.device_id is None and r1.raw_value == "22.4"  # значение сохранено, снята только ссылка
    assert any(d.code == "dangling_link_dropped" and "DV_MISSING" in d.detail for d in result.diagnostics)
    assert not any(d.code == "unresolved_link" for d in result.diagnostics)
    assert not result.processing(PASS_NAMES)["incomplete"]


# ---------------------------------------------------------------- сбой одной части этапа results

def _small_parts_domain(tmp_path):
    """Копия настроек Solar с маленькими частями results: этап делится на несколько частей."""
    dst = tmp_path / "domains"
    shutil.copytree(DOMAINS_DIR / "solar", dst / "solar")
    shutil.copytree(DOMAINS_DIR / "rag", dst / "rag")
    cfg = dst / "solar" / "extract.yaml"
    text = cfg.read_text(encoding="utf-8")
    assert text.count("    part_input_bytes: 30000") == 1  # этап results Solar
    cfg.write_text(text.replace("    part_input_bytes: 30000", "    part_input_bytes: 14000"), encoding="utf-8")
    return dst


def _many_results_document():
    parsed = document()
    for i in range(12):
        sentence = f"Device batch {i} reached a power conversion efficiency of {20 + i / 10:.1f}% under AM1.5G. " * 6
        parsed["blocks"].append({"block_id": f"p4_x{i + 1}", "kind": "text", "page": 4, "text_pdf": sentence})
    return parsed


def _part_failing_client(calls, error=None):
    seen = {"results": 0}
    error = error or LLMError("schema_validation", "JSON failed schema validation: extra_forbidden")

    def transport(_model, messages, schema, _options):
        stage = schema["title"].removeprefix("Pass_")
        calls.append(stage)
        if stage == "results":
            seen["results"] += 1
            if seen["results"] == 1:
                raise error
            return json.dumps({"Result": []})
        return json.dumps(answers()[stage])

    return LLMClient("test-mock", transport)


def _results_parts(tmp_path, monkeypatch, tolerant_mode, error=None):
    monkeypatch.setattr("core.extract.MIN_PART_BLOCK_BYTES", 1000)  # тесту нужны мелкие части
    if tolerant_mode:
        monkeypatch.setenv("VINITI_TOLERANT", "1")
    else:
        monkeypatch.delenv("VINITI_TOLERANT", raising=False)
    calls = []
    extractor = Extractor("solar", domains_dir=_small_parts_domain(tmp_path))
    result = extractor.extract(_many_results_document(), decision(), _part_failing_client(calls, error))
    return calls, [p for p in result.parts if p["stage"] == "results"]


@pytest.mark.parametrize("tolerant_mode", [False, True])
def test_failed_part_does_not_block_rest(tmp_path, monkeypatch, tolerant_mode):
    """Цикл частей роли 3 (`_request_part`): сбой одной части не останавливает остальные части этапа."""
    calls, parts = _results_parts(tmp_path, monkeypatch, tolerant_mode)
    assert len(parts) >= 2 and calls.count("results") == len(parts)
    assert parts[0]["status"] == "failed" and all(p["status"] == "completed" for p in parts[1:])


@pytest.mark.parametrize("tolerant_mode", [False, True])
def test_billing_error_stops_remaining_parts(tmp_path, monkeypatch, tolerant_mode):
    calls, parts = _results_parts(tmp_path, monkeypatch, tolerant_mode, LLMError("billing_required", "No balance"))
    assert len(parts) >= 2 and calls.count("results") == 1
    assert parts[0]["status"] == "failed" and all(p["status"] == "pending" for p in parts[1:])


# ---------------------------------------------------------------- значения графиков и таблицы с числами

def _with_figure_and_bare_table():
    parsed = document()
    parsed["blocks"] += [
        {"block_id": "p5_c1", "kind": "caption", "page": 5, "text_pdf": "Fig. 2. Stability of the champion device.",
         "label": "Fig. 2", "caption_of": "p5_f1"},
        {"block_id": "p5_f1", "kind": "picture", "page": 5, "label": "Fig. 2", "caption_ids": ["p5_c1"],
         "text": "", "text_pdf": "",
         "chart_values": [{"series": "champion", "x": "1000 h", "metric": "normalized PCE", "value": "90",
                           "unit": "%", "printed": False, "panel": None}]},
        {"block_id": "p6_h1", "kind": "section_header", "page": 6, "text": "Appendix"},
        {"block_id": "p6_t1", "kind": "table", "page": 6, "text": "", "text_pdf": "A 1.2 3.4",
         "cells": [{"cell_id": "p6_t1_r0c0", "row": 0, "col": 0, "header": True, "text_pdf": "A"},
                   {"cell_id": "p6_t1_r1c0", "row": 1, "col": 0, "text_pdf": "1.2 3.4"}]},
    ]
    return parsed


def _results_request(parsed):
    calls = []
    Extractor("solar").extract(parsed, decision(), mock_client(answers(), calls))
    return [request for stage, request, _ in calls if stage == "results"]


def test_chart_values_reach_results_request():
    blocks = [b for request in _results_request(_with_figure_and_bare_table()) for b in request["blocks"]]
    figure = next(b for b in blocks if b["block_id"] == "p5_f1")
    assert figure["chart_values"] == [{"series": "champion", "x": "1000 h", "metric": "normalized PCE",
                                       "value": "90", "unit": "%", "printed": False}]


def test_table_with_numbers_kept_in_results_context():
    blocks = [b["block_id"] for request in _results_request(_with_figure_and_bare_table()) for b in request["blocks"]]
    assert "p6_t1" in blocks


def test_decimal_and_percentage_paragraphs_reach_results_without_keywords():
    parsed = document()
    parsed["blocks"].extend([
        {"block_id": "decimal", "kind": "paragraph", "page": 6, "section": "Error analysis",
         "text_pdf": "Cohen's kappa between the judge and humans was 0.71."},
        {"block_id": "percent", "kind": "list_item", "page": 6, "section": "Error analysis",
         "text_pdf": "84% of participants agreed."},
        {"block_id": "year", "kind": "text", "page": 6, "section": "Error analysis",
         "text_pdf": "The dataset was released in 2023."},
        {"block_id": "thanks", "kind": "text", "page": 7, "section": "Acknowledgements",
         "text_pdf": "Supported under grant 2.03."},
    ])
    blocks = [b["block_id"] for request in _results_request(parsed) for b in request["blocks"]]
    assert {"decimal", "percent"} <= set(blocks)
    assert {"year", "thanks"}.isdisjoint(blocks)


def test_no_chart_values_key_without_charts():
    blocks = [b for request in _results_request(document()) for b in request["blocks"]]
    assert not any("chart_values" in b for b in blocks)


def test_chart_instructions_only_where_needed():
    """Пояснение про chart_values добавляет код роли 3 только к запросам с графиками; статичные промпты
    results его не содержат — без графиков промпт и кэш ответов не меняются."""
    from core.extract import _CHART_INSTRUCTIONS
    assert "chart_values" in _CHART_INSTRUCTIONS
    for domain in ("rag", "solar"):
        assert "chart_values" not in (DOMAINS_DIR / domain / "prompts" / "results.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------- весь конвейер: неполное извлечение выгружается

@pytest.mark.parametrize("tolerant_mode,status", [(False, "failed"), (True, "ok")])
def test_pipeline_exports_incomplete_article_only_in_tolerant_mode(tmp_path, monkeypatch, tolerant_mode, status):
    from core import adapter
    from core.contracts import Article
    from core.pipeline import process_article
    from core.store import Store

    from .test_core_integration import _stage_fixture_pdf

    if tolerant_mode:
        monkeypatch.setenv("VINITI_TOLERANT", "1")
    else:
        monkeypatch.delenv("VINITI_TOLERANT", raising=False)
    raw = document()
    pdf_path = tmp_path / "DUMMY.pdf"
    _stage_fixture_pdf(raw, pdf_path, monkeypatch)
    fixture = _dangling()
    fixture[PASS_NAMES[3]]["Result"] = fixture[PASS_NAMES[3]]["Result"][:2]  # только записи, валидные для контракта
    stages = adapter.build("solar", tmp_path, cache_dir=tmp_path / "cache", client=mock_client(fixture, []))
    with Store(tmp_path / "results.sqlite") as store:
        outcome = process_article(Article("solar", pdf_path), stages, store)
        assert outcome.status == status, outcome
        if tolerant_mode:
            card = store.get_card("solar", "DUMMY", "R1")
            assert card["fields"].get("device_id") is None and card["fields"]["raw_value"] == "22.4"


def test_single_pass_retry_respects_request_budget(tmp_path, tolerant):
    calls = []
    extractor = Extractor("solar", cache_dir=tmp_path)
    result = extractor.extract(
        document(), decision(),
        _flaky_client(answers(), calls, PASS_NAMES[0], LLMError("service_unavailable", "503", status=503)),
        max_requests=1, stop_on_llm_error=True,
    )
    assert calls == [PASS_NAMES[0]]
    assert result.requests_used == 1 and result.incomplete


def test_cli_resumes_tolerant_incomplete_attempt_and_stops_on_402(tmp_path, tolerant, monkeypatch):
    from cli import main
    from .test_core_integration import _stage_fixture_pdf

    raw = document()
    _stage_fixture_pdf(raw, tmp_path / "DUMMY.pdf", monkeypatch)
    (tmp_path / "NEXT.pdf").touch()
    calls = []
    fixtures = answers()
    fixtures["results"]["Result"][-1]["extraction_status"] = "present_not_extractable"
    client = _flaky_client(fixtures, calls, PASS_NAMES[1], LLMError("billing_required", "402", status=402))
    monkeypatch.setattr("core.llm.create_client", lambda *_args, **_kwargs: client)
    db = tmp_path / "run.sqlite"
    report = tmp_path / "report.jsonl"
    run = ["run", "solar", str(tmp_path), "--provider", "kie", "--db", str(db),
           "--cache-dir", str(tmp_path / "cache"), "--report", str(report)]
    assert main(run) == 1
    first = json.loads(report.read_text())
    assert first["publication_id"] == "DUMMY" and first["incomplete"]
    assert first["processing"]["request_log"][-1]["http_status"] == 402
    assert calls == list(PASS_NAMES[:2])
    export = ["export", "solar", str(tmp_path), str(tmp_path / "csv"), "--db", str(db), "--pdf", "DUMMY"]
    assert main(export) == 1

    calls.clear()
    assert main([*run, "--failed-only"]) == 0
    resumed = json.loads(report.read_text())
    assert resumed["publication_id"] == "DUMMY" and not resumed["incomplete"]
    assert calls == list(PASS_NAMES[1:])
    assert main(export) == 0


# ---------------------------------------------------------------- сбой части промежуточного этапа

def _stage_part_failing_client(calls, stage_to_fail):
    seen = {}

    def transport(_model, messages, schema, _options):
        stage = schema["title"].removeprefix("Pass_")
        calls.append(stage)
        seen[stage] = seen.get(stage, 0) + 1
        if stage == stage_to_fail and seen[stage] == 1:
            raise LLMError("invalid_json", "The final answer is not a single valid JSON document.")
        return json.dumps(answers()[stage] if stage != "results" else {"Result": []})

    return LLMClient("test-mock", transport)


@pytest.mark.parametrize("tolerant_mode", [False, True])
def test_partial_middle_stage_continues_to_results_only_in_tolerant_mode(tmp_path, monkeypatch, tolerant_mode):
    """Круг 1: битый ответ одной части этапа experiments/devices_layers обрывал все следующие этапы,
    и results не запускался. В терпимом режиме конвейер идёт дальше."""
    monkeypatch.setattr("core.extract.MIN_PART_BLOCK_BYTES", 1000)  # тесту нужны мелкие части
    if tolerant_mode:
        monkeypatch.setenv("VINITI_TOLERANT", "1")
    else:
        monkeypatch.delenv("VINITI_TOLERANT", raising=False)
    dst = tmp_path / "domains"
    shutil.copytree(DOMAINS_DIR / "solar", dst / "solar")
    shutil.copytree(DOMAINS_DIR / "rag", dst / "rag")
    cfg = dst / "solar" / "extract.yaml"
    text = cfg.read_text(encoding="utf-8")
    import re as _re
    text, n = _re.subn(r"(- id: devices_layers\s+part_input_bytes: )\d+", r"\g<1>14000", text)
    assert n == 1  # этап устройств делится на части
    cfg.write_text(text, encoding="utf-8")
    calls = []
    result = Extractor("solar", domains_dir=dst).extract(
        _many_results_document(), decision(), _stage_part_failing_client(calls, PASS_NAMES[1]))
    parts = [p for p in result.parts if p["stage"] == PASS_NAMES[1]]
    assert len(parts) >= 2 and parts[0]["status"] == "failed"
    assert result.passes[PASS_NAMES[1]] == "partial"
    assert ("results" in calls) is tolerant_mode


def test_large_prior_context_still_leaves_room_for_blocks():
    """Круг 1b: у RAG D002/D015 40–52 конфигурации прошлых этапов занимали весь лимит части results,
    и этап пропускался (no_context). Теперь под блоки всегда остаётся MIN_PART_BLOCK_BYTES."""
    from core.extract import MIN_PART_BLOCK_BYTES, _Document
    extractor = Extractor("solar")
    spec, response, prompt = extractor.stages[-1]
    view = _Document(document())
    huge_prior = {"prior": {"Measurement": [{"measurement_id": f"MS{i}", "note": "x" * 400} for i in range(120)]}}
    groups, omitted = extractor._part_requests(view, spec, response, prompt, huge_prior)
    assert groups and not omitted
    assert 5000 <= MIN_PART_BLOCK_BYTES <= 16000


@pytest.mark.parametrize("think", [None, False])
def test_stage_token_limit_keeps_client_reasoning_setting(think):
    """Круг 1d: этап с max_output_tokens создавал настройки с нуля, и think=False (KIE_REASONING=none)
    терялся — модель рассуждала во всех запросах. Теперь сохраняются настройки клиента."""
    from core.llm import GenerationOptions
    seen = []

    def transport(_model, messages, schema, options):
        seen.append(options)
        return json.dumps(answers()[schema["title"].removeprefix("Pass_")])

    client = LLMClient("test-mock", transport, default_options=GenerationOptions(max_tokens=512, think=think))
    Extractor("solar").extract(document(), decision(), client)
    assert seen and all(o.think is think for o in seen)
    assert any(o.max_tokens != 512 for o in seen)  # лимит этапа применён


# ---------------------------------------------------------------- поток KIE (против обрыва шлюза на 125 с)

def _sse(*events):
    return [f"data: {json.dumps(e)}" for e in events] + ["data: [DONE]"]


def test_kie_stream_collects_final_response_with_credits():
    from core.llm import _collect_kie_stream, _kie_answer
    final = {"status": "completed", "usage": {"input_tokens": 10, "output_tokens": 5},
             "output": [{"type": "message", "content": [{"type": "output_text", "text": '{"x": 1}'}]}]}
    lines = ["event: response.created", *_sse({"type": "response.created", "response": {"status": "in_progress"}},
                                              {"type": "response.output_text.delta", "delta": '{"x"'},
                                              {"type": "response.completed", "response": final, "credits_consumed": 0.25})]
    body = _collect_kie_stream(lines)
    assert body["credits_consumed"] == 0.25 and body["usage"]["output_tokens"] == 5
    assert _kie_answer(body, "responses") == '{"x": 1}'


def test_kie_stream_incomplete_and_errors():
    from core.llm import LLMError, _collect_kie_stream, _kie_answer
    incomplete = _collect_kie_stream(_sse({"type": "response.incomplete", "response": {
        "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "output": []}}))
    with pytest.raises(LLMError) as err:
        _kie_answer(incomplete, "responses")
    assert err.value.code == "output_limit"
    with pytest.raises(LLMError) as err:
        _collect_kie_stream(_sse({"type": "response.output_text.delta", "delta": "{"}))
    assert err.value.code == "invalid_response"  # поток оборвался без финального события
    failed = _collect_kie_stream(_sse({"type": "error", "error": {"message": "server error", "code": "server_error"}}))
    with pytest.raises(LLMError):
        _kie_answer(failed, "responses")


def test_large_chart_split_into_parts_without_losing_values():
    """Рисунок с 40 значениями графика: части по ≤ CHART_VALUES_PER_PART значений, тот же block_id,
    все значения ровно по одному разу."""
    from core.extract import CHART_VALUES_PER_PART
    parsed = document()
    values = [{"series": "s", "x": str(i), "value": f"{i}.5", "printed": False} for i in range(40)]
    parsed["blocks"].append({"block_id": "p4_f9", "page": 4, "kind": "picture", "label": "Figure 9",
                             "chart_values": values})
    calls = []
    Extractor("solar").extract(parsed, decision(), mock_client(answers(), calls))
    chunks = [b for stage, payload, _ in calls if stage == "results" for b in payload["blocks"] if b["block_id"] == "p4_f9"]
    assert len(chunks) == 3 and all(len(b["chart_values"]) <= CHART_VALUES_PER_PART for b in chunks)
    sent = [v["x"] for b in chunks for v in b["chart_values"]]
    assert sorted(sent, key=int) == [str(i) for i in range(40)]
    assert {b["chart_part"] for b in chunks} == {"1/3", "2/3", "3/3"}


# ---------------------------------------------------------------- добор пропущенного (VINITI_RECALL=1) и фильтр Solar

def _recall_document():
    parsed = document()
    parsed["blocks"] += [
        {"block_id": "p5_h1", "kind": "section_header", "page": 5, "text": "Results"},
        {"block_id": "p5_t1", "kind": "table", "page": 5, "label": "Table 2", "text": "", "text_pdf": "",
         "cells": [{"cell_id": "p5_t1_r0c0", "row": 0, "col": 0, "header": True, "text_pdf": "Sample"},
                   {"cell_id": "p5_t1_r0c1", "row": 0, "col": 1, "header": True, "text_pdf": "PCE (%)"},
                   {"cell_id": "p5_t1_r0c2", "row": 0, "col": 2, "header": True, "text_pdf": "Voc (V)"},
                   {"cell_id": "p5_t1_r1c0", "row": 1, "col": 0, "text_pdf": "A1"},
                   {"cell_id": "p5_t1_r1c1", "row": 1, "col": 1, "text_pdf": "20.1"},
                   {"cell_id": "p5_t1_r1c2", "row": 1, "col": 2, "text_pdf": "1.05"}]},
        {"block_id": "p5_x1", "kind": "text", "page": 5, "text_pdf": "The hysteresis index of device A1 was 0.07."},
    ]
    return parsed


def _recall_client(calls):
    recall_answer = {"Result": [{"result_id": "recall_hi", "metric_name": "HI", "raw_value": "0.07",
                                 "result_origin": "primary", "provenance": {"source_block_ids": ["p5_x1"]}}]}

    def transport(_model, messages, schema, _options):
        stage = schema["title"].removeprefix("Pass_")
        recall = "RECALL PASS" in messages[0]["content"]
        calls.append((stage, recall, json.loads(messages[1]["content"])))
        if recall:
            return json.dumps(recall_answer)
        return json.dumps(answers()[stage])

    return LLMClient("test-mock", transport)


def test_recall_adds_table_cells_and_missed_numbers(monkeypatch):
    monkeypatch.setenv("VINITI_RECALL", "1")
    calls = []
    result = Extractor("solar").extract(_recall_document(), decision(), _recall_client(calls))
    ids = {r.result_id: r for r in result.records["Result"]}
    assert ids["table_p5_t1_r1c1"].metric_name == "PCE" and ids["table_p5_t1_r1c1"].raw_value == "20.1"
    assert ids["table_p5_t1_r1c2"].metric_name == "Voc"
    recall_calls = [payload for stage, recall, payload in calls if recall]
    assert recall_calls and any(f["value"] == "0.07" for f in recall_calls[0]["focus"])
    assert "recall_hi" in ids and ids["recall_hi"].raw_value == "0.07"


def test_recall_is_off_by_default(monkeypatch):
    monkeypatch.delenv("VINITI_RECALL", raising=False)
    calls = []
    result = Extractor("solar").extract(_recall_document(), decision(), _recall_client(calls))
    assert not any(recall for _, recall, _ in calls)
    assert not any(r.result_id.startswith(("table_", "recall_")) for r in result.records["Result"])


def test_solar_material_metrics_are_not_results():
    from core.result_records import refine_results
    from core.extract import _Document
    fixture = answers()
    extractor = Extractor("solar")
    rows = [extractor.models.validate_record("Result", {
        "publication_id": "DUMMY", "result_id": rid, "metric_name": name, "raw_value": value,
        "result_origin": "primary", "provenance": {"source_block_ids": ["p3_x1"]}})
        for rid, name, value in (("R1", "PCE", "21.1"), ("R2", "Urbach energy", "18.5"),
                                 ("R3", "electron diffusion length", "1.2"), ("R4", "fill factor", "79"))]
    kept, removed = refine_results(rows, "solar", _Document(document()))
    assert {r.result_id for r in kept} == {"R1", "R4"} and removed == {"R2": "not_device_metric", "R3": "not_device_metric"}


# ---------------------------------------------------------------- параллельные части (VINITI_PART_WORKERS)

def _parallel_client(state):
    import threading
    import time
    guard = threading.Lock()

    def transport(_model, messages, schema, _options):
        stage = schema["title"].removeprefix("Pass_")
        if stage != "results":
            return json.dumps(answers()[stage])
        payload = json.loads(messages[1]["content"])
        with guard:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        time.sleep(0.2)
        with guard:
            state["active"] -= 1
        client.last_usage["credits_consumed"] = float(len(payload["blocks"]))
        rows = []
        for block in payload["blocks"]:
            i = int(block["block_id"].removeprefix("p4_x")) - 1 if block["block_id"].startswith("p4_x") else None
            if i is not None:
                rows.append({"result_id": f"R_{block['block_id']}", "metric_name": "PCE",
                             "raw_value": f"{20 + i / 10:.1f}", "raw_unit": "%", "result_origin": "primary",
                             "provenance": {"source_block_ids": [block["block_id"]]}})
        return json.dumps({"Result": rows})

    client = LLMClient("test-mock", transport)
    return client


def _parallel_run(tmp_path, monkeypatch, workers):
    monkeypatch.setattr("core.extract.MIN_PART_BLOCK_BYTES", 1000)
    monkeypatch.setenv("VINITI_PART_WORKERS", str(workers))
    state = {"active": 0, "peak": 0}
    root = tmp_path / f"w{workers}"
    extractor = Extractor("solar", domains_dir=_small_parts_domain(root), cache_dir=root / "cache")
    result = extractor.extract(_many_results_document(), decision(), _parallel_client(state))
    return result, state


def test_parallel_parts_give_same_records_and_accounting(tmp_path, monkeypatch):
    seq, seq_state = _parallel_run(tmp_path, monkeypatch, 1)
    par, par_state = _parallel_run(tmp_path, monkeypatch, 8)
    assert seq_state["peak"] == 1 and par_state["peak"] > 1
    seq_parts = [p for p in seq.parts if p["stage"] == "results"]
    par_parts = [p for p in par.parts if p["stage"] == "results"]
    assert len(par_parts) >= 3 and len(par_parts) == len(seq_parts)
    assert all(p["status"] == "completed" and not p["cached"] and p["requests"] == 1 for p in par_parts)
    # расход каждой части — её собственный (учёт usage свой у каждого потока)
    assert all(p["usage"]["credits_consumed"] == len(p["block_ids"]) for p in par_parts)
    assert par.requests_used == seq.requests_used
    key = lambda r: (r.result_id, r.raw_value)  # noqa: E731
    assert sorted(map(key, par.records["Result"])) == sorted(map(key, seq.records["Result"]))
    assert [p["block_ids"] for p in par_parts] == [p["block_ids"] for p in seq_parts]


def test_parallel_parts_reuse_cache_without_requests(tmp_path, monkeypatch):
    first, _ = _parallel_run(tmp_path, monkeypatch, 8)
    monkeypatch.setenv("VINITI_PART_WORKERS", "8")
    state = {"active": 0, "peak": 0}
    root = tmp_path / "w8"
    again = Extractor("solar", domains_dir=root / "domains", cache_dir=root / "cache").extract(
        _many_results_document(), decision(), _parallel_client(state))
    assert state["peak"] == 0
    assert all(p["cached"] for p in again.parts if p["stage"] == "results")
    assert sorted(r.result_id for r in again.records["Result"]) == sorted(r.result_id for r in first.records["Result"])


# ---------------------------------------------------------------- таблица из подтаблиц со своими шапками

def test_table_with_many_header_runs_keeps_every_row():
    cells = []
    header_rows = {0} | {r for start in (10, 20, 30, 40) for r in range(start, start + 4)}
    for row in range(50):
        for col in range(6):
            header = row in header_rows
            text = f"Category {row} heading with a fairly long label {col}" if header else f"{row}.{col}"
            cells.append({"cell_id": f"t_r{row}c{col}", "row": row, "col": col, "header": header, "text_pdf": text})
    block = {"block_id": "t", "kind": "table", "page": 8, "label": "Table 3", "cells": cells}
    fragments, omitted = Extractor._split_table(block, 4000, 3)
    assert not omitted
    data_rows = {c["row"] for f in fragments for c in f["cells"] if not c["header"]}
    assert data_rows == set(range(50)) - header_rows
    late = next(f for f in fragments if any(c["row"] == 45 for c in f["cells"]))
    assert {c["row"] for c in late["cells"] if c["header"]} == {0, 40, 41, 42, 43}


def test_table_with_one_header_keeps_all_headers():
    cells = [{"cell_id": f"t_r{r}c{c}", "row": r, "col": c, "header": r < 2, "text_pdf": f"{r}{c}"}
             for r in range(8) for c in range(3)]
    fragments, omitted = Extractor._split_table({"block_id": "t", "kind": "table", "page": 1, "cells": cells}, 4000, 3)
    assert not omitted and all({0, 1} <= {c["row"] for c in f["cells"]} for f in fragments)


# ---------------------------------------------------------------- точность Solar: детерминированные фильтры

def _solar_doc():
    parsed = document()
    parsed["blocks"] += [
        {"block_id": "p2_h1", "kind": "section_header", "page": 2, "text": "Introduction"},
        {"block_id": "p2_x1", "kind": "text", "page": 2, "text_pdf": "Our device reached a PCE of 21.1%."},
        {"block_id": "p6_h1", "kind": "section_header", "page": 6, "text": "Results"},
        {"block_id": "p6_t1", "kind": "table", "page": 6, "label": "Table 2", "text": "", "cells": [
            {"cell_id": "p6_t1_r0c0", "row": 0, "col": 0, "header": True, "text_pdf": "PCE (%)", "text_source": "pdf"},
            {"cell_id": "p6_t1_r1c0", "row": 1, "col": 0, "text_pdf": "21.1", "text": "21.1", "text_source": "pdf"}]},
        {"block_id": "p6_f1", "kind": "picture", "page": 6, "text": "", "chart_values": [{"value": "21"}]},
        {"block_id": "p7_t1", "kind": "table", "page": 7, "text": "", "cells": [
            {"cell_id": "p7_t1_r0c0", "row": 0, "col": 0, "text_pdf": "21.1", "text": "21.1", "text_source": "pdf_unclipped"},
            {"cell_id": "p7_t1_r1c0", "row": 1, "col": 0, "text_pdf": "19.4", "text": "19.4", "text_source": "pdf"}]},
        {"block_id": "p9_h1", "kind": "section_header", "page": 9, "text": "5. Conclusions"},
        {"block_id": "p9_x1", "kind": "text", "page": 9, "text_pdf": "In summary, a PCE of 23.0% was obtained."},
    ]
    return parsed


def _solar_rows(specs):
    extractor = Extractor("solar")
    return [extractor.models.validate_record("Result", {
        "publication_id": "DUMMY", "result_id": rid, "metric_name": name, "raw_value": value,
        "result_origin": "primary", "provenance": {"source_block_ids": sources}}) for rid, name, value, sources in specs]


def test_solar_precision_filters():
    from core.result_records import refine_results
    from core.extract import _Document
    rows = _solar_rows([
        ("TABLE", "PCE", "21.1", ["p6_t1_r1c0"]),
        ("CHART_COPY", "PCE", "~21.0", ["p6_f1"]),           # отсчёт с графика = напечатанное 21.1 (≤ 2 %)
        ("NO_NUMBER", "PCE", "highest efficiency", ["p6_t1_r1c0"]),
        ("OFFPAGE", "PCE", "21.1", ["p7_t1_r0c0"]),          # невидимая часть с. 7, число видно на с. 6
        ("VISIBLE", "PCE", "19.4", ["p7_t1_r1c0"]),
        ("INTRO_REPEAT", "PCE", "21.1", ["p2_x1"]),
        ("CONCLUSION", "PCE", "23.0", ["p9_x1"]),
    ])
    kept, removed = refine_results(rows, "solar", _Document(_solar_doc()))
    assert {r.result_id for r in kept} == {"TABLE", "VISIBLE"}
    assert removed == {"CHART_COPY": "estimated_chart_value", "NO_NUMBER": "no_numeric_value",
                       "OFFPAGE": "cell_text_not_in_pdf", "INTRO_REPEAT": "repeat_in_introduction_or_discussion",
                       "CONCLUSION": "conclusion_repeat"}


def test_solar_unique_intro_and_chart_values_stay():
    from core.result_records import refine_results
    from core.extract import _Document
    rows = _solar_rows([("INTRO_OWN", "PCE", "21.1", ["p2_x1"]), ("CHART", "PCE", "17.0", ["p6_f1"])])
    kept, removed = refine_results(rows, "solar", _Document(_solar_doc()))
    assert {r.result_id for r in kept} == {"INTRO_OWN", "CHART"} and not removed


def test_recall_skips_spread_after_plus_minus():
    from core import recall
    from core.extract import _Document, ExtractionResult
    parsed = document()
    parsed["blocks"].append({"block_id": "p5_t1", "kind": "table", "page": 5, "text": "", "cells": [
        {"cell_id": "p5_t1_r0c0", "row": 0, "col": 0, "header": True, "text_pdf": "Voc (mV)"},
        {"cell_id": "p5_t1_r1c0", "row": 1, "col": 0, "text_pdf": "305 ± 32 (324)"}]})
    result = ExtractionResult("solar", "DUMMY", "completed")
    result.parts.append({"stage": "results", "status": "completed", "block_ids": ["p5_t1"], "cell_ids": ["p5_t1_r1c0"]})
    values = {c["value"] for c in recall.uncovered_candidates(_Document(parsed), result)}
    assert values == {"305", "324"}


# ---------------------------------------------------------------- точность RAG и дочитывание графиков

def _rag_rows(specs):
    extractor = Extractor("rag")
    return [extractor.models.validate_record("Result", {
        "publication_id": "DUMMY", "result_id": rid, "metric_name": name, "raw_value": value,
        "result_origin": "primary", "provenance": {"source_block_ids": sources}}) for rid, name, value, sources in specs]


def _rag_doc():
    parsed = document()
    parsed["domain"] = "rag"
    parsed["blocks"] += [
        {"block_id": "p15_f1", "kind": "picture", "page": 15, "label": "Figure 6", "caption_ids": ["p15_c1"],
         "chart_values": [{"value": "9"}]},
        {"block_id": "p15_c1", "kind": "caption", "page": 15, "text_pdf": "Figure 6: Case study of multi-hop numerical extraction."},
        {"block_id": "p12_f1", "kind": "picture", "page": 12, "label": "Figure 4", "caption_ids": ["p12_c1"],
         "chart_values": [{"value": "65.8"}]},
        {"block_id": "p12_c1", "kind": "caption", "page": 12, "text_pdf": "Figure 4: Accuracy vs number of examples."},
        {"block_id": "p7_t2", "kind": "table", "page": 7, "text": "", "cells": [
            {"cell_id": "p7_t2_r0c1", "row": 0, "col": 1, "header": True, "text_pdf": "Wikipedia"},
            {"cell_id": "p7_t2_r1c1", "row": 1, "col": 1, "text_pdf": "165"}]},
    ]
    return parsed


def test_rag_example_figures_and_same_cell_repeats():
    from core.result_records import refine_results
    from core.extract import _Document
    rows = _rag_rows([
        ("CASE", "percentage", "2.71", ["p15_f1"]),
        ("DATA_FIG", "Accuracy", "65.8", ["p12_f1"]),
        ("CELL_A", "Number of QA examples", "165", ["p7_t2_r1c1"]),
        ("CELL_B", "Number of examples", "165", ["p7_t2_r1c1"]),
        ("WORDS", "number of domains", "five", ["p7_t2_r1c1"]),
    ])
    kept, removed = refine_results(rows, "rag", _Document(_rag_doc()))
    assert {r.result_id for r in kept} == {"DATA_FIG", "CELL_A"}
    assert removed == {"CASE": "example_figure_content", "CELL_B": "same_cell_same_value", "WORDS": "no_numeric_value"}


def test_chart_completion_pass_adds_only_missing_values(tmp_path, monkeypatch):
    from core import charts
    calls = []
    first = [{"panel": "a", "series": "S", "x": str(i), "value": str(i), "unit": None, "printed": True} for i in range(25)]

    def reader(_png, prompt):
        calls.append(prompt)
        if "ALREADY listed" in prompt:
            return {"values": first[:2] + [{"panel": "b", "series": "T", "x": "q", "value": "7.5", "printed": False}],
                    "usage": {"credits_consumed": 0.5}}
        return {"values": first, "usage": {"credits_consumed": 1.0}}

    monkeypatch.setattr(charts, "crop_png", lambda *_a, **_k: b"png")
    parsed = {"publication_id": "X", "domain": "rag", "pdf": "x.pdf", "blocks": [
        {"block_id": "p1_f1", "kind": "picture", "page": 1, "label": "Figure 1", "bbox": [0, 0, 300, 300],
         "caption_ids": []}]}
    stats = charts.enrich(parsed, "x.pdf", domain="rag", mode="on", reader=reader, model="m", cache_dir=tmp_path)
    values = parsed["blocks"][0]["chart_values"]
    assert len(calls) == 2 and len(values) == 26 and values[-1]["completion"] and stats["completed_values"] == 1
    # из кэша — без запросов; при VINITI_CHART_COMPLETE=0 второго прохода нет
    parsed["blocks"][0].pop("chart_values")
    charts.enrich(parsed, "x.pdf", domain="rag", mode="cache", model="m", cache_dir=tmp_path)
    assert len(parsed["blocks"][0]["chart_values"]) == 26 and len(calls) == 2
    monkeypatch.setenv("VINITI_CHART_COMPLETE", "0")
    charts.enrich(parsed, "x.pdf", domain="rag", mode="cache", model="m", cache_dir=tmp_path)
    assert len(parsed["blocks"][0]["chart_values"]) == 25


# ---------------------------------------------------------------- Solar: только напечатанные значения с графиков

def test_solar_charts_keep_only_printed_values(tmp_path, monkeypatch):
    from core import charts
    monkeypatch.setattr(charts, "crop_png", lambda *_a, **_k: b"png")
    values = [{"panel": None, "series": "A", "x": "1", "value": "21.3", "printed": True},
              {"panel": None, "series": "A", "x": "2", "value": "19.8", "printed": False}]

    def reader(_png, _prompt):
        return {"values": values, "usage": {}}

    def run():
        parsed = {"publication_id": "X", "domain": "solar", "pdf": "x.pdf", "blocks": [
            {"block_id": "p1_f1", "kind": "picture", "page": 1, "label": "Figure 1", "bbox": [0, 0, 300, 300],
             "caption_ids": []}]}
        charts.enrich(parsed, "x.pdf", domain="solar", mode="on", reader=reader, model="m", cache_dir=tmp_path)
        return [v["value"] for v in parsed["blocks"][0]["chart_values"]]

    assert run() == ["21.3"]
    monkeypatch.setenv("VINITI_CHART_ESTIMATES", "1")
    assert run() == ["21.3", "19.8"]


def test_solar_estimated_chart_results_removed():
    from core.result_records import refine_results
    from core.extract import _Document
    rows = _solar_rows([("EST", "Voc", "~0.304", ["p6_f1"]), ("PRINTED_FIG", "PCE", "17.4", ["p6_f1"]),
                        ("TEXT_APPROX", "PCE", "~17", ["p2_x1"])])
    kept, removed = refine_results(rows, "solar", _Document(_solar_doc()))
    assert {r.result_id for r in kept} == {"PRINTED_FIG", "TEXT_APPROX"} and removed == {"EST": "estimated_chart_value"}


def test_result_without_metric_name_removed():
    from core.result_records import refine_results
    from core.extract import _Document
    rows = _rag_rows([("OK", "Accuracy", "65.8", ["p12_f1"]), ("NONAME", "", "0.5", ["p12_f1"])])
    kept, removed = refine_results(rows, "rag", _Document(_rag_doc()))
    assert [r.result_id for r in kept] == ["OK"] and removed == {"NONAME": "no_metric_name"}


def test_chart_reader_streams_and_retries_once(monkeypatch):
    from core import charts
    calls = []

    class Raw:
        headers = {"content-type": "text/event-stream"}

        def iter_lines(self):
            body = {"status": "completed", "output": [{"type": "message", "content": [
                {"type": "output_text", "text": '{"values": [{"value": "12.5", "printed": true}]}'}]}]}
            yield "data: " + json.dumps({"type": "response.completed", "response": body, "credits_consumed": 0.3})

        def close(self):
            pass

    class Responses:
        class with_raw_response:
            @staticmethod
            def create(**params):
                calls.append(params["stream"])
                if len(calls) == 1:
                    raise RuntimeError("524")
                return type("R", (), {"http_response": Raw()})()

    monkeypatch.setattr(charts, "_settings", lambda: {"key": "k", "base_url": "u", "model": "m", "timeout": 5})
    import openai
    monkeypatch.setattr(openai, "OpenAI", lambda **_k: type("C", (), {"responses": Responses})())
    read, _ = charts.kie_reader()
    got = read(b"png", "prompt")
    assert calls == [True, True] and got["values"][0]["value"] == "12.5" and got["usage"]["credits_consumed"] == 0.3


def test_chart_read_failure_is_marked(tmp_path, monkeypatch):
    from core import charts
    monkeypatch.setattr(charts, "crop_png", lambda *_a, **_k: b"png")
    parsed = {"publication_id": "X", "domain": "rag", "pdf": "x.pdf", "blocks": [
        {"block_id": "p1_f1", "kind": "picture", "page": 1, "label": "Figure 1", "bbox": [0, 0, 300, 300], "caption_ids": []}]}

    def reader(_png, _prompt):
        raise TimeoutError("gateway")

    stats = charts.enrich(parsed, "x.pdf", domain="rag", mode="on", reader=reader, model="m", cache_dir=tmp_path,
                          log=lambda _m: None)
    assert stats["failed"] == 1 and parsed["blocks"][0]["chart_read_failed"] == "TimeoutError"


def test_best_defaults_fill_only_missing_variables():
    from core import defaults
    env = {"VINITI_PART_WORKERS": "1"}
    applied = defaults.apply(env)
    assert env["VINITI_PART_WORKERS"] == "1" and "VINITI_PART_WORKERS" not in applied
    assert env["VINITI_RECALL"] == "1" and env["VINITI_PRESUME_SCOPE"] == "1" and env["VINITI_CHARTS"] == "on"
    assert env["KIE_NO_THINK_STAGES"].startswith("publication_materials")


def test_cli_applies_best_defaults_only_as_program():
    import subprocess
    import sys as _sys
    code = ("import os, runpy, sys; sys.argv=['cli.py','--help']\n"
            "try:\n runpy.run_path('cli.py', run_name='__main__')\nexcept SystemExit: pass\n"
            "print('RECALL=' + os.environ.get('VINITI_RECALL', '-'))")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("VINITI_", "KIE_NO_THINK"))}
    out = subprocess.run([_sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=Path(__file__).parents[1])
    assert "RECALL=1" in out.stdout
    off = subprocess.run([_sys.executable, "-c", code], capture_output=True, text=True,
                         env={**env, "VINITI_DEFAULTS": "off"}, cwd=Path(__file__).parents[1])
    assert "RECALL=-" in off.stdout
