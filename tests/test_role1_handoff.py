import json

import pytest

from cli import main
from core.extract import Diagnostic, ExtractionResult, Extractor, _Document
from core.filehash import sha256_file
from core.filter import load_filter
from core.llm import GenerationOptions, LLMError, create_client
from eval.run_extraction import _persist, check_resume, run_document

from .test_core_integration import _stage_fixture_pdf
from .test_role3_extract import answers, decision, document, mock_client


def test_budget_limited_blocks_are_saved_and_block_export(tmp_path, monkeypatch, capsys):
    raw = document()
    _stage_fixture_pdf(raw, tmp_path / "DUMMY.pdf", monkeypatch)
    raw["blocks"].append({"block_id": "p3_t99", "page": 3, "kind": "table", "section": "Results", "text": "",
                          "cells": [{"cell_id": "p3_t99_r0c0", "row": 0, "col": 0,
                                     "text": "Performance 21.5% " * 3000}]})
    fixture = answers()
    fixture["results"]["Result"][-1]["extraction_status"] = "present_not_extractable"
    monkeypatch.setattr("core.llm.create_client", lambda _: mock_client(fixture, []))
    db = tmp_path / "db.sqlite"
    report = tmp_path / "run.jsonl"

    assert main(["run", "solar", str(tmp_path), "--provider", "kie", "--db", str(db),
                 "--cache-dir", str(tmp_path / "cache"), "--max-requests", "3", "--report", str(report)]) == 1
    row = json.loads(report.read_text())
    assert row["status"] == "failed" and row["incomplete"] is True
    assert "p3_t99" in row["processing"]["unprocessed_blocks"]["results"]
    capsys.readouterr()
    assert main(["status", "solar", str(tmp_path), "--db", str(db)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["incomplete"] is True and status["processing"] == row["processing"]
    assert main(["export", "solar", str(tmp_path), str(tmp_path / "csv"), "--db", str(db)]) == 1
    assert not (tmp_path / "csv").exists()


def test_source_only_review_keeps_processing_complete():
    result = ExtractionResult("rag", "D016", "partial", passes={"results": "completed"}, links_valid=True,
                              diagnostics=[Diagnostic("ground", "needs_review", "figure_visual_only", "R9")])
    summary = result.processing(["results"])
    assert summary["incomplete"] is False
    assert summary["unprocessed_blocks"] == {}
    assert summary["source_review"][0]["record_id"] == "R9"


def test_result_part_includes_figure_without_numeric_ocr():
    extractor = Extractor("rag")
    spec, response, prompt = extractor.stages[-1]
    blocks = [
        {"block_id": "p6_f7", "page": 6, "kind": "picture", "text": "", "caption_ids": ["p6_c7"]},
        {"block_id": "p6_c7", "page": 6, "kind": "caption", "text": "Fig. 7. Document and topic questions."},
    ]
    groups, omitted = extractor._part_requests(_Document({"blocks": blocks}), spec, response, prompt, {})
    assert not omitted
    block, = groups[0]
    assert block["block_id"] == "p6_f7" and block["captions"][0]["block_id"] == "p6_c7"

    blocks += [
        {"block_id": "p6_x1", "page": 6, "kind": "text", "text": "Figure 7 reports accuracy of 85% on topic questions."},
        {"block_id": "p7_x1", "page": 7, "kind": "text", "text": "Figure 7 reports accuracy of 90% in another discussion."},
    ]
    groups, omitted = extractor._part_requests(_Document({"blocks": blocks}), spec, response, prompt, {})
    assert not omitted
    assert {b["block_id"] for b in groups[0]} == {"p6_f7", "p6_x1"}
    assert {b["block_id"] for b in groups[1]} == {"p7_x1"}


@pytest.mark.parametrize("domain", ["solar", "rag"])
def test_image_readings_are_evidence_even_without_caption_or_ocr(domain):
    extractor = Extractor(domain)
    spec, response, prompt = extractor.stages[-1]
    figure = {"block_id": "p6_f7", "page": 6, "kind": "picture", "label": "Figure 7",
              "chart_values": [{"value": "0.85", "printed": False, "unit": None}]}
    document = _Document({"blocks": [figure]})
    expected = [{"value": "0.85", "printed": False}]
    blocks, ids, omitted = document.context(spec, 1000)
    assert not omitted
    assert ids == {"p6_f7"} and blocks[0]["chart_values"] == expected
    assert all(not b.get("chart_values") for earlier, _, _ in extractor.stages[:-1]
               for b in document.context(earlier, 1000)[0])
    groups, omitted = extractor._part_requests(document, spec, response, prompt, {})
    assert not omitted and groups[0][0]["chart_values"] == expected
    figure["chart_values"][0]["value"] = "0" * 40000
    groups, omitted = extractor._part_requests(document, spec, response, prompt, {})
    assert not groups and omitted == ["p6_f7"]


@pytest.mark.parametrize("partitioned", [False, True])
def test_image_readings_add_instructions_only_to_requests_that_use_them(tmp_path, partitioned):
    raw = document()
    calls = []
    client = mock_client(answers(), calls)
    extractor = Extractor("solar", cache_dir=tmp_path / "cache")
    options = {"max_part_requests": 10} if partitioned else {}
    if partitioned:
        spec, response, prompt = extractor.stages[-1]
        extractor.stages[-1] = (spec.model_copy(update={"table_rows_per_part": 1}), response, prompt)
        table = next(b for b in raw["blocks"] if b["kind"] == "table")
        table["cells"].append({"cell_id": "p3_t1_r2c1", "row": 2, "col": 1, "text_pdf": "20.5"})
    extractor.extract(raw, decision(), client, **options)
    assert all("chart_values are readings" not in prompt for _, _, prompt in calls)

    calls.clear()
    raw["blocks"].append({"block_id": "p4_f7", "page": 4, "kind": "picture", "label": "Figure 7",
                          "chart_values": [{"value": "0.85", "printed": False}]})
    extractor.extract(raw, decision(), client, **options)
    assert calls
    assert all(stage == "results" for stage, _, _ in calls)
    assert any(any(block.get("chart_values") for block in payload["blocks"]) for _, payload, _ in calls)
    for _, payload, prompt in calls:
        assert ("chart_values are readings" in prompt) == any(b.get("chart_values") for b in payload["blocks"])


def test_d002_resume_requires_original_count_and_next_request_key():
    first = {"stage": "experiments", "part": 4, "key": "original", "status": "pending"}
    report = {"parts": [{"status": "cached"}] * 14 + [first, {"status": "pending"}]}
    contract = {"original_failed_part": first, "reused_parts": 14}
    check_resume(report, contract)
    with pytest.raises(ValueError, match="No requests were sent"):
        check_resume({"parts": report["parts"][1:]}, contract)
    with pytest.raises(ValueError, match="No requests were sent"):
        check_resume(report, {**contract, "original_failed_part": {**first, "key": "different"}})


def test_kie_offline_uses_original_model_without_key(tmp_path, monkeypatch):
    monkeypatch.setattr("core.llm._PROJECT_ENV", tmp_path / ".env")
    monkeypatch.delenv("KIE_API_KEY", raising=False)
    client = create_client("kie", model="archived-model", offline=True)
    assert client.model == "archived-model"
    with pytest.raises(LLMError, match="No request was sent"):
        client._transport(client.model, [], {}, client.generation_options())


def test_benchmark_persists_result_for_cli_export(tmp_path, monkeypatch):
    raw = document()
    pdf = tmp_path / "DUMMY.pdf"
    _stage_fixture_pdf(raw, pdf, monkeypatch)
    raw["sha256"] = sha256_file(pdf)
    fixture = answers()
    fixture["results"]["Result"][-1]["extraction_status"] = "present_not_extractable"
    client = mock_client(fixture, [])
    extractor = Extractor("solar", cache_dir=tmp_path / "cache")
    options = GenerationOptions()
    db = tmp_path / "data.sqlite"
    persist = _persist(db, extractor, client, options, {})
    report = run_document(extractor, load_filter("solar"), raw, client, budget=13, options=options, persist=persist)
    assert report["sqlite"]["status"] == "ok"
    assert report["incomplete"] is False and report["requests_used"] <= 13
    csv_dir = tmp_path / "csv"
    assert main(["export", "solar", str(tmp_path), str(csv_dir), "--db", str(db)]) == 0
    assert (csv_dir / "results.csv").is_file()


def test_blind_scoring_rejects_incomplete_archive_before_reading_gold(tmp_path, monkeypatch, capsys):
    from eval.score_extraction import main as score

    preview = tmp_path / "DUMMY.json"
    preview.write_text(json.dumps({"publication_id": "DUMMY", "incomplete": True, "records": {},
                                   "decision": {"in_scope": True}, "grounding": []}))
    monkeypatch.setattr("sys.argv", ["score", "--require-complete", "--records", str(preview),
                                     "--gold-dir", str(tmp_path / "gold"), "--output", str(tmp_path / "out")])
    with pytest.raises(SystemExit, match="2"):
        score()
    assert "need a completed extraction report" in capsys.readouterr().err
