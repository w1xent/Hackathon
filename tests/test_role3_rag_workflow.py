import json

import pytest

from core.contracts import Article, Decision, Document, Review
from core.export import export_csv
from core.extract import ExtractionResult, Extractor, _Document
from core.filter import load_filter, resolve_review
from core.llm import LLMClient, LLMError
from core.models import DomainModels, Provenance
from core.rag_records import without_topic_table_copies
from core.result_records import refine_results
from core.pipeline import Extraction, Stages, process_article
from core.store import Store
from eval.run_extraction import run_document
from eval.score_extraction import score_rag


RAG_PAPER = {
    "domain": "rag", "publication_id": "D999",
    "blocks": [{
        "block_id": "p1_x1", "page": 1, "kind": "text", "section": "Evaluation",
        "text": "We evaluate retrieval-augmented generation on a benchmark dataset. "
                "The system uses an embedding retriever. Recall@5 is 75%.",
    }],
}


def test_rag_extract_and_resume_with_total_budget(tmp_path):
    ids = {"Publication": None, "Dataset": ("dataset_id", "DS1"), "Task": ("task_id", "T1"),
           "Configuration": ("config_id", "C1"), "Experiment": ("experiment_id", "E1"),
           "Result": ("result_id", "R1")}
    calls = []

    def transport(model, messages, schema, options):
        request = json.loads(messages[-1]["content"])
        calls.append(schema["title"])
        rows = {}
        for name in schema["properties"]:
            row = {"provenance": {"source_block_ids": ["p1_x1"], "source_page": 1}}
            if ids[name]:
                field, value = ids[name]
                row[field] = value
            if name == "Result":
                assert request["prior"]["Configuration"][0]["config_id"] == "C1"
                row.update(config_id="C1", experiment_id="E1", dataset_id="DS1", task_id="T1",
                           result_origin="primary", metric_name="Recall", metric_k=5, raw_value="75", raw_unit="%")
            rows[name] = [row]
        return json.dumps(rows)

    llm = LLMClient("test-rag", transport)
    extractor = Extractor("rag", cache_dir=tmp_path)
    classifier = load_filter("rag")
    result = run_document(extractor, classifier, RAG_PAPER, llm, budget=2, options=None, verify_pdf=False)
    assert result["requests_used"] == 2
    assert result["passes"]["experiments"] == "pending"
    result = run_document(extractor, classifier, RAG_PAPER, llm, budget=2, options=None, verify_pdf=False)
    assert result["requests_used"] == 2
    assert result["links_valid"]
    assert result["passes"]["results"] == "completed"
    assert result["parts"] == []
    assert result["records"]["Result"][0]["metric_k"] == 5
    result = run_document(extractor, classifier, RAG_PAPER, llm, budget=0, options=None, verify_pdf=False)
    assert result["requests_used"] == 0
    assert result["passes"]["results"] == "cached"
    assert len(calls) == 4


def test_review_requires_decision_and_valid_evidence():
    classifier = load_filter("rag")
    doc = {**RAG_PAPER, "blocks": [{**RAG_PAPER["blocks"][0], "text": "Retrieval augmented generation."}]}
    decision = classifier.classify(doc)
    assert decision.decision_status == "needs_review"
    with pytest.raises(ValueError, match="existing block"):
        resolve_review(doc, decision, in_scope=True, reason="Evidence", source_block_ids=["missing"])
    result = resolve_review(doc, decision, in_scope=True, reason="Read full PDF", source_block_ids=["p1_x1"])
    assert result.in_scope and "manual_review" in result.matched_criteria
    with pytest.raises(ValueError, match="Only a needs_review"):
        resolve_review(doc, result, in_scope=False, reason="Other", source_block_ids=["p1_x1"])


@pytest.mark.parametrize("failure", ["invalid_json", "schema_validation", "billing_required", "authorization"])
def test_middle_rag_part_failure_and_resume(tmp_path, monkeypatch, failure):
    extractor = Extractor("rag", cache_dir=tmp_path / "cache")
    spec, response, prompt = extractor.stages[-1]
    blocks = [{"block_id": f"p1_x{i}", "page": 1, "kind": "text", "text_pdf": f"Recall is {i}%"}
              for i in range(1, 4)]
    parsed = {**RAG_PAPER, "blocks": blocks}
    document = _Document(parsed)
    monkeypatch.setattr(extractor, "_part_requests", lambda *args: ([[b] for b in blocks], []))
    requests = []
    failing = True

    def transport(_model, messages, _schema, _options):
        source = json.loads(messages[-1]["content"])["blocks"][0]["block_id"]
        requests.append(source)
        value = source[-1]
        if failing and value == "2":
            if failure == "invalid_json":
                return '{"Result":['
            if failure == "schema_validation":
                return '{"Result":[{"metric_value":"wrong type"}]}'
            raise LLMError(failure, "Gateway rejected the request", status=402 if failure == "billing_required" else 401)
        return json.dumps({"Result": [{"metric_name": "Recall", "raw_value": value, "result_origin": "primary",
                                      "provenance": {"source_block_ids": [source], "source_page": 1}}]})

    llm = LLMClient("mock", transport)

    def extract():
        result = ExtractionResult("rag", "D999", "completed", links_valid=True)
        extractor._extract_parts(parsed, document, spec, response, prompt, {"prior": {}}, result, llm, None, 3)
        return result

    partial = extract()
    stopped = failure in {"billing_required", "authorization"}
    assert requests == ["p1_x1", "p1_x2"] + ([] if stopped else ["p1_x3"])
    assert partial.parts[1]["error"] == failure and partial.parts[1]["source_ids"] == ["p1_x2"]
    assert partial.incomplete and "p1_x2" in partial.unprocessed_blocks["results"]
    pdf = tmp_path / "D999.pdf"
    pdf.touch()
    article = Article("rag", pdf)
    stages = Stages("fixture", lambda item: Document(item, (), ()), lambda _doc: Decision(True),
                    lambda *_: Extraction(Review(()), partial.processing(["results"])), None, None, None)
    with Store(tmp_path / "db.sqlite") as store:
        outcome = process_article(article, stages, store)
        assert outcome.incomplete and outcome.stage == "extract"
        with pytest.raises(ValueError, match="Missing or failed"):
            export_csv(store, "rag", tmp_path, [pdf], tmp_path / "csv")

    requests.clear()
    failing = False
    resumed = extract()
    assert requests == ["p1_x2"] + (["p1_x3"] if stopped else [])
    assert not resumed.incomplete and len(resumed.records["Result"]) == 3


@pytest.mark.parametrize("budget, expected", [(1, "failed"), (2, "completed")])
def test_gateway_retry_is_counted_against_the_part_budget(budget, expected):
    extractor = Extractor("rag")
    _, model, _ = extractor.stages[-1]
    calls = []

    def transport(*_):
        calls.append(True)
        if len(calls) == 1:
            raise LLMError("service_unavailable", "Gateway error", status=504)
        return '{"Result":[]}'

    entry = {"requests": 0}
    result, halted = extractor._request_part(None, entry, LLMClient("mock", transport), model,
                                             None, "prompt", {}, {}, budget)
    assert len(calls) == entry["requests"] == budget
    assert entry["status"] == expected and not halted
    assert (result is not None) == (budget == 2)
    assert entry["attempts"][0]["http_status"] == 504


def test_solar_cigs_device_report_and_stack():
    blocks = [
        {"kind": "text", "section": "Abstract", "text": "CIGS thin film solar cells."},
        {"kind": "text", "section": "Experimental details",
         "text": "Before deposition of the cadmium sulfide (CdS) buffer layer, the CIGS thin films were rinsed."},
        {"kind": "text", "section": "Experimental details",
         "text": "Solar cells were completed by deposition of an intrinsic ZnO layer."},
    ]
    doc = {"publication_id": "other-id", "blocks": [{**b, "block_id": f"p1_x{i}", "page": 1}
                                                   for i, b in enumerate(blocks)]}
    classifier = load_filter("solar")
    assert classifier.classify(doc).in_scope is True
    doc["blocks"][1]["page"] = 2
    assert classifier.classify(doc).in_scope is None


def test_visual_only_remains_internal_and_loadable():
    assert Provenance(grounding_status="visual_only").grounding_status == "visual_only"
    schema = Provenance.model_json_schema()["properties"]["grounding_status"]
    assert schema["anyOf"] == [{"enum": ["verified", "needs_review"], "type": "string"}, {"type": "null"}]


def test_rag_only_consolidates_unambiguous_table_wide_copies():
    table = {"block_id": "table", "kind": "table", "page": 1, "cells": [
        {"cell_id": f"r{row}c{col}", "row": row, "col": col, "text_pdf": value}
        for row, line in enumerate([["#", "Label", "# Docs.", "Percent"], ["3", "Topic A", "12", "3.2"]])
        for col, value in enumerate(line)
    ]}
    document = _Document({**RAG_PAPER, "blocks": [table]})
    models = DomainModels("rag")

    def observation(identifier, variant="Topic A", sources=("table",), **extra):
        return models.validate_record("Result", dict(
            publication_id="D999", result_id=identifier, result_origin="primary", metric_name="Document count",
            metric_variant=variant, raw_value="12", raw_unit="documents", provenance={"source_block_ids": list(sources)},
            **extra,
        ))

    literal = observation("cell", "Topic A (cluster 3)", ("r1c2",))
    copy = observation("copy", sources=("table", "r0c2"))
    other_scope = observation("different-dataset", dataset_id="DS2")
    wrong_cluster = observation("wrong-cluster", "Topic A (cluster 2)", ("r1c2",))
    explicit_mention = observation("repeat", duplicate_of="copy")

    assert without_topic_table_copies([literal, copy, other_scope], document) == (
        [literal, other_scope], {"copy": "cell"},
    )
    for rows in ([wrong_cluster, copy], [literal, copy, explicit_mention],
                 [literal, observation("also-cell", "Topic A", ("r1c2",)), copy]):
        assert without_topic_table_copies(rows, document) == (rows, {})

    def transport(_model, _messages, schema, _options):
        candidates = {entity: [] for entity in schema["properties"]}
        if "Publication" in candidates:
            candidates["Publication"] = [{"provenance": {"source_block_ids": ["p1_x1"]}}]
        if "Result" in candidates:
            candidates["Result"] = [row.model_dump(exclude_unset=True) for row in (literal, copy)]
        return json.dumps(candidates)

    parsed = {**RAG_PAPER, "blocks": [*RAG_PAPER["blocks"], table]}
    result = Extractor("rag").extract(parsed, load_filter("rag").classify(parsed), LLMClient("mock", transport))
    assert [row.result_id for row in result.records["Result"]] == ["cell"]
    assert any(note.code == "table_copy" and note.record_id == "copy" for note in result.refinements)
    assert not result.incomplete


def test_rag_result_cleanup_keeps_equal_numbers_in_distinct_contexts():
    source = {"block_id": "prose", "kind": "text", "page": 1, "text_pdf": "Top-k is 10. We achieved the highest recall."}
    table = {"block_id": "table", "kind": "table", "page": 1, "cells": [
        {"cell_id": "cell", "row": 1, "col": 1, "text_pdf": "80"},
    ]}
    models = DomainModels("rag")

    def row(key, name="Recall", cell="cell", **changes):
        candidate = dict(publication_id="D999", result_id=key, metric_name=name, raw_value="80", raw_unit="%",
                         result_origin="primary", metric_k=5, config_id="C1", dataset_id="DS", experiment_id="E",
                         provenance={"source_block_ids": [cell]})
        return models.validate_record("Result", {**candidate, **changes})

    rows = [row("main"), row("copy"), row("config", config_id="C2"), row("cutoff", metric_k=10),
            row("dataset", dataset_id="DS2"), row("top", "top-k", "prose", raw_value="10"),
            row("lr", "learning rate", "prose"), row("split", "train/test split", "prose"),
            row("best", "highest recall", "prose", raw_value="10")]
    kept, removed = refine_results(rows, "rag", _Document({"blocks": [table, source]}))
    assert [r.result_id for r in kept] == ["main", "config", "cutoff", "dataset"]
    assert removed == {"top": "configuration_or_split_setting", "lr": "configuration_or_split_setting",
                       "split": "configuration_or_split_setting", "best": "qualitative_metric_without_printed_value",
                       "copy": "same_cell_and_context"}


def test_rag_result_cleanup_removes_text_copies_and_redirects_duplicate_links():
    parsed = _Document({"blocks": [
        {"block_id": "prose", "kind": "paragraph", "page": 1},
        {"block_id": "other", "kind": "text", "page": 2},
    ]})
    models = DomainModels("rag")

    def row(key, dataset=None, source="prose", **fields):
        return models.validate_record("Result", dict(
            publication_id="D999", result_id=key, metric_name="Recall", raw_value="80", raw_unit="%",
            result_origin="primary", dataset_id=dataset,
            provenance={"source_block_ids": [source], "context": ["held-out questions"]}, **fields,
        ))

    rows = [row("poor"), row("rich", "DS1"), row("exact", "DS1"), row("mention", "DS1", "other", duplicate_of="poor")]
    kept, removed = refine_results(rows, "rag", parsed)
    assert [result.result_id for result in kept] == ["rich", "mention"]
    assert removed == {"poor": "incomplete_copy_same_source", "exact": "same_text_block_and_context"}
    assert kept[1].duplicate_of == "rich"

    distinct = [row("first", "DS1"), row("second", "DS2")]
    assert refine_results(distinct, "rag", parsed) == (distinct, {})
    ambiguous = [row("poor"), *distinct]
    assert refine_results(ambiguous, "rag", parsed) == (ambiguous, {})


def test_oversized_table_keeps_headers_and_original_cell_ids():
    cells = [{"row": i, "col": 0, "cell_id": f"t_r{i}", "text": "words " * 18} for i in range(5)]
    table = {"block_id": "t", "kind": "table", "cells": cells, "captions": [{"block_id": "c"}]}
    parts, missed = Extractor._split_table(table, 420)
    assert len(parts) > 1
    assert not missed
    assert all(part["cells"][0] == cells[0] and part["captions"] == table["captions"] for part in parts)
    assert {cell["cell_id"] for part in parts for cell in part["cells"]} == {cell["cell_id"] for cell in cells}


def test_rag_score_uses_split_cutoff_and_configuration_instead_of_value():
    def archive(prefix, split, value, cutoff):
        pub = {"publication_id": "D1"}
        return {
            "Dataset": [{**pub, "dataset_id": prefix + "ds", "dataset_name": "Benchmark", "data_split": split}],
            "Configuration": [{**pub, "config_id": prefix + "config", "rag_variant": "Hybrid"}],
            "Result": [{**pub, "result_id": prefix + "res", "dataset_id": prefix + "ds",
                        "config_id": prefix + "config", "metric_name": "Recall",
                        "metric_k": cutoff, "raw_value": value, "raw_unit": "%", "result_origin": "primary"}],
        }

    gold = archive("g", "test", "80", 5)
    prediction = archive("p", "test", "75", 5)
    scored = score_rag(prediction, gold)
    assert scored["matched_records"][0]["numeric"] is False
    assert scored["metrics"]["entities"]["Dataset"]["aligned"] == 1
    assert scored["metrics"]["entities"]["Configuration"]["aligned"] == 1
    assert not score_rag(archive("p", "validation", "80", 5), gold)["matched_records"]
    assert not score_rag(archive("p", "test", "80", 10), gold)["matched_records"]
    schema = DomainModels("rag").schema
    assert schema.entities["Result"].fields["config_id"].reference.entity == "Configuration"


def test_rag_topic_score_uses_printed_row_and_column_with_a_unique_caption():
    prediction = {"Result": [{"publication_id": "D1", "result_id": "pred", "metric_name": "Document count",
                              "metric_value": 12, "metric_unit": "documents", "result_origin": "primary",
                              "provenance": {"source_block_ids": ["physical-cell"]}}]}
    gold = {"Result": [{"publication_id": "D1", "result_id": "gold", "metric_name": "Documents in topiccluster",
                        "metric_variant": "cluster0: Topic A", "metric_value": 10, "metric_unit": "documents",
                        "result_origin": "primary", "source_page": 5, "source_table": "Table I"}]}
    cells = [{"cell_id": "physical-cell" if (row, col) == (1, 2) else f"r{row}c{col}",
              "row": row, "col": col, "text": value}
             for row, entries in enumerate([["#", "Label", "# Docs."], ["0", "Topic A", "12"]])
             for col, value in enumerate(entries)]
    caption = {"kind": "caption", "page": 5, "label": "Table I", "bbox": [40, 30, 60, 40]}
    table = {"kind": "table", "page": 5, "bbox": [0, 50, 100, 200], "cells": cells}
    document = {"publication_id": "D1", "blocks": [caption, table]}
    assert score_rag(prediction, gold, documents=[document])["matched_records"][0]["numeric"] is False
    document["blocks"].append(dict(caption, label="Table II"))
    assert not score_rag(prediction, gold, documents=[document])["matched_records"]
