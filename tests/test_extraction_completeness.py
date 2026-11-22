import json
from pathlib import Path

import pytest

from core import adapter, bibliography, parse
from core.contracts import Article, Document, Record
from core.export import export_csv
from core.extract import Extractor
from core.extract import _Document
from core.llm import LLMClient, LLMError
from core.models import DomainModels
from core.pipeline import process_article
from core.store import Store
from core.solar_records import table_record_value
from core.result_records import refine_results
from eval.score_extraction import label_key

from .test_role3_extract import answers, decision, document, mock_client


@pytest.mark.parametrize("failure_code", ["output_limit", "invalid_json"])
def test_all_passes_partition_and_resume_after_invalid_response(tmp_path, failure_code):
    parsed = document()
    parsed["blocks"].append({"block_id": "p3_x99", "kind": "text", "page": 3,
                             "section": "Experimental methods and results",
                             "text": "Perovskite solar cell fabrication and J-V measurement showed PCE 22.4%. " * 330})
    extractor = Extractor("solar", cache_dir=tmp_path)
    extractor.stages = [(spec.model_copy(update={"part_input_bytes": 18000}), response, prompt)
                        for spec, response, prompt in extractor.stages]
    calls = []
    truncated = True

    def transport(_, messages, schema, options):
        stage = schema["title"].removeprefix("Pass_")
        payload = json.loads(messages[1]["content"])
        number = payload.get("part", {}).get("number", len([call for call in calls if call[0] == stage]) + 1)
        calls.append((stage, number))
        if truncated and stage == "devices_layers" and number == 2:
            if failure_code == "invalid_json":
                return '{"Device": ['
            error = LLMError("output_limit", "fixture truncation")
            error.raw_response = '{"Device": ['
            raise error
        block = payload["blocks"][0]
        evidence = {"source_page": block["page"], "source_block_ids": [block["block_id"]]}
        prior = payload["prior"]
        ids = {entity: records[0].get(key) for entity, key in (
            ("Material", "material_id"), ("Device", "device_id"), ("Measurement", "measurement_id"),
        ) if (records := prior.get(entity))}
        rows = {
            "publication_materials": {"Publication": [{"title": "Solar", "provenance": evidence}] if number == 1 else [],
                                      "Material": [{"material_id": "M", "provenance": evidence}]},
            "devices_layers": {"Device": [{"device_id": "D", "device_label": f"variant {number}",
                                          "absorber_material_id": ids.get("Material"), "provenance": evidence}],
                               "Layer": [{"layer_id": "L", "device_id": "D", "provenance": evidence}]},
            "measurements": {"Measurement": [{"measurement_id": "MS", "device_id": [ids["Device"]],
                                              "provenance": evidence}] if "Device" in ids else []},
            "results": {"Result": [{"result_id": "R", "device_id": ids.get("Device"),
                                    "measurement_id": ids.get("Measurement"), "provenance": evidence}]},
        }
        return json.dumps(rows[stage])

    llm = LLMClient("offline-fixture", transport)
    identities = {"Material": [{"material_id": "M"}],
                  "Device": [{"device_id": "D", "device_label": "variant 1", "absorber_material_id": "M"}]}
    partial = extractor.extract(parsed, decision(), llm, identity_reference=identities)
    assert partial.status == "partial" and partial.incomplete
    assert "devices_layers" in partial.unprocessed_blocks
    assert "measurements" not in partial.passes
    failed = next(part for part in partial.parts if part["status"] == "failed")
    assert failed["error"] == failure_code
    assert not (tmp_path / f"{failed['key']}.part.json").exists()
    assert partial.records["Layer"][0].device_id == partial.records["Device"][0].device_id
    assert any(json.loads(p.read_bytes())["raw_response"] == '{"Device": ['
               for p in tmp_path.glob("*.failure.json"))
    previously_sent = set(calls)
    truncated = False
    calls.clear()
    full = extractor.extract(parsed, decision(), llm, identity_reference=identities)
    assert not full.incomplete and full.links_valid, full.diagnostics
    assert {part["stage"] for part in full.parts} == {spec.id for spec, _, _ in extractor.stages}
    assert ("devices_layers", 1) in previously_sent
    assert ("devices_layers", 1) not in calls
    assert {"D"}.issubset({row.device_id for row in full.records["Device"]})
    assert len({row.device_id for row in full.records["Device"]}) == len(full.records["Device"])
    calls.clear()
    reopened = extractor.extract(parsed, decision(), llm, max_requests=0, identity_reference=identities)
    assert not calls and not reopened.incomplete


def test_role1_records_partial_as_failed_and_refuses_export(tmp_path, monkeypatch):
    pdf = tmp_path / "DUMMY.pdf"
    pdf.touch()
    parsed = document()
    parsed.update(pdf=str(pdf), status="success",
                  pages=[{"page": i, "width": 600, "height": 800} for i in range(1, 4)])
    for block in parsed["blocks"]:
        block.setdefault("text", block.get("text_pdf", ""))
        if block["block_id"] == "p2_x1":
            block["text"] = "We fabricated thin-film perovskite solar cells in a planar n-i-p architecture."
        for cell in block.get("cells", ()):
            cell.setdefault("text", cell["text_pdf"])
    monkeypatch.setattr(parse, "parse_cached", lambda *a, **k: parsed)
    monkeypatch.setattr(parse, "parser_version", lambda: parsed["parser_version"])
    monkeypatch.setattr(bibliography, "extract", lambda *a: dict.fromkeys(("title", "year", "doi", "authors")))
    calls = []
    stages = adapter.build("solar", tmp_path, cache_dir=tmp_path / "cache", max_requests=0,
                           client=mock_client(answers(), calls))
    with Store(tmp_path / "test.sqlite") as store:
        result = process_article(Article("solar", pdf), stages, store)
        assert result.status == "failed" and result.stage == "extract"
        assert result.incomplete and result.processing["unprocessed_blocks"]
        assert store.attempts("solar", tmp_path)["DUMMY"]["status"] == "failed"
        with pytest.raises(ValueError, match="Missing or failed"):
            export_csv(store, "solar", tmp_path, [pdf], tmp_path / "out")
        assert not (tmp_path / "out").exists()
    assert not calls


def test_fill_factor_column_rejects_pce_and_keeps_literal_scale():
    parsed = document()
    table = next(row for row in parsed["blocks"] if row["kind"] == "table")
    table["cells"][0]["text_pdf"] = "FF (%)"
    table["cells"][2]["text_pdf"] = "42.2"
    fixture = answers()
    row = fixture["results"]["Result"][0]
    row.update(raw_value="42.2", raw_unit=None)
    row["provenance"]["validation"] = {"scale": "percent", "scale_evidence_kind": "header",
                                       "scale_evidence_text": "FF (%)"}
    incorrect = Extractor("solar").extract(parsed, decision(), mock_client(fixture, []))
    assert incorrect.incomplete
    assert any(d.code == "metric_column_mismatch" for d in incorrect.diagnostics)
    assert all(record.result_id != "R1" for record in incorrect.records["Result"])
    row["metric_name"] = "FF"
    fixture["results"]["Result"] = [row]
    corrected = Extractor("solar").extract(parsed, decision(), mock_client(fixture, []))
    assert not corrected.incomplete
    assert corrected.records["Result"][0].provenance.validation.scale == "percent"


def test_rag_validator_receives_linked_protocol_and_evidence():
    rows = (
        Record("datasets", "DS", {"dataset_name": "Corpus", "dataset_version": "2", "data_split": "test"}),
        Record("configurations", "C", {"tokenizer": "cl100k_base"}),
        Record("experiments", "E", {"evaluation_protocol": "retrieval test", "query_set_id": "queries-v2",
                                   "relevance_definition": "reviewer labels", "sample_size": 120}),
        Record("results", "R", {"dataset_id": "DS", "config_id": "C", "experiment_id": "E",
                               "task_id": "T", "metric_name": "Recall@5", "metric_k": 5, "raw_value": "80",
                               "result_origin": "primary", "sample_size": None, "scale": "percent",
                               "scale_evidence_kind": "header", "scale_evidence_text": "Recall (%)"}),
    )
    (result,) = adapter._validation_input(Document(Article("rag", Path("DUMMY.pdf")), (), ()), rows)
    assert result["context"] == {
        "dataset_id": "DS", "dataset_version": "2", "dataset_split": "test", "configuration_id": "C",
        "experiment_id": "E", "task_id": "T", "protocol_id": "retrieval test", "k": 5,
        "tokenizer": "cl100k_base", "query_set_id": "queries-v2",
        "relevance_definition": "reviewer labels", "result_origin": "primary", "sample_size": 120,
    }
    assert result["scale_evidence"] == {"kind": "header", "text": "Recall (%)"}


def test_solar_measurement_registry_keeps_ids_without_layer_payload():
    extractor = Extractor("solar")
    spec = next(spec for spec, _, _ in extractor.stages if spec.id == "measurements")
    devices = [{"device_id": f"device-{i}", "device_label": f"sample-{i}",
                "absorber_material_id": "absorber", "architecture": "planar"} for i in range(58)]
    prior = {"Device": devices, "Layer": [{"layer_id": f"layer-{i}", "note": "x" * 500} for i in range(244)]}
    registry = extractor._request_prior(spec, prior)
    assert set(registry) == {"Device"}
    assert [row["device_id"] for row in registry["Device"]] == [row["device_id"] for row in devices]
    assert all(row["architecture"] == "planar" and "absorber_material_id" not in row
               for row in registry["Device"])


def test_solar_result_projection_retains_compact_measurement_provenance():
    extractor = Extractor("solar")
    spec = next(spec for spec, _, _ in extractor.stages if spec.id == "results")
    evidence = {"source_block_ids": ["figure", "caption", "method"], "source_page": 3, "source_figure": "Figure 2"}
    measurement = extractor.models.validate_record("Measurement", {
        "publication_id": "D", "measurement_id": "M", "device_id": ["S"], "provenance": evidence,
    })
    selected = extractor._request_prior(spec, {"Measurement": [{"measurement_id": "M", "device_id": ["S"]}]},
                                        {"Measurement": [measurement]})
    assert selected["Measurement"][0]["evidence_scope"] == {
        "source_block_ids": ["figure", "caption"], "source_page": 3, "source_figure": "Figure 2",
    }


def test_record_value_requires_physical_match_and_caption_on_continued_table():
    caption = {"block_id": "caption", "kind": "caption", "page": 4, "label": "Table 4",
               "text_pdf": "Table 4. Average and record (between parentheses) device parameters."}
    cell = {"cell_id": "cell", "row": 2, "col": 3, "text_pdf": "48.8 ± 3.5 (42.2)"}
    table = {"block_id": "table", "kind": "table", "page": 5, "text_pdf": "Table 4. Cont. FF (%)",
             "cells": [cell]}
    row = {"result_origin": "primary", "aggregation": "mean", "raw_value": cell["text_pdf"],
           "provenance": {"source_block_ids": ["cell"]}}
    assert table_record_value(row, _Document({"blocks": [caption, table]})) == ("42.2", "cell", "caption")
    assert table_record_value(row, _Document({"blocks": [table]})) is None
    assert table_record_value({**row, "raw_value": "48.8 ± 3.5 (43.2)"},
                              _Document({"blocks": [caption, table]})) is None

    parsed = document()
    parsed["blocks"].extend([caption, table])
    fixture = answers()
    fixture["results"]["Result"] = [{**row, "result_id": "FF", "metric_name": "FF", "raw_unit": "%",
                                     "device_id": "DV1", "measurement_id": "MS1"}]
    extraction = Extractor("solar").extract(parsed, decision(), mock_client(fixture, []))
    values = {row.aggregation: row.raw_value for row in extraction.records["Result"]}
    assert values["champion"] == "42.2"
    assert "mean" in values and not extraction.incomplete


def test_sample_code_matches_the_same_variant_with_a_longer_description():
    assert label_key("B4") == label_key("B4 (RFMS 1100 nm / PED 100 nm)")
    assert label_key("B4 — bilayer") != label_key("B3 (RFMS 1000 nm / PED 200 nm)")
    assert label_key("0.01 M NiCl2") != label_key("0.01 M SrCl2")


def test_solar_prefers_device_cell_to_identical_abstract_result():
    models = DomainModels("solar")
    doc = _Document({"blocks": [
        {"block_id": "abstract", "kind": "text", "page": 1, "section": "Abstract"},
        {"block_id": "table", "kind": "table", "page": 2, "cells": [{"cell_id": "cell", "row": 2, "col": 3}]},
    ]})

    def result(key, metric, value, source, measurement="M"):
        return models.validate_record("Result", {"publication_id": "D", "result_id": key, "metric_name": metric,
            "raw_value": value, "device_id": "D1", "measurement_id": measurement, "result_origin": "primary",
            "aggregation": "champion", "provenance": {"source_block_ids": [source]}})

    rows = [result("A", "PCE", "22.4", "abstract"), result("T", "PCE", "22.40", "cell"),
            result("other", "PCE", "22.4", "cell", "M2"), result("conflict", "PCE", "22.5", "abstract"),
            result("wavelength", "λmax", "388", "cell"), result("orbital", "HOMO", "−5.13", "cell"),
            result("gap", "Eg", "2.94", "cell")]
    kept, dropped = refine_results(rows, "solar", doc)
    assert [r.result_id for r in kept] == ["T", "other", "conflict"]
    assert dropped == {"A": "abstract_or_duplicate_with_table_source", "wavelength": "material_property",
                       "orbital": "material_property", "gap": "material_property"}


def test_solar_prefers_cell_result_with_device_id_and_preserves_conflicting_context():
    models = DomainModels("solar")
    doc = _Document({"blocks": [
        {"block_id": "table", "kind": "table", "page": 2, "cells": [{"cell_id": "cell", "row": 2, "col": 3}]},
    ]})

    def row(key, **changes):
        fields = dict(publication_id="D", result_id=key, metric_name="PCE", raw_value="22.4", raw_unit="%",
                      result_origin="primary", aggregation="champion", measurement_id="M1", time_point=0,
                      provenance={"source_block_ids": ["cell"], "context": ["one sun"]})
        return models.validate_record("Result", {**fields, **changes})

    full = row("full", device_id="D1")
    assert refine_results([row("poor"), full], "solar", doc) == ([full], {"poor": "incomplete_copy_same_source"})
    distinct = [full, row("mean", device_id="D1", aggregation="mean"), row("later", device_id="D1", time_point=2)]
    assert refine_results(distinct, "solar", doc) == (distinct, {})
