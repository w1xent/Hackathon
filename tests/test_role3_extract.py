import json
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from core.extract import Extractor, LocalResponse
from core.filter import FilterResult
from core.llm import GenerationOptions, LLMClient, LLMError, create_client
from core.models import SchemaError


PASS_NAMES = ("publication_materials", "devices_layers", "measurements", "results")
TITLE = "Thin-film perovskite solar cells"
FAB = "We fabricated planar n-i-p devices on FTO."
METHOD = "Current density J-V scans were measured in reverse."
MEAN = "Mean PCE reached 21.1%."
DEV = Path("data/parsed/solar/dev")


def document():
    return {
        "domain": "solar", "publication_id": "DUMMY", "parser_version": "fixture-1", "sha256": "synthetic",
        "blocks": [
            {"block_id": "p1_h1", "kind": "title", "page": 1, "text": TITLE, "text_pdf": TITLE},
            {"block_id": "p2_h1", "kind": "section_header", "page": 2, "text": "Experimental methods"},
            {"block_id": "p2_x1", "kind": "text", "page": 2, "text_pdf": FAB},
            {"block_id": "p2_x2", "kind": "text", "page": 2, "text_pdf": METHOD},
            {"block_id": "p3_h1", "kind": "section_header", "page": 3, "text": "Results"},
            {"block_id": "p3_c1", "kind": "caption", "page": 3, "text": "Table 1. PCE",
             "text_pdf": "Table 1. PCE",
             "caption_of": "p3_t1"},
            {"block_id": "p3_t1", "kind": "table", "page": 3, "label": "Table 1",
             "caption_ids": ["p3_c1"], "markdown": "| PCE | % |\n| --- | --- |\n| champion | 22.4 |",
             "cells": [
                 {"cell_id": "p3_t1_r0c1", "row": 0, "col": 1, "header": True, "text_pdf": "%"},
                 {"cell_id": "p3_t1_r1c0", "row": 1, "col": 0, "row_header": True, "text_pdf": "champion"},
                 {"cell_id": "p3_t1_r1c1", "row": 1, "col": 1, "text_pdf": "22.4"},
             ]},
            {"block_id": "p3_x1", "kind": "text", "page": 3, "text_pdf": MEAN},
            {"block_id": "p3_x2", "kind": "text", "page": 3, "text_pdf": "The reference reported a PCE of 19%."},
            {"block_id": "p3_x3", "kind": "text", "page": 3, "text_pdf": "Champion PCE was 22.4%."},
            {"block_id": "p3_x4", "kind": "text", "page": 3, "text_pdf": "Stability is shown in Supplementary Figure 2."},
        ],
    }


def decision(publication_id="DUMMY"):
    return FilterResult(
        domain="solar", publication_id=publication_id, in_scope=True, decision_status="included",
        reason="Fixture", matched_criteria=["confirmed"], source_block_ids=["p1_h1"],
    )


def proof(source):
    return {"source_block_ids": [source]}


def answers():
    return {
        PASS_NAMES[0]: {
            "Publication": [{"title": TITLE, "provenance": proof("p1_h1")}],
            "Material": [{"material_id": "M1", "material_class": "perovskite",
                          "provenance": proof("p1_h1")}],
        },
        PASS_NAMES[1]: {
            "Device": [{"device_id": "DV1", "absorber_material_id": "M1", "device_role": "target",
                        "provenance": proof("p2_x1")}],
            "Layer": [{"device_id": "DV1", "layer_function": "absorber",
                       "provenance": proof("p2_x1")}],
        },
        PASS_NAMES[2]: {"Measurement": [
            {"measurement_id": "MS1", "device_id": ["DV1"], "scan_direction": "reverse",
             "provenance": proof("p2_x2")}
        ]},
        PASS_NAMES[3]: {
            "Result": [
                {"result_id": "R1", "device_id": "DV1", "measurement_id": "MS1",
                 "metric_name": "PCE", "aggregation": "champion", "result_origin": "primary",
                 "raw_value": "22.4", "raw_unit": "%", "source_table": "Table 1",
                 "provenance": {**proof("p3_t1_r1c1"), "context": ["champion", "PCE"]}},
                {"result_id": "R2", "aggregation": "mean", "result_origin": "primary",
                 "metric_name": "PCE", "raw_value": "21.1", "provenance": proof("p3_x1")},
                {"result_id": "R3", "metric_name": "PCE", "duplicate_of": "R1",
                 "raw_value": "22.4", "provenance": proof("p3_x3")},
                {"result_id": "R4", "result_origin": "cited", "metric_name": "PCE",
                 "raw_value": "19", "provenance": proof("p3_x2")},
                {"result_id": "R5", "metric_name": "T80", "raw_value": None, "source_figure": None,
                 "provenance": proof("p3_x4")},
            ],
        },
    }


def mock_client(fixtures, calls):
    def transport(_model, messages, schema, _options):
        stage = schema["title"].removeprefix("Pass_")
        calls.append((stage, json.loads(messages[1]["content"]), messages[0]["content"]))
        response = fixtures[stage]
        if isinstance(response, LLMError):
            raise response
        return response if isinstance(response, str) else json.dumps(response)

    return LLMClient("test-mock", transport)


class ExtractTests(unittest.TestCase):
    def test_four_passes_links_stable_ids_and_table_context(self):
        calls = []
        extractor = Extractor("solar")
        client = mock_client(answers(), calls)
        result = extractor.extract(document(), decision(), client)
        self.assertEqual(result.status, "completed", result.diagnostics)
        self.assertEqual(tuple(x[0] for x in calls), PASS_NAMES)
        self.assertIn("# Measurement conditions", calls[2][2])
        self.assertIn("# Experimental results", calls[3][2])
        context = calls[3][1]
        self.assertEqual(context["prior"]["Measurement"][0]["measurement_id"], "MS1")
        table = next(block for block in context["blocks"] if block["block_id"] == "p3_t1")
        self.assertEqual(table["captions"][0]["block_id"], "p3_c1")
        self.assertTrue(table["cells"][0]["header"])
        self.assertTrue(table["cells"][1]["row_header"])
        self.assertTrue(result.links_valid)
        self.assertEqual(result.records["Publication"][0].publication_id, "DUMMY")
        layer = result.records["Layer"][0]
        repeated = extractor.extract(document(), decision(), mock_client(answers(), []))
        self.assertEqual(layer.layer_id, repeated.records["Layer"][0].layer_id)
        self.assertEqual(layer.device_id, "DV1")
        champion, mean, duplicate, cited, unknown = result.records["Result"]
        self.assertEqual((champion.aggregation, mean.aggregation), ("champion", "mean"))
        self.assertEqual((champion.result_origin, cited.result_origin), ("primary", "cited"))
        self.assertEqual(duplicate.duplicate_of, "R1")
        self.assertIsNone(cited.device_id)
        self.assertIsNone(cited.measurement_id)
        self.assertIsNone(unknown.raw_value)
        self.assertEqual(unknown.provenance.missing_reason, "not_reported")
        self.assertEqual(champion.provenance.source_block_ids, ["p3_t1_r1c1"])
        self.assertIsNone(champion.provenance.source_fragment)
        self.assertEqual(champion.provenance.source_page, 3)
        self.assertEqual(champion.provenance.context, ["champion", "PCE"])

    def test_unknown_block_is_retained_and_cited_links_removed(self):
        fixture = answers()
        fixture[PASS_NAMES[3]]["Result"][3].update(
            device_id="DV1", measurement_id="MS1", provenance=proof("p99_x99")
        )
        result = Extractor("solar").extract(document(), decision(), mock_client(fixture, []))
        cited = result.records["Result"][3]
        self.assertIsNone(cited.device_id)
        self.assertIsNone(cited.measurement_id)
        self.assertEqual(cited.provenance.source_block_ids, ["p99_x99"])
        self.assertEqual(cited.provenance.grounding_status, "needs_review")
        self.assertEqual({d.code for d in result.diagnostics}, {"unknown_block_id", "forbidden_link"})

    def test_invalid_json_partial_failure_cache_and_retry(self):
        fixture = answers()
        fixture[PASS_NAMES[3]] = '{"Result":'
        calls = []
        with TemporaryDirectory() as folder:
            extractor = Extractor("solar", cache_dir=Path(folder))
            first = extractor.extract(document(), decision(), mock_client(fixture, calls))
            self.assertEqual(first.status, "partial")
            self.assertEqual(first.diagnostics[-1].code, "invalid_json")
            self.assertEqual(first.records["Device"][0].device_id, "DV1")
            calls.clear()
            second = extractor.extract(document(), decision(), mock_client(answers(), calls))
            self.assertEqual([entry[0] for entry in calls], ["results"])
            self.assertEqual(second.passes[PASS_NAMES[0]], "cached")
            self.assertEqual(second.status, "completed")
            calls.clear()
            extractor.extract(document(), decision(), mock_client(answers(), calls),
                              retry_passes={"results"})
            self.assertEqual([entry[0] for entry in calls], ["results"])
            calls.clear()
            extractor.extract(document(), decision(), mock_client(answers(), calls),
                              options=GenerationOptions(max_tokens=400))
            self.assertEqual([entry[0] for entry in calls], list(PASS_NAMES))
            self.assertEqual(len([p for p in Path(folder).glob("*.json") if not p.name.endswith(".failure.json")]), 8)
            calls.clear()
            extractor.extract(document(), decision(), mock_client(answers(), calls),
                              pass_options={"results": GenerationOptions(max_tokens=900)})
            self.assertEqual([entry[0] for entry in calls], ["results"])

    def test_billing_failure_stops_paid_passes(self):
        fixture = answers()
        fixture[PASS_NAMES[1]] = LLMError("billing_required", "No balance")
        calls = []
        result = Extractor("solar").extract(document(), decision(), mock_client(fixture, calls))
        self.assertEqual([entry[0] for entry in calls], list(PASS_NAMES[:2]))
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.passes[PASS_NAMES[1]], "failed")

    def test_invalid_measurement_can_be_diagnosed_and_replayed_offline(self):
        bad = answers()
        bad["measurements"]["Measurement"][0]["measurement_type"] = "J–V"
        calls = []
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            extractor = Extractor("solar", cache_dir=directory)
            partial = extractor.extract(document(), decision(), mock_client(bad, calls), stop_on_llm_error=True)
            self.assertEqual([call[0] for call in calls], list(PASS_NAMES[:3]))
            self.assertEqual(partial.passes["measurements"], "failed")
            issue = next(d.issues[0] for d in partial.diagnostics if d.code == "schema_validation")
            self.assertEqual(issue["path"], ["Measurement", 0, "measurement_type"])
            self.assertEqual((issue["received"], issue["record_id"]), ("J–V", "MS1"))
            self.assertIn("'J-V'", issue["expected"])
            rejected = LocalResponse.from_failure(next(directory.glob("*.failure.json")))
            snapshots = {path: path.read_bytes() for path in directory.glob("*.json")}
            calls.clear()
            replay = extractor.extract(document(), decision(), mock_client({}, calls),
                                       local_responses={"measurements": rejected}, stop_on_llm_error=True)
            self.assertEqual(calls, [])
            self.assertEqual(replay.passes["measurements"], "failed")
            fixed_locally = LocalResponse(json.dumps(answers()["measurements"]), rejected.request_key,
                                          rejected.source_block_ids)
            recovered = extractor.extract(document(), decision(), mock_client(answers(), calls),
                                          local_responses={"measurements": fixed_locally})
            self.assertEqual([call[0] for call in calls], ["results"])
            self.assertEqual(recovered.passes["measurements"], "replayed")
            self.assertTrue(recovered.links_valid)
            self.assertEqual(recovered.replayed_requests["measurements"], rejected.request_key)
            self.assertEqual({path: path.read_bytes() for path in snapshots}, snapshots)

    def test_can_stop_on_first_api_error(self):
        fixture = answers()
        fixture[PASS_NAMES[1]] = LLMError("timeout", "Timed out")
        calls = []
        result = Extractor("solar").extract(document(), decision(), mock_client(fixture, calls),
                                            stop_on_llm_error=True)
        self.assertEqual([entry[0] for entry in calls], list(PASS_NAMES[:2]))
        self.assertIn("Material", result.records)
        self.assertEqual(result.passes[PASS_NAMES[1]], "failed")

    def test_budget_omits_whole_blocks(self):
        parsed = document()
        parsed["blocks"].append({
            "block_id": "p3_t2", "kind": "table", "page": 3,
            "markdown": "| PCE | unit |\n" + "| 22.4 | % |\n" * 5000,
        })
        calls = []
        result = Extractor("solar").extract(parsed, decision(), mock_client(answers(), calls), split=False)
        self.assertTrue(result.links_valid)
        self.assertIn("context_limit", [item.code for item in result.diagnostics])
        self.assertNotIn("p3_t2", {b["block_id"] for _, request, _ in calls for b in request["blocks"]})

    def test_final_dangling_link_and_scope(self):
        fixture = answers()
        fixture[PASS_NAMES[3]]["Result"][2]["duplicate_of"] = "unknown"
        extractor = Extractor("solar")
        result = extractor.extract(document(), decision(), mock_client(fixture, []))
        self.assertFalse(result.links_valid)
        self.assertIn("unresolved_link", [d.code for d in result.diagnostics])
        self.assertEqual(result.records["Result"][2].duplicate_of, "unknown")
        skipped = decision().model_copy(update={"decision_status": "needs_review", "in_scope": None})
        self.assertEqual(extractor.extract(document(), skipped, create_client()).status, "skipped")
        with self.assertRaises(ValueError):
            extractor.extract(document(), decision("OTHER"), create_client())

    def test_absent_rag_schema(self):
        if Path("domains/rag/schema.yaml").is_file():
            self.skipTest("This check covers an unavailable RAG schema only")
        with self.assertRaises(SchemaError):
            Extractor("rag")

    @unittest.skipUnless(find_spec("pymupdf"), "PyMuPDF is needed for PDF grounding")
    def test_delegates_pdf_verification_to_role2(self):
        import pymupdf

        with TemporaryDirectory() as folder:
            parsed = document()
            parsed["pdf"] = str(Path(folder) / "synthetic.pdf")
            with pymupdf.open() as pdf:
                for number in (1, 2, 3):
                    page = pdf.new_page()
                    blocks = [block for block in parsed["blocks"]
                              if block["page"] == number and block.get("text_pdf")]
                    for index, block in enumerate(blocks):
                        y = 40 + index * 25
                        page.insert_text((30, y), block["text_pdf"])
                        block["bbox"] = [28, y - 15, 400, y + 5]
                pdf.save(parsed["pdf"])
            fixture = answers()
            fixture[PASS_NAMES[3]]["Result"][1]["source_fragment"] = "original candidate"
            result = Extractor("solar").extract(parsed, decision(), mock_client(fixture, []), verify_pdf=True)
            entry = result.grounding["Result", "R2"]
            grounding = entry["_ground"]
            self.assertEqual(grounding["status"], "verified", grounding)
            self.assertTrue(grounding["rects"])
            self.assertEqual(grounding["fragment_source"], "suggested")
            self.assertIn("21.1", grounding["fragment"])
            self.assertIn("_suggested", entry)
            self.assertIn("PCE", entry["context"])
            self.assertEqual(result.records["Result"][1].source_fragment, "original candidate")
            self.assertEqual(result.records["Result"][1].provenance.grounding_status, "verified")

    @unittest.skipUnless(find_spec("pymupdf"), "PyMuPDF is needed for table grounding")
    def test_context_resolves_repeated_table_value_via_grounder(self):
        import pymupdf

        parsed = document()
        table = next(block for block in parsed["blocks"] if block["block_id"] == "p3_t1")
        table["bbox"] = [25, 55, 220, 145]
        table["cells"] = []
        with TemporaryDirectory() as folder:
            parsed["pdf"] = str(Path(folder) / "repeated.pdf")
            with pymupdf.open() as pdf:
                pdf.new_page()
                pdf.new_page()
                page = pdf.new_page()
                page.insert_text((30, 40), "Table 1. PCE")
                for row, values in enumerate((("Device", "PCE"), ("Target", "22.4"), ("Control", "22.4"))):
                    for col, value in enumerate(values):
                        x, y = 30 + col * 105, 75 + row * 25
                        page.insert_text((x, y), value)
                        table["cells"].append({
                            "cell_id": f"p3_t1_r{row}c{col}", "row": row, "col": col,
                            "row_span": 1, "col_span": 1, "header": row == 0, "row_header": col == 0,
                            "text": value, "text_pdf": value, "bbox": [x - 3, y - 13, x + 65, y + 5],
                        })
                pdf.save(parsed["pdf"])
            fixture = answers()
            fixture[PASS_NAMES[3]]["Result"] = [{
                **fixture[PASS_NAMES[3]]["Result"][0],
                "provenance": {"source_block_ids": ["p3_t1"], "source_page": 3, "context": ["Target", "PCE"]},
            }]
            result = Extractor("solar").extract(parsed, decision(), mock_client(fixture, []), verify_pdf=True)
            entry = result.grounding["Result", "R1"]
            self.assertEqual(entry["_ground"]["region_block_id"], "p3_t1_r1c1", entry)
            self.assertEqual(entry["_ground"]["status"], "verified", entry)
            self.assertEqual(result.records["Result"][0].provenance.source_block_ids, ["p3_t1"])

    @unittest.skipUnless(os.getenv("RUN_SOLAR_EXTRACT_DEV") == "1", "Opt-in cache-based dev check")
    def test_d001_real_parser_json(self):
        self.check_real_parser_json("D001")

    @unittest.skipUnless(os.getenv("RUN_SOLAR_EXTRACT_DEV") == "1", "Opt-in cache-based dev check")
    def test_d021_real_parser_json(self):
        self.check_real_parser_json("D021")

    def check_real_parser_json(self, pid):
        path = DEV / f"{pid}.json"
        if not path.is_file():
            self.skipTest(f"Parsed Solar JSON file missing: {pid}")
        extractor = Extractor("solar")
        parsed = json.loads(path.read_text(encoding="utf-8"))
        calls = []
        empty = {spec.id: dict.fromkeys(spec.entities, []) for spec in extractor.config.passes}
        extractor.extract(parsed, decision(pid), mock_client(empty, calls))
        self.assertEqual(tuple(x[0] for x in calls), PASS_NAMES)
        known = {block["block_id"] for block in parsed["blocks"]}
        for _, payload, _ in calls:
            self.assertTrue({block["block_id"] for block in payload["blocks"]} <= known)
