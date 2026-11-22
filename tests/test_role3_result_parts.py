import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from core.extract import ExtractionResult, Extractor, _Document
from core.llm import LLMClient, LLMError
from tests.test_role3_extract import answers, decision, document


def test_rag_result_parts_scope_previous_entities_and_resume(tmp_path, monkeypatch):
    extractor = Extractor("rag", cache_dir=tmp_path)
    spec, response, prompt = extractor.stages[-1]
    tables = [{"block_id": f"table-{page}", "page": page, "kind": "table"} for page in (2, 10)]
    parsed = {"blocks": tables}
    document = _Document(parsed)
    monkeypatch.setattr(extractor, "_part_requests", lambda *args: ([[table] for table in tables], []))
    prior = {"Configuration": [
        {"config_id": "C1", "evidence_scope": {"source_page": 2}},
        {"config_id": "C2", "evidence_scope": {"source_page": 9}},
    ]}
    requests = []

    def transport(_model, messages, _schema, _options):
        requests.append(json.loads(messages[-1]["content"]))
        return '{"Result": []}'

    client = LLMClient("mock", transport)

    def extract():
        result = ExtractionResult("rag", "D015", "completed")
        extractor._extract_parts(parsed, document, spec, response, prompt, {"prior": prior}, result, client, None, 2)
        return result.parts

    first = extract()
    assert [[row["config_id"] for row in request["prior"]["Configuration"]] for request in requests] == [["C1"], ["C2"]]
    assert [part["status"] for part in first] == ["completed", "completed"]
    requests.clear()
    resumed = extract()
    assert [part["status"] for part in resumed] == ["cached", "cached"]
    assert [part["key"] for part in resumed] == [part["key"] for part in first]
    assert not requests


def test_scoped_result_prior_keeps_label_and_caption_matches_and_fallbacks():
    blocks = [{"block_id": "table", "page": 2, "captions": [{"block_id": "caption"}],
               "cells": [{"text_pdf": "bAsE (RAG)+ performed like ABROADER."}]}]
    unknown = [{"config_id": f"unknown-{i}"} for i in range(10)]
    longer_label = {"config_id": "C0", "rag_variant": "BROAD", "evidence_scope": {"source_page": 9}}
    by_label = {"config_id": "C1", "rag_variant": "Base (RAG)+", "evidence_scope": {"source_page": 9}}
    by_caption = {"config_id": "C2", "evidence_scope": {"source_page": 9, "source_block_ids": ["caption"]}}
    prior = {"Configuration": [longer_label, *unknown, by_label, by_caption],
             "Experiment": [{"experiment_id": "E1", "evidence_scope": {"source_page": 9}}],
             "Dataset": [{"dataset_id": "DS1", "evidence_scope": {"source_page": 9}}],
             "Task": [{"task_id": "T1", "evidence_scope": {"source_page": 9}}]}
    scoped = Extractor._result_part_prior(prior, blocks, {"table", "caption"})
    assert scoped == {**prior, "Configuration": [*unknown, by_label, by_caption]}

    prior["Configuration"].insert(1, {"config_id": "unknown-extra"})
    scoped = Extractor._result_part_prior(prior, blocks, {"table", "caption"})
    assert scoped["Configuration"] == [by_label, by_caption]


class ResultPartsTest(unittest.TestCase):
    def test_gateway_retry_cap_does_not_stop_later_parts(self):
        parsed = document()
        table = next(block for block in parsed["blocks"] if block["kind"] == "table")
        for row in range(2, 5):
            table["cells"].append({"cell_id": f"p3_t1_r{row}c1", "row": row, "col": 1,
                                   "text_pdf": str(20 + row)})
        fixtures = answers()
        counts = {}

        def transport(_model, messages, schema, _options):
            stage = schema["title"].removeprefix("Pass_")
            if stage != "results":
                return json.dumps(fixtures[stage])
            payload = messages[-1]["content"]
            counts[payload] = counts.get(payload, 0) + 1
            if len(counts) <= 2:
                raise LLMError("service_unavailable", "server error", status=503)
            return '{"Result":[]}'

        with TemporaryDirectory() as folder:
            extractor = Extractor("solar", cache_dir=Path(folder))
            spec, response, prompt = extractor.stages[-1]
            extractor.stages[-1] = (spec.model_copy(update={"table_rows_per_part": 1}), response, prompt)
            result = extractor.extract(parsed, decision(), LLMClient("mock", transport),
                                       max_part_requests=20, max_gateway_retries=1)

        self.assertTrue(result.incomplete)
        self.assertEqual([part["requests"] for part in result.parts[:2]], [2, 1])
        self.assertGreater(len(result.parts), 2)
        self.assertTrue(all(part["status"] == "completed" for part in result.parts[2:]))

    def test_preserves_sources_and_resumes_without_resending(self):
        parsed = document()
        table = next(row for row in parsed["blocks"] if row["kind"] == "table")
        table["text_pdf"] = "PCE 22.4 " * 400
        for index in range(3):
            parsed["blocks"].append({
                "block_id": f"p3_x{10 + index}", "kind": "text", "page": 3,
                "text_pdf": f"PCE {20 + index}. " * 350,
            })
        requests = []
        fail = True
        base = answers()

        def transport(_model, messages, schema, _options):
            stage = schema["title"].removeprefix("Pass_")
            if stage != "results":
                return json.dumps(base[stage])
            payload = json.loads(messages[-1]["content"])
            requests.append(payload)
            if fail and len(requests) in {2, 3}:
                raise LLMError("service_unavailable", "server error", status=503)
            block = payload["blocks"][0]
            first = {"result_id": "R1", "metric_name": "PCE", "raw_value": "22.4", "raw_unit": "%",
                     "device_id": "DV1", "measurement_id": "MS1", "provenance": {
                         "source_block_ids": [block["block_id"]], "source_page": 3}}
            return json.dumps({"Result": [first,
                {"result_id": "R2", "metric_name": "PCE", "raw_value": "22.4", "raw_unit": "%",
                 "device_id": "DV1", "measurement_id": "MS1", "duplicate_of": "R1", "provenance": {
                     "source_block_ids": [block["block_id"]], "source_page": 3, "context": ["second mention"]}},
                {**first, "result_id": "R3"},
            ]})

        with TemporaryDirectory() as folder:
            extractor = Extractor("solar", cache_dir=Path(folder))
            spec, response, prompt = extractor.stages[-1]
            extractor.stages[-1] = (spec.model_copy(update={"part_input_bytes": 14000}), response, prompt)
            client = LLMClient("mock", transport)
            partial = extractor.extract(parsed, decision(), client, max_part_requests=12)
            self.assertEqual(partial.passes["results"], "partial")
            self.assertEqual(partial.parts[1]["http_status"], 503)
            self.assertEqual(partial.parts[1]["requests"], 2)
            self.assertTrue(all(part["status"] == "completed" for part in partial.parts[2:]),
                            [(part["stage"], part["part"], part["status"], part.get("error"))
                             for part in partial.parts])
            self.assertTrue(partial.incomplete)
            saved = partial.records["Result"][0].result_id
            archived = list(Path(folder).glob("*.part.json"))
            self.assertEqual(len(archived), len(partial.parts) - 1)
            first_path = Path(folder) / f"{partial.parts[0]['key']}.part.json"
            self.assertIn("raw_response", json.loads(first_path.read_bytes()))
            self.assertEqual(requests[0]["prior"]["Measurement"][0]["measurement_id"], "MS1")
            sent_table = next(b for call in requests for b in call["blocks"] if b["kind"] == "table")
            self.assertEqual(len(sent_table["cells"]), len(table["cells"]))
            self.assertIn("captions", sent_table)

            fail = False
            requests.clear()
            resumed = extractor.extract(parsed, decision(), client, max_part_requests=12)
            self.assertEqual(resumed.passes["results"], "completed")
            self.assertTrue(resumed.parts[0]["cached"])
            self.assertEqual(len(requests), 1)
            self.assertTrue(all(part["cached"] for index, part in enumerate(resumed.parts) if index != 1))
            self.assertEqual(resumed.records["Result"][0].result_id, saved)
            self.assertEqual(resumed.records["Result"][1].duplicate_of, saved)
            self.assertEqual(len(resumed.records["Result"]), 2 * len(resumed.parts))
            self.assertTrue(resumed.links_valid)
            requests.clear()
            cached = extractor.extract(parsed, decision(), client, max_part_requests=0)
            self.assertFalse(requests)
            self.assertTrue(all(part["cached"] for part in cached.parts))

            invalid = json.loads(first_path.read_bytes())
            invalid["raw_response"] = '{"Result":[{"aggregation":"typical"}]}'
            first_path.write_text(json.dumps(invalid), encoding="utf-8")
            validation = extractor.extract(parsed, decision(), client, max_part_requests=0)
            self.assertEqual(requests, [])
            self.assertEqual(validation.parts[0]["error"], "invalid_cache")
            self.assertEqual(validation.parts[0]["issues"][0]["path"], ["Result", 0, "aggregation"])

            repaired = extractor.extract(parsed, decision(), client, max_part_requests=1)
            self.assertFalse(repaired.incomplete)
            self.assertEqual(len(requests), 1)
            self.assertTrue(first_path.with_suffix(".invalid-cache.json").is_file())

            requests.clear()
            recovered = extractor.extract(parsed, decision(), client, max_part_requests=12, retry_passes={"results"})
            self.assertFalse(recovered.incomplete)
            self.assertEqual(len(requests), len(recovered.parts))
            self.assertTrue(all(part["status"] == "completed" for part in recovered.parts))
