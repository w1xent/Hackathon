import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from core.extract import Extractor
from core.llm import LLMClient, LLMError
from tests.test_role3_extract import answers, decision, document


class ResultPartsTest(unittest.TestCase):
    def test_gateway_retry_cap_does_not_stop_later_parts(self):
        parsed = document()
        for index in range(4):
            parsed["blocks"].append({
                "block_id": f"p3_x{index + 10}", "kind": "text", "page": 3,
                "text_pdf": f"PCE {20 + index}. " * 420,
            })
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
            extractor.stages[-1] = (spec.model_copy(update={"part_input_bytes": 14000}), response, prompt)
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
