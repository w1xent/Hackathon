import json
import unittest

from pydantic import ConfigDict, Field, create_model

from core.llm import LLMError, create_client
from core.models import DomainModels


TEXT = (
    "The champion solar cell achieved a power conversion efficiency of 22.4%, "
    "while the mean efficiency was 21.1%."
)
INSTRUCTIONS = (
    "Extract two PCE results for publication SYNTHETIC with distinct result IDs. "
    "Use champion and mean aggregations, copy the user text to source_fragment, "
    "write raw_value as a string and raw_unit as %. Leave device_id null or absent."
)


def fixture():
    return {"results": [
        {
            "publication_id": "SYNTHETIC", "result_id": result_id,
            "metric_name": "PCE", "aggregation": aggregation, "raw_value": value,
            "raw_unit": "%", "source_fragment": TEXT,
        }
        for result_id, aggregation, value in (("R1", "champion", "22.4"), ("R2", "mean", "21.1"))
    ]}


class LLMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solar = DomainModels("solar")
        cls.result = cls.solar.models["Result"]
        cls.batch = create_model(
            "SolarSmokeResults", __config__=ConfigDict(extra="forbid"),
            results=(list[cls.result], Field(min_length=2, max_length=2)),
        )

    def generate(self, client, *, model=None, schema=None, options=None):
        return client.generate(
            system_prompt=INSTRUCTIONS, user_prompt=TEXT,
            response_model=model or self.batch, json_schema=schema, options=options,
        )

    def assert_results(self, batch):
        rows = {row.aggregation: row for row in batch.results}
        self.assertEqual(set(rows), {"champion", "mean"})
        self.assertEqual(len({row.result_id for row in rows.values()}), 2)
        for aggregation, value in (("champion", "22.4"), ("mean", "21.1")):
            row = rows[aggregation]
            self.assertEqual((row.metric_name, row.raw_value, row.raw_unit), ("PCE", value, "%"))
            self.assertEqual(row.source_fragment, TEXT)
            self.assertIsNone(row.device_id)

    def test_mock_and_domain_schema(self):
        client = create_client(mock_response=fixture())
        self.assertEqual(client.model, "mock")
        self.assert_results(self.generate(client))
        result = self.generate(
            create_client(mock_response=fixture()["results"][0]),
            model=self.result, schema=self.solar.json_schema("Result"),
        )
        self.assertEqual(result.result_id, "R1")
        with self.assertRaisesRegex(LLMError, "must match"):
            self.generate(client, schema={"type": "object"})

    def test_invalid_json_and_missing_final_answer(self):
        for content, code in (
            ("", "empty_response"), (None, "empty_response"),
            ('{"bad":', "invalid_json"), ('{"a": 1, "a": 2}', "invalid_json"),
            ('{"bad": NaN}', "invalid_json"), ("{}\n{}", "invalid_json"),
            ("<think>{}</think>", "reasoning_only"), ("<think>{}", "reasoning_only"),
        ):
            with self.subTest(content=content), self.assertRaises(LLMError) as error:
                self.generate(create_client(mock_response=content))
            self.assertEqual(error.exception.code, code)
        content = "<think>private reasoning</think>" + json.dumps(fixture())
        self.assert_results(self.generate(create_client(mock_response=content)))
        for prefix in ("", "<final>"):
            content = prefix + json.dumps(fixture()) + "</final>"
            self.assert_results(self.generate(create_client(mock_response=content)))
        for content in ('{"bad":</final>', "<final>{}{}</final>", "{}<extra></extra></final>"):
            with self.subTest(content=content), self.assertRaisesRegex(LLMError, "valid JSON"):
                self.generate(create_client(mock_response=content))

    def test_strict_schema_and_unextractable_value(self):
        valid = fixture()["results"][0]
        for payload, issue in (
            ({**valid, "raw_value": 22.4}, "string_type"),
            ({**valid, "aggregation": "average"}, "literal_error"),
            ({**valid, "unexpected": True}, "extra_forbidden"),
            ({"publication_id": "SYNTHETIC"}, "missing"),
        ):
            with self.subTest(issue=issue), self.assertRaisesRegex(LLMError, issue):
                self.generate(create_client(mock_response=payload), model=self.result)
        row = self.generate(create_client(mock_response={
            "publication_id": "SYNTHETIC", "result_id": "R1",
            "raw_value": None, "extraction_status": "present_not_extractable",
        }), model=self.result)
        self.assertIsNone(row.raw_value)
        self.assertIn("raw_value", row.model_fields_set)

    def test_mock_can_simulate_failure(self):
        with self.assertRaises(LLMError) as error:
            self.generate(create_client(mock_error=LLMError("timeout", "Simulated timeout")))
        self.assertEqual(error.exception.code, "timeout")

    def test_unknown_provider(self):
        with self.assertRaises(LLMError) as error:
            create_client("unknown")
        self.assertEqual(error.exception.code, "unknown_provider")
