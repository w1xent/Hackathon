import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pydantic import ValidationError
import yaml

from core.models import DOMAINS_DIR, DomainModels, SchemaError, load_schema


RESULT = {
    "publication_id": "D021",
    "result_id": "R001",
    "device_id": "DV-A1",
    "measurement_id": "MS1",
    "material_id": "M-RFMS",
    "metric_name": "Voc",
    "raw_value": "305",
    "raw_unit": "mV",
    "result_origin": "primary",
    "source_page": 12,
    "source_fragment": "Table 4, строка A1",
    "extraction_status": "extracted",
}


class DomainModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solar = DomainModels("solar")

    def test_solar_models_and_csv_columns(self):
        self.assertEqual(
            set(self.solar.models),
            {"Publication", "Material", "Device", "Layer", "Measurement", "Result", "Issue"},
        )
        columns = self.solar.schema.entities["Publication"].csv_columns()
        self.assertEqual(
            columns, ("publication_id", "title", "year", "DOI", "authors", "in_scope", "exclusion_reason")
        )

    def test_json_schema_and_record_from_json(self):
        schema = self.solar.json_schema("Result")
        self.assertEqual(schema["required"], ["publication_id", "result_id"])
        self.assertIn("Provenance", schema["$defs"])
        self.assertEqual(self.solar.validate_record("Result", json.dumps(RESULT)).raw_value, "305")

    def test_types_and_open_metric(self):
        row = self.solar.validate_record(
            "Result", {**RESULT, "metric_name": "Jmpp", "metric_value": 12.5}
        )
        self.assertEqual(row.metric_value, 12.5)
        for value in ("12.5", True):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                self.solar.validate_record("Result", {**RESULT, "metric_value": value})
        layer = self.solar.validate_record(
            "Layer", {"publication_id": "D021", "layer_id": "L1",
                      "layer_thickness": "63–68", "annealing_temperature": "100 °C"}
        )
        self.assertEqual(layer.layer_thickness, "63–68")

    def test_enum_and_nullability(self):
        row = self.solar.validate_record("Result", {**RESULT, "aggregation": None})
        self.assertIn("aggregation", row.model_fields_set)
        omitted = self.solar.validate_record("Result", RESULT)
        self.assertNotIn("aggregation", omitted.model_dump(exclude_unset=True))
        for field, value in (("result_id", None), ("aggregation", "best"),
                             ("extraction_status", "needs_review")):
            with self.subTest(field=field), self.assertRaises(ValidationError):
                self.solar.validate_record("Result", {**RESULT, field: value})
        with self.assertRaises(ValidationError):
            self.solar.validate_record("Result", {"publication_id": "D021"})

    def test_provenance_is_preserved_separately(self):
        evidence = {
            "source_block_ids": ["p12_t1", "p12_t1_r3c2"],
            "source_fragment": RESULT["source_fragment"],
            "source_page": 12,
            "raw_value": "305",
            "raw_unit": "mV",
            "grounding_status": "needs_review",
            "result_origin": "primary",
            "missing_reason": "not_reported",
        }
        row = self.solar.validate_record("Result", {**RESULT, "provenance": evidence})
        self.assertEqual(row.provenance.model_dump(exclude_unset=True), evidence)
        self.assertEqual(row.extraction_status, "extracted")
        self.assertNotIn("provenance", self.solar.schema.entities["Result"].csv_columns())

    def test_references_and_local_ids(self):
        batch = {
            "Publication": [
                {"publication_id": pub, "in_scope": True} for pub in ("D021", "D022")
            ],
            "Material": [{"publication_id": "D021", "material_id": "M-RFMS"}],
            "Device": [
                {"publication_id": "D021", "device_id": "DV-A1", "absorber_material_id": "M-RFMS"},
                {"publication_id": "D021", "device_id": "DV-A2"},
                {"publication_id": "D022", "device_id": "DV-A1"},
            ],
            "Measurement": [
                {"publication_id": "D021", "measurement_id": "MS1", "device_id": "DV-A1; DV-A2"}
            ],
            "Result": [RESULT, {**RESULT, "result_id": "R002", "duplicate_of": "R001"}],
            "Issue": [{"publication_id": "D021", "issue_id": "I1", "record_ids": ["R001", "R002"]}],
        }
        validated = self.solar.validate_records(batch)
        self.assertEqual(validated["Measurement"][0].device_id, ["DV-A1", "DV-A2"])
        self.assertEqual(validated["Result"][1].duplicate_of, "R001")
        with self.assertRaisesRegex(ValueError, "missing Device ID"):
            self.solar.validate_records({
                **batch, "Layer": [{"publication_id": "D022", "layer_id": "L1", "device_id": "DV-A2"}],
            })
        with self.assertRaisesRegex(ValueError, "missing Result ID"):
            self.solar.validate_records({
                **batch, "Issue": [{"publication_id": "D021", "issue_id": "I1", "record_ids": "R001;R003"}],
            })
        with self.assertRaisesRegex(ValueError, "Duplicate Result ID"):
            self.solar.validate_records({**batch, "Result": [RESULT, RESULT]})
        with self.assertRaisesRegex(ValueError, "missing publication"):
            self.solar.validate_records({"Device": [batch["Device"][0]]})

    def test_optional_and_required_nullable_are_independent(self):
        config = self.solar.schema.model_dump()
        config["domain"] = "fixture"
        fields = config["entities"]["Issue"]["fields"]
        fields["check_name"]["nullable"] = False
        fields["source_fragment"]["required"] = True
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture"
            path.mkdir()
            (path / "schema.yaml").write_text(
                yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
            )
            models = DomainModels("fixture", domains_dir=Path(tmp))
            row = {"publication_id": "D021", "issue_id": "I1", "source_fragment": None}
            models.validate_record("Issue", row)
            self.solar.validate_record("Issue", {**row, "check_name": None})
            with self.assertRaises(ValidationError):
                models.validate_record("Issue", {**row, "check_name": None})
            with self.assertRaises(ValidationError):
                models.validate_record("Issue", {"publication_id": "D021", "issue_id": "I1"})

    def test_bad_yaml_and_invalid_configuration(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "solar"
            path.mkdir()
            for contents in (
                "entities: [", "domain: solar\ndomain: solar",
                "!!python/object:example {}", "domain: solar\nentities: {}",
            ):
                with self.subTest(contents=contents), self.assertRaises(SchemaError):
                    (path / "schema.yaml").write_text(contents, encoding="utf-8")
                    load_schema("solar", domains_dir=Path(tmp))

    def test_unknown_domain(self):
        for name in ("unknown", "../solar"):
            with self.subTest(name=name), self.assertRaises(SchemaError):
                load_schema(name)

    @unittest.skipUnless(
        (DOMAINS_DIR / "rag" / "schema.yaml").is_file(), "Blocked: official RAG schema is not available"
    )
    def test_rag_domain_switch(self):
        rag = DomainModels("rag")
        self.assertEqual(rag.schema.domain, "rag")
        self.assertNotEqual(rag.schema.entities, self.solar.schema.entities)
        self.assertTrue(rag.json_schema(rag.schema.publication_entity))
