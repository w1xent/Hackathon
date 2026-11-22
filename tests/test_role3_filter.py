import importlib.util
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pydantic import ValidationError

from core.filter import FilterConfigError, FilterResult, load_filter, resolve_review
from core.models import DomainModels


ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data" / "packs" / "solar" / "dev"
if not DEV.is_dir():
    DEV = ROOT / "Временная папка(не коммитить ее)" / "Кейс5_область1_участникам" / "dev"
EXPECTED = {"D001": True, "D002": True, "D006": False, "D016": False}


def block(block_id, text, **metadata):
    return {"block_id": block_id, "text": text, **metadata}


ABSTRACT = block("p1_x1", "This study concerns thin-film solar cells.", section="Abstract")
METHOD = block("p2_x1", "We fabricated the solar cells.", section="Materials and Methods")
RESULT = block("p3_x1", "The cells have a planar n-i-p configuration.", section="Results")
THEORY = block("p1_x2", "This is a purely theoretical study.", section="Abstract")


class FilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.filter = load_filter("solar")

    def classify(self, *blocks, publication_id="fixture"):
        return self.filter.classify({"publication_id": publication_id, "blocks": list(blocks)})

    def test_config_and_unknown_domain(self):
        self.assertEqual(self.classify().domain, "solar")
        for name in ("unknown", "../solar"):
            with self.subTest(name=name), self.assertRaises(FilterConfigError):
                load_filter(name)

    def test_invalid_yaml_and_config(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "solar"
            folder.mkdir()
            for content in ("criteria: [", "!!python/object:example {}", "domain: solar"):
                (folder / "filter.yaml").write_text(content, encoding="utf-8")
                with self.subTest(content=content), self.assertRaises(FilterConfigError):
                    load_filter("solar", domains_dir=Path(tmp))

    def test_inclusion_and_evidence(self):
        result = self.classify(ABSTRACT, METHOD, RESULT)
        self.assertIs(result.in_scope, True)
        self.assertEqual(result.decision_status, "included")
        self.assertEqual(result.source_block_ids, ["p1_x1", "p2_x1", "p3_x1"])
        self.assertEqual(
            result.matched_criteria, ["thin_film_photovoltaics", "fabricated_device", "single_junction"]
        )

    def test_exclusion_is_supported_by_content(self):
        result = self.classify(ABSTRACT, THEORY)
        self.assertIs(result.in_scope, False)
        self.assertEqual(result.decision_status, "excluded")
        self.assertIn("calculation_only", result.matched_criteria)
        self.assertIn("p1_x2", result.source_block_ids)

    def test_uncertainty_empty_text_and_missing_signs(self):
        for blocks in ([], [block("p1_x1", "  ")], [ABSTRACT, RESULT], [ABSTRACT, METHOD]):
            with self.subTest(blocks=blocks):
                result = self.classify(*blocks)
                self.assertIsNone(result.in_scope)
                self.assertEqual(result.decision_status, "needs_review")
        self.assertEqual(self.classify(block("p1_x1", "  ")).source_block_ids, [])
        self.assertIsNone(self.classify(ABSTRACT, block("p1_x2", "We simulated solar cells.")).in_scope)

    def test_simulation_and_experiment_conflict_even_without_architecture(self):
        result = self.classify(ABSTRACT, METHOD, THEORY)
        self.assertIsNone(result.in_scope)
        self.assertIn("противоречивые", result.reason)
        self.assertIn(METHOD["block_id"], result.source_block_ids)
        self.assertIn(THEORY["block_id"], result.source_block_ids)

    def test_missing_section_labels_do_not_decide_scope(self):
        content = "The authors report thin-film solar cells. We fabricated the solar cells."
        for section in ("Methods", "Abstract", None):
            with self.subTest(section=section):
                self.assertTrue(self.classify(block("p1_x1", content, section=section), RESULT).in_scope)

    def test_headings_priority_and_bibliography(self):
        result = self.classify(
            block("p1_x5", METHOD["text"]),
            block("p2_h1", "2. Materials and Methods", kind="heading"),
            block("p2_x2", "", text_pdf=METHOD["text"], page=2),
            ABSTRACT,
            RESULT,
            block("p4_h1", "REFERENCES"),
            block("p4_x1", THEORY["text"]),
        )
        self.assertTrue(result.in_scope)
        self.assertEqual(result.source_block_ids, ["p1_x1", "p2_x2", "p3_x1"])

    def test_missing_and_ambiguous_block_ids_cannot_confirm(self):
        for unsupported in (
            [{"text": METHOD["text"]}],
            [block("", METHOD["text"])],
            [METHOD, block(METHOD["block_id"], "Another block with the same ID.")],
        ):
            with self.subTest(unsupported=unsupported):
                result = self.classify(ABSTRACT, RESULT, *unsupported)
                self.assertIsNone(result.in_scope)
                self.assertNotIn(METHOD["block_id"], result.source_block_ids)

    def test_repeat_and_publication_id_independence(self):
        first = self.classify(ABSTRACT, METHOD, RESULT, publication_id="D006")
        self.assertEqual(first, self.classify(ABSTRACT, METHOD, RESULT, publication_id="D006"))
        renamed = self.classify(ABSTRACT, METHOD, RESULT, publication_id="renamed")
        self.assertEqual(first.model_dump(exclude={"publication_id"}),
                         renamed.model_dump(exclude={"publication_id"}))

    def test_pydantic_and_publication_schema(self):
        result = self.classify(ABSTRACT, THEORY)
        self.assertEqual(FilterResult.model_validate_json(result.model_dump_json()), result)
        with self.assertRaises(ValidationError):
            FilterResult.model_validate({**result.model_dump(), "in_scope": None})
        publication = DomainModels("solar").validate_record("Publication", {
            "publication_id": result.publication_id,
            "in_scope": result.in_scope,
            "exclusion_reason": result.reason,
        })
        self.assertIs(publication.in_scope, False)


class SolarDevPDFTests(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("pypdf") and all((DEV / f"{pid}.pdf").is_file() for pid in EXPECTED),
        "Local Solar dev PDFs and optional pypdf are needed for the text-layer check",
    )
    def test_real_pdf_text_layer(self):
        from pypdf import PdfReader

        pdf_log = logging.getLogger("pypdf")
        self.addCleanup(pdf_log.setLevel, pdf_log.level)
        pdf_log.setLevel(logging.ERROR)
        classifier = load_filter("solar")
        for publication_id, expected in EXPECTED.items():
            with self.subTest(publication_id=publication_id):
                reader = PdfReader(DEV / f"{publication_id}.pdf")
                # Test adapter only. Page-sized IDs here do not come from role 2.
                blocks = [
                    block(f"p{page}_x1", content.extract_text(), page=page)
                    for page, content in enumerate(reader.pages, 1)
                ]
                result = classifier.classify({"publication_id": publication_id, "blocks": blocks})
                self.assertIs(result.in_scope, expected, result.model_dump_json())
                self.assertTrue(result.source_block_ids)

    def test_role2_parsed_documents(self):
        folder = ROOT / "data" / "parsed" / "solar" / "dev"
        if not any((folder / f"{pid}.json").is_file() for pid in EXPECTED):
            self.skipTest("Role 2's Solar dev JSON files are unavailable")
        classifier = load_filter("solar")
        for publication_id, expected in EXPECTED.items():
            with self.subTest(publication_id=publication_id):
                path = folder / f"{publication_id}.json"
                if not path.is_file():
                    self.skipTest(f"Parsed Solar JSON file missing: {publication_id}")
                parsed = json.loads(path.read_text(encoding="utf-8"))
                parsed.setdefault("publication_id", publication_id)
                result = classifier.classify(parsed)
                self.assertIs(result.in_scope, expected, result.model_dump_json())
                self.assertTrue(set(result.source_block_ids) <= {b["block_id"] for b in parsed["blocks"]})


class PresumptionTests(unittest.TestCase):
    """Признаки `presumed` (Solar: fabricated_device, single_junction): classify строгий, presumption — повод
    принять статью через resolve_review (core/adapter.py, VINITI_PRESUME_SCOPE=1)."""

    def setUp(self):
        self.filter = load_filter("solar")

    def doc(self, *blocks):
        return {"publication_id": "D1", "domain": "solar", "blocks": list(blocks)}

    def test_topic_without_presumed_signs_is_presumed_in_scope(self):
        parsed = self.doc({"block_id": "p1_x1", "text": "This study concerns thin-film solar cells.", "section": "Abstract"})
        decision = self.filter.classify(parsed)
        self.assertEqual(decision.decision_status, "needs_review")
        reason = self.filter.presumption(decision)
        self.assertIn("fabricated_device", reason)
        resolved = resolve_review(parsed, decision, in_scope=True, reason=reason,
                                  source_block_ids=list(decision.source_block_ids))
        self.assertTrue(resolved.in_scope)

    def test_no_presumption_without_topic_or_with_negative_sign(self):
        no_topic = self.doc({"block_id": "p2_x1", "text": "We fabricated the solar cells.", "section": "Methods"})
        self.assertIsNone(self.filter.presumption(self.filter.classify(no_topic)))
        tandem = self.doc(
            {"block_id": "p1_x1", "text": "This study concerns thin-film solar cells.", "section": "Abstract"},
            {"block_id": "p2_x1", "text": "We fabricated monolithic tandem solar cells.", "section": "Methods"})
        self.assertIsNone(self.filter.presumption(self.filter.classify(tandem)))
