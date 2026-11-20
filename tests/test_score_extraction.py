from decimal import Decimal

import pytest

from core.extract import PassSpec, _Document
from eval.score_extraction import metric, number, quantity, score_solar


def archive(prefix="", rows=None):
    devices = [{"publication_id": "paper", "device_id": prefix + name, "device_label": label}
               for name, label in (("a", "0.005 M SrCl2"), ("b", "0.01 M SrCl2"))]
    measurements = [{"publication_id": "paper", "measurement_id": prefix + direction,
                     "device_id": [prefix + "a", prefix + "b"], "measurement_type": "J-V",
                     "scan_direction": direction, "spectrum": "AM1.5G",
                     "light_intensity": 100, "intensity_unit": "mW/cm2"}
                    for direction in ("forward", "reverse")]
    return {"Device": devices, "Measurement": measurements, "Result": rows or []}


def result(result_id, prefix="", **fields):
    return {"publication_id": "paper", "result_id": result_id, "device_id": prefix + "a",
            "measurement_id": prefix + "reverse", "source_page": 3, "source_table": "Table 1",
            "result_origin": "primary", "aggregation": "champion",
            "metric_name": "Voc", "metric_value": "1278", "metric_unit": "mV",
            "extraction_status": "extracted", **fields}


@pytest.mark.parametrize(("name", "expected"), [
    ("J_SC", "jsc"), ("open-circuit voltage", "voc"),
    ("power conversion efficiency", "pce"), ("EQE-integrated photocurrent density", "jsceqe"),
    ("MPP bias voltage", "vmpp"), ("MPP current density", "jmpp"),
])
def test_metric_aliases(name, expected):
    assert metric(name) == expected


@pytest.mark.parametrize(("text", "raw", "expected"), [
    ("1,278", True, "1278"), ("1,278", False, "1.278"), ("0,710", True, "0.710"),
    ("1 278,2", False, "1278.2"), ("1.278,2", False, "1278.2"),
    ("1,278.20", True, "1278.2"), ("1,278e-3", False, ".001278"),
    ("1.2 × 10⁻³", True, ".0012"), ("1.2 × 10^-3", True, ".0012"),
    ("~18%", True, "18"), ("12–14", True, None), (None, False, None),
])
def test_number_formats(text, raw, expected):
    assert number(text, raw=raw) == (None if expected is None else Decimal(expected))


def test_units_and_case():
    assert quantity("1,278", "V") == quantity(1278, "mV")
    assert quantity(15, "mA cm−2") == quantity(150, "A/m²")
    assert quantity(71, "%") == quantity("0.71", "fraction")
    assert quantity(100, "mW cm⁻²") == quantity(1000, "W/m²")
    assert quantity(15, "mA/cm2") != quantity(15, "mW/cm2")
    assert quantity(15, "MV") != quantity(15, "mV")


def test_semantic_pair_independent_of_local_ids_and_number():
    a = result("prediction", "p", metric_name="open-circuit voltage", metric_value="1,278", metric_unit="V")
    b = result("expected")
    pred, gold = archive("p", [a]), archive(rows=[b])
    grounding = [{"entity": "Result", "record_id": "prediction", "_ground": {"status": "verified"}}]
    paired = score_solar(pred, gold, grounding)["matched_records"]
    assert [item["status"] for item in paired] == ["strict_match"]
    a["metric_value"] = "1,255"
    paired = score_solar(pred, gold, grounding)["matched_records"]
    assert len(paired) == 1
    assert paired[0]["numeric"] is False
    assert "quantity" in paired[0]["differences"]


@pytest.mark.parametrize("changed", [
    {"device_id": "pb"}, {"measurement_id": "pforward"},
    {"aggregation": "mean"}, {"result_origin": "cited"},
    {"metric_name": "Jsc_EQE"}, {"source_table": "Table 2"},
])
def test_identical_number_cannot_override_conflicting_identity(changed):
    a = result("prediction", "p", **changed)
    b = result("expected")
    scored = score_solar(archive("p", [a]), archive(rows=[b]))
    assert scored["matched_records"] == []
    assert len(scored["unmatched_gold"]) == 1


def test_competing_results_are_ambiguous_without_a_structural_tiebreaker():
    a = result("a", "p", metric_value=1278)
    b = result("b", "p", metric_value=1279)
    expected = archive(rows=[result("gold")])
    first = score_solar(archive("p", [a, b]), expected)
    second = score_solar(archive("p", [b, a]), expected)
    assert first == second
    assert first["matched_records"] == []
    assert len(first["ambiguous_matches"]) == 2
    assert first["metrics"]["result_detection"]["annotated_identity_recall"] is None


def test_exact_duplicate_same_source_counted_once():
    provenance = {"source_block_ids": ["cell_a"], "source_page": 3}
    a = result("a", "p", provenance=provenance)
    b = result("b", "p", provenance=provenance)
    scored = score_solar(archive("p", [a, b]), archive(rows=[result("gold")]), closed_gold=True)
    assert len(scored["matched_records"]) == 1
    assert scored["metrics"]["confirmed_duplicates"] == 1
    assert scored["unmatched_predictions"][0]["duplicate_of"] == "a"
    assert scored["metrics"]["result_detection"]["precision"] == 0.5
    assert scored["metrics"]["result_detection"]["recall"] == 1
    assert scored["metrics"]["result_detection"]["f1"] == 2 / 3


def test_physical_cell_identifies_variant_and_reports_wrong_device_link():
    parsed = {"publication_id": "paper", "blocks": [{
        "kind": "table", "label": "Table 1", "page": 3,
        "cells": [{"cell_id": "metric", "row": 0, "col": 1, "text": "Voc (mV)"},
                  {"cell_id": "sample", "row": 1, "col": 0, "text": "0.005 M SrCl2"},
                  {"cell_id": "evidence", "row": 1, "col": 1, "text": "1278"}],
    }]}
    a = result("prediction", "p", device_id="pb", measurement_id=None,
               provenance={"source_block_ids": ["evidence"]})
    gold = archive(rows=[result("right"), result("wrong", device_id="b")])
    scored = score_solar(archive("p", [a]), gold, documents=[parsed])
    assert len(scored["matched_records"]) == 1
    pair = scored["matched_records"][0]
    assert pair["gold"]["result_id"] == "right"
    assert pair["status"] == "link_error"
    assert not pair["relations"]["device_id"]
    assert not pair["relations"]["measurement_id"]


def test_measurement_conditions_distinguish_conflict_from_missing():
    a = result("a", "p")
    pred = archive("p", [a])
    gold = archive(rows=[result("gold")])
    pred["Measurement"][1]["light_intensity"] = 150
    assert not score_solar(pred, gold)["matched_records"]
    pred["Measurement"][1]["light_intensity"] = None
    pair = score_solar(pred, gold)["matched_records"][0]
    assert pair["relations"]["measurement_id"]
    assert pair["measurement_conditions_missing"] == ["light_intensity"]


def test_missing_values_are_not_counted_as_correct_numeric_values():
    a = result("a", "p", metric_value=None, metric_unit=None)
    g = result("g", metric_value=None, metric_unit=None, extraction_status="present_not_extractable")
    scored = score_solar(archive("p", [a]), archive(rows=[g]))
    assert scored["metrics"]["numeric_accuracy"]["compared"] == 0
    assert scored["metrics"]["result_detection"]["extractable_gold"] == 0
    assert score_solar(archive(), archive(rows=[g]))["metrics"]["result_detection"]["unmatched_non_extractable_gold"] == 1
    assert score_solar(archive("p", [a]), archive(rows=[result("g")]))["matched_records"][0]["numeric"] is False


def test_priority_context_contains_all_table_rows_and_caption_ids():
    blocks = [{"block_id": "method", "page": 1, "kind": "text",
               "section": "Methods", "text": "absorption properties " * 25},
              {"block_id": "caption", "page": 2, "kind": "caption", "text": "Dopant concentration"},
              {"block_id": "table", "page": 2, "kind": "table",
               "caption_ids": ["caption"], "markdown": "| PCE |",
               "cells": [{"cell_id": f"cell{row}", "row": row, "col": 0, "text": f"Sample {row}"}
                         for row in range(4)]}]
    spec = PassSpec(id="materials", prompt="m.md", entities=["Material"], sections=["methods"],
                    terms=[], kinds=["text", "table"], priority_table_terms=["concentration"])
    context, ids, omitted = _Document({"blocks": blocks}).context(spec, 480)
    assert [block["block_id"] for block in context] == ["table"]
    assert omitted == 1
    assert ids == {"caption", "table", "cell0", "cell1", "cell2", "cell3"}
