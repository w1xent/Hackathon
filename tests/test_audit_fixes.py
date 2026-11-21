"""Regressions for the independent audit of fix-review-remark (2026-11-21): five reproduced bugs."""
import csv
from copy import deepcopy

import pytest

from cli import main
from core import adapter
from core.contracts import Article
from core.extract import Extractor
from core.normalize import normalize_record
from core.pipeline import process_article
from core.refine import cited_reference, refine
from core.store import Store
from core.validate import validate_records

from .test_core_integration import _stage_fixture_pdf
from .test_role3_extract import PASS_NAMES, answers, decision, document, mock_client, proof

GENERIC = "Devices were fabricated as FTO/TiO2/perovskite/Spiro on glass; perovskite 500 nm by spin coating."
GROUP = "All devices were fabricated as FTO/TiO2/perovskite/Spiro; the perovskite layer (500 nm) was spin coated for all devices."
OTHER = "Device C used a vapour-deposited perovskite of 900 nm."


# --- 1.1 Layers: no transfer without an explicit statement of the article --------------------------------

def layer_document(evidence_text):
    raw = document()
    raw["blocks"][2:2] = [
        {"block_id": "p2_x8", "kind": "text", "page": 2, "text_pdf": evidence_text},
        {"block_id": "p2_x9", "kind": "text", "page": 2, "text_pdf": OTHER},
    ]
    return raw


def layer_answers(evidence="p2_x8"):
    fixture = answers()
    fixture[PASS_NAMES[0]]["Material"] = [
        {"material_id": f"M{i}", "material_class": "perovskite", "material_name_raw": name, "provenance": proof("p1_h1")}
        for i, name in ((1, "MAPbI3"), (2, "FAPbI3"), (3, "CsFAPbI3"))]
    device = dict(device_type="cell", architecture="n-i-p", substrate_type="rigid")
    fixture[PASS_NAMES[1]]["Device"] = [
        {"device_id": f"DV{i}", "absorber_material_id": f"M{i}", **device, "provenance": proof(evidence)}
        for i in (1, 2)] + [{"device_id": "DV3", "absorber_material_id": "M3", **device, "provenance": proof("p2_x9")}]
    stack = [("front_contact", "FTO", None), ("ETL", "TiO2", None), ("absorber", None, "500"), ("HTL", "Spiro", None)]
    fixture[PASS_NAMES[1]]["Layer"] = [
        {"layer_id": f"DV{d}_L{order}", "device_id": f"DV{d}", "layer_order": order, "layer_function": function,
         "layer_material": material or ("MAPbI3" if d == 1 else "FAPbI3"), "layer_thickness": thickness,
         "thickness_unit": "nm" if thickness else None, "deposition_method": "spin coating" if thickness else None,
         "provenance": proof(evidence)}
        for d in (1, 2) for order, (function, material, thickness) in enumerate(stack, 1)]
    fixture[PASS_NAMES[2]]["Measurement"][0]["device_id"] = ["DV1"]
    return fixture


def extract_layers(evidence_text):
    result = Extractor("solar").extract(layer_document(evidence_text), decision(), mock_client(layer_answers(), []))
    layers = {row.layer_id: row for row in result.records["Layer"]}
    return layers, {(d.code, d.record_id) for d in result.refinements}


def test_same_architecture_without_group_statement_gets_no_layers():
    layers, notes = extract_layers(GENERIC)
    assert not any(row.device_id == "DV3" for row in layers.values())
    assert ("shared_stack_unconfirmed", "DV3") in notes


def test_explicit_group_statement_transfers_only_confirmed_layers_through_extractor():
    layers, notes = extract_layers(GROUP)
    copied = sorted((row.layer_order, row.layer_function, row.layer_material) for row in layers.values()
                    if row.device_id == "DV3")
    assert copied == [(1, "front_contact", "FTO"), (2, "ETL", "TiO2"), (3, "absorber", "CsFAPbI3"), (4, "HTL", "Spiro")]
    absorber = layers["DV3_L3"]
    assert absorber.provenance.source_block_ids == ["p2_x8"]  # group evidence, never DV3's own block
    assert "group statement covers this device" in absorber.provenance.context
    assert ("shared_stack_applied", "DV3") in notes


def test_mixed_evidence_layer_is_not_transferred():
    records = {
        "Device": [{"device_id": d, "absorber_material_id": "M", "device_type": "cell", "architecture": "n-i-p",
                    "substrate_type": "rigid"} for d in ("A", "B", "C")],
        "Material": [{"material_id": "M", "material_name_raw": "MAPbI3"}],
        "Layer": [{"layer_id": f"{d}{o}", "device_id": d, "layer_order": o, "layer_function": f,
                   "layer_material": "x", "provenance": {"source_block_ids": ["g", "own"] if f == "absorber" else ["g"]}}
                  for d in ("A", "B") for o, f in ((1, "ETL"), (2, "absorber"))],
    }
    sources = {"g": {"text": GROUP}, "own": {"text": GENERIC}}
    out, notes = refine(["shared_layers"], records, domain="solar", publication_id="P", sources=sources)
    copied = [(row["layer_order"], row["layer_function"]) for row in out["Layer"] if row["device_id"] == "C"]
    assert copied == [(1, "ETL")]
    assert ("shared_layer_unconfirmed", "C") in {(c, r) for c, _, r in notes}


# --- 1.2 Results linked through a measurement are kept; reasons reach SQLite --------------------------

def test_measurement_link_assigns_unique_device_and_keeps_ambiguous():
    records = {
        "Measurement": [{"measurement_id": "MS1", "device_id": ["DV1"]},
                        {"measurement_id": "MS2", "device_id": ["DV1", "DV2"]}],
        "Result": [
            {"result_id": "direct", "device_id": "DV1", "raw_value": "about 20", "result_origin": "primary"},
            {"result_id": "via", "measurement_id": "MS1", "raw_value": "about 21.1", "result_origin": "primary"},
            {"result_id": "two", "measurement_id": "MS2", "raw_value": "about 21.1", "result_origin": "primary"},
            {"result_id": "none", "raw_value": "close to 24", "result_origin": "primary"},
        ],
    }
    out, notes = refine(["unanchored_results"], records, domain="solar", publication_id="P", sources={})
    rows = {row["result_id"]: row for row in out["Result"]}
    assert set(rows) == {"direct", "via", "two", "none"}  # nothing disappears
    assert rows["via"]["device_id"] == "DV1"
    assert rows["two"].get("device_id") is None and "несколькими приборами" in rows["two"]["note"]
    assert rows["none"].get("device_id") is None and "Кандидат без прибора" in rows["none"]["note"]
    codes = {(c, r) for c, _, r in notes}
    assert {("device_from_measurement", "via"), ("ambiguous_device", "two"), ("unanchored_candidate", "none")} <= codes


def test_full_path_keeps_results_and_reasons(tmp_path, monkeypatch):
    raw = document()
    pdf_path = tmp_path / "DUMMY.pdf"
    _stage_fixture_pdf(raw, pdf_path, monkeypatch)
    fixture = answers()
    fixture[PASS_NAMES[3]]["Result"][-1]["extraction_status"] = "present_not_extractable"
    fixture[PASS_NAMES[3]]["Result"].extend([
        {"result_id": "R6", "measurement_id": "MS1", "metric_name": "PCE", "result_origin": "primary",
         "raw_value": "about 21.1%", "provenance": proof("p3_x1")},
        {"result_id": "R7", "metric_name": "Jsc", "result_origin": "primary",
         "raw_value": "close to 24", "raw_unit": "mA/cm2", "provenance": proof("p3_x1")},
    ])
    stages = adapter.build("solar", tmp_path, cache_dir=tmp_path / "cache", client=mock_client(fixture, []))
    db = tmp_path / "results.sqlite"
    with Store(db) as store:
        outcome = process_article(Article("solar", pdf_path), stages, store)
        assert outcome.status == "ok", outcome
        via = store.get_card("solar", "DUMMY", "R6")
        assert via["fields"]["device_id"] == "DV1"
        assert via["fields"]["raw_value"] == "about 21.1" and via["fields"]["normalized_value"] == 21.1
        candidate = store.get_card("solar", "DUMMY", "R7")
        assert candidate["fields"]["device_id"] is None
        reasons = {issue["check_name"] for issue in candidate["issues"]}
        assert "postprocess.unanchored_candidate" in reasons
        all_reasons = {issue["check_name"] for issue in store.list_issues("solar", "DUMMY")}
        assert "postprocess.device_from_measurement" in all_reasons
    out = tmp_path / "csv"
    assert main(["export", "solar", str(tmp_path), str(out), "--db", str(db)]) == 0
    with (out / "issues.csv").open(encoding="utf-8") as stream:
        assert not any(row["check_name"].startswith("postprocess.") for row in csv.DictReader(stream))
    with (out / "results.csv").open(encoding="utf-8") as stream:
        assert {"R6", "R7"} <= {row["result_id"] for row in csv.DictReader(stream)}


# --- 1.3 cited_publication_id: whole numbers only ------------------------------------------------------

SENTENCE = "A PCE of 21.5% was reported [12]."


@pytest.mark.parametrize("text", [SENTENCE, "A PCE of 210% was reported [12].", "A rate of 1.21e5 was reported [12].",
                                  "A rate of 21e3 was reported [12]."])
def test_partial_number_never_matches(text):
    assert cited_reference([text], "21") == (None, "marker_not_found")


def test_whole_number_and_explicit_equivalent_match():
    assert cited_reference([SENTENCE], "21.5") == ("[12]", None)
    assert cited_reference(["A PCE of 21.0% was reported [12]."], "21") == ("[12]", None)


def test_digits_inside_marker_are_not_the_value():
    assert cited_reference(["Earlier work [12] showed high efficiency."], "12") == (None, "marker_not_found")


def test_several_markers_are_ambiguous():
    assert cited_reference(["PCE of 21.5% and 22% were reported [12] and later [13]."], "21.5") == (None, "ambiguous_marker")


def test_missing_marker_is_not_replaced_by_current_publication():
    rows = {"Result": [{"result_id": "c", "result_origin": "cited", "raw_value": "21.5",
                        "cited_publication_id": "P", "provenance": {"source_block_ids": ["b"]}}]}
    out, notes = refine(["cited_reference"], rows, domain="solar", publication_id="P",
                        sources={"b": {"text": "A PCE of 21.5% was reported earlier."}})
    assert out["Result"][0]["cited_publication_id"] is None
    assert notes[0][0] == "cited_reference_missing"


# --- 2.1 Contradictions: known conditions block the restored context -----------------------------------

CTX = dict(device_id="D1", measurement_id="M1", scan_direction="reverse", statistic="champion",
           spectrum="AM1.5G", light_intensity=100, intensity_unit="mW/cm2")


def pce(record_id, value, **context):
    return {"publication_id": "P", "record_id": record_id, "metric": "PCE", "raw": {"value": value, "unit": "%"},
            "context": {**CTX, **context}}


def contradictions(rows, status=None):
    return [i for i in validate_records(rows, "solar")["issues"]
            if i["rule_id"] == "contradiction" and (status is None or i["status"] == status)]


def test_different_illumination_is_not_a_contradiction():
    rows = [pce("table", 22.2), pce("half-sun", 25.0, measurement_id=None, scan_direction=None, light_intensity=50)]
    assert not contradictions(rows, "violation")
    issue, = contradictions(rows, "not_evaluable")
    assert issue["details"]["reason"] == "incomparable_conditions"
    assert issue["details"]["conflicting_context"] == ["light_intensity"]


def test_equivalent_illumination_in_other_units_is_not_a_difference():
    rows = [pce("table", 22.2), pce("abstract", 21.5, measurement_id=None, scan_direction=None,
                                   light_intensity=1000, intensity_unit="W/m2")]
    issue, = contradictions(rows, "violation")
    assert issue["record_ids"] == ["abstract", "table"]


def test_unknown_conditions_are_listed_not_assumed():
    rows = [pce("table", 22.2), pce("abstract", 21.5, measurement_id=None, scan_direction=None,
                                   light_intensity=None, intensity_unit=None, spectrum=None)]
    issue, = contradictions(rows, "violation")
    assert set(issue["details"]["unverified_context"]) == {"intensity_unit", "light_intensity", "scan_direction", "spectrum"}


def test_several_measurements_are_not_chosen_arbitrarily():
    rows = [pce("rev", 22.2), pce("fwd", 21.9, measurement_id="M2", scan_direction="forward"),
            pce("abstract", 25.0, measurement_id=None, scan_direction=None)]
    assert not contradictions(rows, "violation")
    issue, = contradictions(rows, "not_evaluable")
    assert issue["details"]["reason"] == "ambiguous_match"


def test_unique_compatible_pair_still_checked():
    rows = [pce("table", 22.2), pce("abstract", 21.5, measurement_id=None, scan_direction=None)]
    issue, = contradictions(rows, "violation")
    assert issue["details"]["context_inferred"] == ["abstract"]


# --- 2.2 Approximate numbers ---------------------------------------------------------------------------

@pytest.mark.parametrize("value,unit,spread", [
    ("about 21.5%", None, None), ("about 21.5 %", None, None), ("approximately 21.5%", None, None),
    ("around 21.5", "%", None), ("nearly 21.5", "%", None), ("close to 21.5 %", None, None), ("ca. 21.5", "%", None),
    ("~21.5", "%", None), ("≈ 21.5 %", None, None), ("∼21.5%", None, None), ("about 21.5 ± 0.3 %", None, 0.3),
])
def test_approximate_values_normalize_without_refine(value, unit, spread):
    record = {"publication_id": "P", "record_id": "r", "metric": "PCE", "raw": {"value": value, "unit": unit}}
    before = deepcopy(record)
    out = normalize_record(record, "solar")
    assert out["normalization_status"] == "normalized", out["normalization_note"]
    assert out["normalized_value"] == 21.5 and out["normalized_spread"] == spread
    assert out["value_approximate"] is True
    assert out["raw"] == before["raw"] and record == before
