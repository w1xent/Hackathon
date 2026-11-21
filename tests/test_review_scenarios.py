"""Regression scenarios from the role 3/4 review (2026-11-21): A–D, reasons, visual_only, context."""
from copy import deepcopy

import pytest

from core.extract import Extractor
from core.validate import REASONS, validate_records

CTX = dict(device_id="D1", measurement_id="M1", scan_direction="reverse", statistic="champion",
           spectrum="AM1.5G", light_intensity=100, intensity_unit="mW/cm2")


def row(record_id, metric, value, unit, **context):
    return {"publication_id": "P1", "record_id": record_id, "metric": metric,
            "raw": {"value": value, "unit": unit}, "context": {**CTX, **context}}


def jv(prefix="", pce=22.17, **context):
    return [row(prefix + "Voc", "Voc", 1.15, "V", **context), row(prefix + "Jsc", "Jsc", 24.1, "mA/cm2", **context),
            row(prefix + "FF", "FF", 80.0, "%", **context), row(prefix + "PCE", "PCE", pce, "%", **context)]


def issues(rows, rule=None, status=None):
    return [i for i in validate_records(rows, "solar")["issues"]
            if (rule is None or i["rule_id"] == rule) and (status is None or i["status"] == status)]


def test_scenario_a_contradiction_same_context():
    rows = jv(pce=21.5) + [row("PCE-table", "PCE", 22.2, "%")]
    contradiction, = issues(rows, "contradiction", "violation")
    assert contradiction["record_ids"] == ["PCE", "PCE-table"]


def test_scenario_a_abstract_value_without_measurement_joins_unique_context():
    rows = jv(pce=22.2) + [row("PCE-abstract", "PCE", 21.5, "%", measurement_id=None, scan_direction=None)]
    contradiction, = issues(rows, "contradiction", "violation")
    assert contradiction["record_ids"] == ["PCE", "PCE-abstract"]
    assert contradiction["details"]["context_inferred"] == ["PCE-abstract"]


def test_abstract_value_is_not_joined_when_device_has_two_contexts():
    rows = jv(pce=22.2) + jv("f-", pce=21.9, measurement_id="M2", scan_direction="forward")
    rows.append(row("PCE-abstract", "PCE", 21.5, "%", measurement_id=None, scan_direction=None))
    assert not issues(rows, "contradiction", "violation")
    issue, = issues(rows, "contradiction")
    assert issue["status"] == "not_evaluable" and issue["details"]["reason"] == "ambiguous_match"


def test_scenario_b_reported_pce_inconsistent():
    rows = jv(pce=25.0)
    issue, = issues(rows, "solar.pce_consistency", "violation")
    assert issue["details"]["expected_pce"] == pytest.approx(22.172)


def test_pce_formula_uses_measurement_power_and_rejects_unknown_power():
    rows = jv(pce=22.17)
    assert not issues(rows, "solar.pce_consistency")
    at_half_sun = jv(pce=22.17, light_intensity=50)
    assert issues(at_half_sun, "solar.pce_consistency", "violation")  # 44.3 % expected at 50 mW/cm2
    unknown = jv(pce=22.17, light_intensity=None, intensity_unit=None)
    issue, = issues(unknown, "solar.pce_consistency")
    assert issue["status"] == "not_evaluable" and issue["details"]["missing_inputs"] == ["Pin"]


def test_scenario_c_two_champions_conflict_and_each_is_checked():
    rows = jv(pce=22.17) + [row("PCE-other", "PCE", 25.0, "%")]
    assert issues(rows, "contradiction", "violation")
    pce, = issues(rows, "solar.pce_consistency", "violation")
    assert "PCE-other" in pce["record_ids"] and "PCE" not in pce["record_ids"]
    assert not issues(rows, "solar.pce_consistency", "not_evaluable")


def test_scenario_c_two_varying_inputs_is_explicitly_not_evaluable():
    rows = jv() + [row("PCE-other", "PCE", 25.0, "%"), row("Voc-other", "Voc", 1.2, "V")]
    issue, = issues(rows, "solar.pce_consistency")
    assert issue["status"] == "not_evaluable" and issue["details"]["reason"] == "ambiguous_match"
    assert issue["details"]["conflicting_inputs"] == ["PCE", "Voc"]


def test_scenario_d_champion_below_mean_without_batch():
    rows = [row("champion", "PCE", 18.0, "%", batch_id=None),
            row("mean", "PCE", 19.0, "%", statistic="mean", batch_id=None, measurement_id=None, scan_direction=None)]
    issue, = issues(rows, "solar.champion_mean", "violation")
    assert issue["record_ids"] == ["champion", "mean"]
    assert issue["details"]["unverified_context"] == ["scan_direction"]


def test_champion_mean_correct_device_has_no_remark():
    rows = [row("champion", "PCE", 19.0, "%"), row("mean", "PCE", 18.0, "%", statistic="mean")]
    assert not issues(rows, "solar.champion_mean")


def test_champion_mean_known_different_conditions_are_not_compared():
    rows = [row("champion", "PCE", 18.0, "%"), row("mean", "PCE", 19.0, "%", statistic="mean", scan_direction="forward")]
    issue, = issues(rows, "solar.champion_mean")
    assert issue["status"] == "not_evaluable" and issue["details"]["reason"] == "incomparable_conditions"


def test_champion_mean_two_champions_one_mean_each_pair_checked():
    rows = [row("c1", "PCE", 18.0, "%"), row("c2", "PCE", 25.0, "%"), row("mean", "PCE", 19.0, "%", statistic="mean")]
    issue, = issues(rows, "solar.champion_mean", "violation")
    assert issue["record_ids"] == ["c1", "mean"]


def test_champion_mean_different_devices_without_batch_are_not_paired():
    rows = [row("champion", "PCE", 18.0, "%"), row("mean", "PCE", 19.0, "%", statistic="mean", device_id="D2")]
    assert not issues(rows, "solar.champion_mean")


def test_every_not_evaluable_has_a_concrete_reason():
    rows = (jv(pce=21.0) + [row("FF-frac", "FF", 0.8, None, device_id="D2")]
            + [row("lonely", "PCE", 20.0, "%", device_id=None)]
            + [row("mean-only", "PCE", 19.0, "%", statistic="mean", device_id="D3")])
    for issue in issues(rows):
        if issue["status"] == "not_evaluable" and issue["rule_id"].startswith("solar."):
            assert issue["details"]["reason"] in REASONS, issue


def test_missing_kind_is_named_when_device_has_typed_values():
    rows = jv() + [row("PCE-untyped", "PCE", 20.0, "%", statistic=None)]
    reasons = {i["details"]["reason"] for i in issues(rows, "solar.pce_consistency", "not_evaluable")}
    assert reasons == {"missing_measurement_kind"}


def test_spread_record_is_normalized_and_checked():
    rows = jv(pce=None)[:3] + [row("PCE", "PCE", "22.17 ± 0.5 %", None)]
    report = validate_records(rows, "solar")
    pce = next(r for r in report["records"] if r["record_id"] == "PCE")
    assert pce["normalization_status"] == "normalized" and pce["normalized_spread"] == 0.5
    assert not [i for i in report["issues"] if i["rule_id"].startswith("normalization.")]


def test_visual_only_is_not_a_confirmed_source():
    rows = jv(pce=25.0)
    rows[3]["source"] = {"source_page": 4, "source_fragment": "FIGURE 5", "grounding_status": "visual_only",
                         "checker_ok": True}
    issue, = issues(rows, "solar.pce_consistency", "violation")
    assert issue["sources"] == []
    assert issue["details"]["source_confirmation"] == "incomplete"
    assert issue["details"]["unconfirmed_sources"]["PCE"] == "visual_only"
    assert issue["details"]["category"] == "value"


@pytest.mark.parametrize("status", ["verified", "visual_only"])
def test_figure_label_never_becomes_verified(status):
    review = {"_ground": {"status": status, "reasons": [], "checker_ok": True}}
    capped = Extractor._cap_figure(review, "FIGURE 5")["_ground"]
    assert capped["status"] == "visual_only" and capped["fragment"] == "FIGURE 5"
    assert "figure_visual_only" in capped["reasons"]


def test_figure_label_failure_keeps_record_without_quote():
    review = {"_ground": {"status": "needs_review", "reasons": ["fragment_not_found"], "fragment": "x"}}
    capped = Extractor._cap_figure(review, "Figure 5")["_ground"]
    assert capped["status"] == "needs_review" and "fragment" not in capped


class _Doc:
    def __init__(self, blocks):
        self.blocks = {b["block_id"]: b for b in blocks}


def test_figure_panel_resolves_to_figure_block_page():
    doc = _Doc([
        {"block_id": "p3_x3", "kind": "text", "page": 3, "text": "see Figure 5B", "bbox": [0, 0, 1, 1]},
        {"block_id": "p4_f3", "kind": "picture", "page": 4, "label": "FIGURE 5", "bbox": [0, 0, 1, 1]},
        {"block_id": "p4_c2", "kind": "caption", "page": 4, "label": "FIGURE 5", "bbox": [0, 0, 1, 1]},
    ])
    assert Extractor._figure_block(doc, "Figure 5B")["block_id"] == "p4_f3"
    assert Extractor._figure_block(doc, "Fig. 5(c)")["block_id"] == "p4_f3"
    assert Extractor._figure_block(doc, "Supplementary Figure S2") is None
    assert Extractor._figure_block(doc, "Figure 6") is None


def test_role4_context_contract_from_role3_fields():
    from core.contracts import adapt_record
    context = adapt_record({"publication_id": "P1", "result_id": "r", "metric_name": "PCE", "raw_value": "20",
                            "aggregation": "mean", "device_id": "D1", "measurement_id": None})["context"]
    assert context["statistic"] == context["measurement_kind"] == "mean"
    assert context["device_id"] == "D1" and "batch_id" not in {k for k, v in context.items() if v}
