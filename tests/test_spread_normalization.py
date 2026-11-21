"""Printed spreads and units inside raw values: core.numbers and core.normalize (offline)."""
from copy import deepcopy
from decimal import Decimal

import pytest

from core.normalize import normalize_record, same_unit
from core.numbers import decimal_or_none, parse_number, split_reported


def row(metric, value, unit=None, **kwargs):
    return dict(publication_id="P1", record_id="r1", metric=metric, raw=dict(value=value, unit=unit), **kwargs)


# core.numbers ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("21.5 ± 0.5 %", dict(approx="", value="21.5", spread="0.5", unit="%")),
    ("21.5±0.5%", dict(approx="", value="21.5", spread="0.5", unit="%")),
    ("21.5 +/- 0.5", dict(approx="", value="21.5", spread="0.5", unit=None)),
    ("21.5 +- 0.5 %", dict(approx="", value="21.5", spread="0.5", unit="%")),
    ("21.5%", dict(approx="", value="21.5", spread=None, unit="%")),
    ("1,278 ± 12 mV", dict(approx="", value="1,278", spread="12", unit="mV")),
    ("~21.5 %", dict(approx="~", value="21.5", spread=None, unit="%")),
    ("−0.25 V", dict(approx="", value="-0.25", spread=None, unit="V")),
    ("22.1", dict(approx="", value="22.1", spread=None, unit=None)),
])
def test_split_reported(text, expected):
    assert split_reported(text) == expected


@pytest.mark.parametrize("text", ["21.5 +0.3/−0.2", "21.5 +0.3/-0.2 %", "21.5 −0.2/+0.3"])
def test_split_reported_asymmetric(text):
    assert split_reported(text) == {"asymmetric": True}


@pytest.mark.parametrize("text", [None, 21.5, "", "n/a", "1-2", "21.5 ± 0.5 ± 0.1"])
def test_split_reported_not_one_number(text):
    assert split_reported(text) is None


@pytest.mark.parametrize("text", ["1–2", "18.5–19.2 %", "18.5 – 19.2"])
def test_split_reported_en_dash_range_is_not_one_number(text):
    assert split_reported(text) is None


@pytest.mark.parametrize("text,expected", [
    ("0.5", Decimal("0.5")), ("0,5", Decimal("0.5")), ("−0.2", Decimal("-0.2")), ("12", Decimal("12")),
    ("1,278", None), ("1,2,3", None), ("abc", None), ("inf", None), (None, None),
])
def test_decimal_or_none(text, expected):
    assert decimal_or_none(text) == expected


@pytest.mark.parametrize("value,record,unit,expected", [
    ("21.5", {}, "percent", (Decimal("21.5"), "parsed", False, None)),
    ("~21.5%", {}, None, (Decimal("21.5"), "parsed", True, "%")),
    ("1,278", {"decimal_separator": "."}, "mV", (Decimal("1278"), "parsed", False, None)),
    ("1,278", {"decimal_separator": ","}, "mV", (Decimal("1.278"), "parsed", False, None)),
    ("1,278", {}, "mV", (None, "ambiguous", False, None)),
    ("1,278", {"metric_value": 1278, "metric_unit": "mV"}, "mV", (Decimal("1278"), "parsed", False, None)),
    ("1,278", {"metric_value": 1278, "metric_unit": "V"}, "mV", (None, "ambiguous", False, None)),
    (True, {}, None, (None, "invalid", False, None)),
    ("1–2", {}, None, (None, "invalid", False, None)),
])
def test_parse_number(value, record, unit, expected):
    assert parse_number(value, record, unit) == expected


@pytest.mark.parametrize("left,right,same", [
    ("%", "percent", True), ("mA/cm2", "mA cm-2", True), ("mA/cm²", "mA/cm^2", True),
    ("mV", "V", False), ("%", "fraction", False), ("%", "mA/cm2", False), (None, "%", False),
])
def test_same_unit(left, right, same):
    assert same_unit(left, right) is same


# core.normalize -------------------------------------------------------------------------

@pytest.mark.parametrize("value,unit", [("21.5 ± 0.5 %", None), ("21.5 ± 0.5", "%"), ("21.5 ± 0.5 %", "%"),
                                        ("21.5 +/- 0.5 %", None), ("21.5 +- 0.5", "%")])
def test_pce_with_printed_spread(value, unit):
    original = row("PCE", value, unit)
    before = deepcopy(original)
    out = normalize_record(original, "solar")
    assert out["normalization_status"] == "normalized"
    assert out["normalized"] == {"value": pytest.approx(21.5), "unit": "percent"}
    assert out["normalized_spread"] == pytest.approx(0.5)
    assert out["raw"] == original["raw"] and original == before


def test_printed_spread_wins_over_model_spread():
    out = normalize_record(row("PCE", "21.5 ± 0.5 %", spread_value=0.3), "solar")
    assert out["normalized_spread"] == pytest.approx(0.5)


def test_flat_shape_with_spread_value():
    flat = dict(publication_id="P1", result_id="r1", metric_name="PCE", raw_value="21.5", raw_unit="%", spread_value=0.4)
    out = normalize_record(flat, "solar")
    assert (out["normalization_status"], out["normalized_value"], out["normalized_spread"]) == ("normalized", 21.5, 0.4)


def test_voc_thousands_separator_with_spread_and_matching_metric_value():
    flat = dict(publication_id="P1", result_id="r1", metric_name="Voc", raw_value="1,278 ± 12 mV",
                metric_value=1278, metric_unit="mV")
    out = normalize_record(flat, "solar")
    assert out["normalization_status"] == "normalized"
    assert out["normalized"] == {"value": pytest.approx(1.278), "unit": "V"}
    assert out["normalized_spread"] == pytest.approx(0.012)


def test_voc_thousands_separator_without_evidence_is_not_guessed():
    out = normalize_record(row("Voc", "1,278 ± 12 mV"), "solar")
    assert out["normalization_status"] == "ambiguous" and out["normalized"]["value"] is None


@pytest.mark.parametrize("value,unit", [
    ("16.07%", "fraction"),           # printed % contradicts the declared unit
    ("21.5 %", "mA/cm2"),
    ("21.5 +0.3/−0.2", "%"),          # asymmetric spread
    ("21.5 +0.3/−0.2 %", None),
])
def test_conflicts_stay_ambiguous(value, unit):
    out = normalize_record(row("PCE", value, unit), "solar")
    assert out["normalization_status"] == "ambiguous"
    assert out["normalized"] == {"value": None, "unit": None} and out["normalized_spread"] is None


@pytest.mark.parametrize("value,unit", [("21.5%", None), ("21.5 %", None), ("21.5%", "%"), ("21.5", "%")])
def test_percent_suffix(value, unit):
    out = normalize_record(row("PCE", value, unit), "solar")
    assert out["normalization_status"] == "normalized"
    assert out["normalized"] == {"value": pytest.approx(21.5), "unit": "percent"}
    assert out["normalized_spread"] is None


def test_jsc_unit_inside_value():
    out = normalize_record(row("Jsc", "24.1 ± 0.3 mA cm-2", "mA/cm2"), "solar")
    assert out["normalization_status"] == "normalized"
    assert out["normalized"] == {"value": pytest.approx(24.1), "unit": "mA/cm^2"}
    assert out["normalized_spread"] == pytest.approx(0.3)
