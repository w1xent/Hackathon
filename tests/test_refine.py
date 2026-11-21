"""Deterministic post-processing (core/refine.py) on plain row dicts; no LLM calls."""
from copy import deepcopy

import pytest

import core.rules as rules
from core.refine import cited_reference, refine
from core.rules import canonical_metric_name, vocabulary

PUB = "P1"
ORGANIZER = {"PCE", "Voc", "Jsc", "FF", "Rs", "Rsh", "HI", "Jsc_EQE", "stabilized_PCE", "T80", "retained_PCE"}


def run(steps, records, sources=None):
    return refine(steps, records, domain="solar", publication_id=PUB, sources=sources or {})


def codes(diagnostics):
    return [code for code, _, _ in diagnostics]


def result(rid="r1", **fields):
    return {"result_id": rid, "metric_name": "PCE", "raw_value": "21.5", "raw_unit": "%", **fields}


# 1. Metric names ------------------------------------------------------------------------

@pytest.mark.parametrize("name,canonical", [
    ("Voc", "Voc"), ("VOC", "Voc"), ("voc", "Voc"), ("V_oc", "Voc"), ("V oc", "Voc"),
    ("Jsc", "Jsc"), ("JSC", "Jsc"), ("J_sc", "Jsc"), ("PCE", "PCE"), ("pce", "PCE"), ("FF", "FF"), ("ff", "FF"),
    ("Stabilized PCE", "stabilized_PCE"), ("MPP current density", "Jmpp"), ("MPP bias voltage", "Vmpp"),
    ("EQE-integrated photocurrent density", "Jsc_EQE"), ("T80", "T80"), ("Rs", "Rs"), ("Rsh", "Rsh"),
])
def test_canonical_metric_name(name, canonical):
    assert canonical_metric_name(name, "solar") == canonical


@pytest.mark.parametrize("name", ["Ideality factor (m)", "Voc loss ratio", "Jsc loss", "EQE", "", None])
def test_unknown_metric_name_unchanged(name):
    assert canonical_metric_name(name, "solar") == name


def test_vocabulary_has_organizer_names_and_no_collisions():
    vocabulary.cache_clear()
    names = set(vocabulary("solar").values())
    assert ORGANIZER | {"Jmpp", "Vmpp", "Voc_deficit"} <= names


def test_vocabulary_rejects_alias_collision(monkeypatch):
    fake = {"fields": {"Voc": {"aliases": ["V_oc"]}, "Vmpp": {"aliases": ["VOC"]}}}
    monkeypatch.setattr(rules, "load_rules", lambda domain: fake)
    vocabulary.cache_clear()
    try:
        with pytest.raises(ValueError, match="names both"):
            vocabulary("solar")
    finally:
        vocabulary.cache_clear()


def test_refine_metric_names_keeps_printed_label():
    rows = {"Result": [result("r1", metric_name="V_oc", provenance={"context": ["Table 1"]}),
                       result("r2", metric_name="Ideality factor (m)"), result("r3", metric_name="PCE")]}
    before = deepcopy(rows)
    out, diagnostics = run(["metric_names"], rows)
    r1, r2, r3 = out["Result"]
    assert r1["metric_name"] == "Voc" and r1["provenance"]["context"] == ["Table 1", "V_oc"]
    assert r2 == before["Result"][1] and r3 == before["Result"][2]
    assert diagnostics == [] and rows == before  # input is not mutated


def test_unknown_step_rejected():
    with pytest.raises(ValueError):
        run(["metric_names", "guess_everything"], {})


# 2. raw_value / spread_value ------------------------------------------------------------

@pytest.mark.parametrize("raw,unit,value,spread,out_unit", [
    ("21.5 ± 0.5 %", None, "21.5", 0.5, "%"),
    ("21.5%", None, "21.5", None, "%"),
    ("21.5 %", None, "21.5", None, "%"),
    ("21.5%", "%", "21.5", None, "%"),
    ("21.5 ± 0.5", "%", "21.5", 0.5, "%"),
    ("19.0 ± 0.4%", "%", "19.0", 0.4, "%"),
    ("21.5 +/- 0.5 %", None, "21.5", 0.5, "%"),
    ("21.5 +- 0.5", "%", "21.5", 0.5, "%"),
    ("1,278 ± 12 mV", "mV", "1,278", 12.0, "mV"),
    ("24.1 ± 0.3 mA cm-2", "mA/cm2", "24.1", 0.3, "mA/cm2"),
    ("~21.5 %", None, "~21.5", None, "%"),
])
def test_value_spread_split(raw, unit, value, spread, out_unit):
    out, diagnostics = run(["value_spread"], {"Result": [result(raw_value=raw, raw_unit=unit)]})
    row = out["Result"][0]
    assert (row["raw_value"], row["raw_unit"], row.get("spread_value")) == (value, out_unit, spread)
    assert "%" not in row["raw_value"] and "±" not in row["raw_value"]
    assert row["provenance"]["raw_value"] == value and row["provenance"]["raw_unit"] == out_unit
    assert diagnostics == []


@pytest.mark.parametrize("raw,unit", [("1,278", "mV"), ("22.1", "%"), ("16.07 (reverse)", None),
                                      ("16.07 (reverse)", "%"), ("16.07 (FS)", "%"), ("n/a", None)])
def test_value_spread_leaves_non_matching_values(raw, unit):
    original = result(raw_value=raw, raw_unit=unit)
    out, diagnostics = run(["value_spread"], {"Result": [original]})
    assert out["Result"][0] == original and diagnostics == []


def test_value_spread_scan_label_rs_is_not_a_unit():
    # pint would read 'RS' as ronnasiemens; a scan label is never moved into raw_unit.
    original = result(raw_value="16.07 (RS)", raw_unit=None)
    out, diagnostics = run(["value_spread"], {"Result": [original]})
    assert out["Result"][0] == original and diagnostics == []


def test_value_spread_asymmetric():
    out, diagnostics = run(["value_spread"], {"Result": [result(raw_value="21.5 +0.3/−0.2", raw_unit="%")]})
    row = out["Result"][0]
    assert row["raw_value"] == "21.5 +0.3/−0.2" and "spread_value" not in row and row["note"]
    assert codes(diagnostics) == ["asymmetric_spread"]


def test_value_spread_unit_conflict():
    out, diagnostics = run(["value_spread"], {"Result": [result(raw_value="21.5 %", raw_unit="mA/cm2")]})
    row = out["Result"][0]
    assert (row["raw_value"], row["raw_unit"]) == ("21.5 %", "mA/cm2") and "provenance" not in row
    assert codes(diagnostics) == ["ambiguous_unit"]


def test_value_spread_printed_spread_wins():
    out, diagnostics = run(["value_spread"], {"Result": [result(raw_value="21.5 ± 0.5 %", raw_unit=None, spread_value=0.3)]})
    assert out["Result"][0]["spread_value"] == 0.5
    assert codes(diagnostics) == ["spread_mismatch"]


def test_value_spread_matching_model_spread_is_silent():
    out, diagnostics = run(["value_spread"], {"Result": [result(raw_value="21.5 ± 0.5 %", raw_unit=None, spread_value=0.5)]})
    assert out["Result"][0]["spread_value"] == 0.5 and diagnostics == [] and "note" not in out["Result"][0]


def test_value_spread_rows_of_one_table_independent():
    rows = [result("r1", raw_value="21.5 ± 0.5 %", raw_unit=None),
            result("r2", metric_name="Voc", raw_value="1,278", raw_unit="mV"),
            result("r3", raw_value="20.9 +0.3/−0.2", raw_unit="%"),
            result("r4", metric_name="Jsc", raw_value="24.1 %", raw_unit="mA/cm2"),
            result("r5", metric_name="FF", raw_value="78.2%", raw_unit=None, provenance={"source_page": 3})]
    out, diagnostics = run(["value_spread"], {"Result": rows})
    got = [(r["raw_value"], r["raw_unit"], r.get("spread_value")) for r in out["Result"]]
    assert got == [("21.5", "%", 0.5), ("1,278", "mV", None), ("20.9 +0.3/−0.2", "%", None),
                   ("24.1 %", "mA/cm2", None), ("78.2", "%", None)]
    assert out["Result"][4]["provenance"] == {"source_page": 3, "raw_value": "78.2", "raw_unit": "%"}
    assert [(c, rid) for c, _, rid in diagnostics] == [("asymmetric_spread", "r3"), ("ambiguous_unit", "r4")]


# 4. cited_publication_id ----------------------------------------------------------------

@pytest.mark.parametrize("text,value,expected", [
    ("A PCE of 21.5% was reported for CsPbI3 cells [12].", "21.5", ("[12]", None)),
    ("Similar devices reached 21.5% [19–21].", "21.5", ("[19–21]", None)),
    ("Inverted cells gave 21.5% (Bai et al., 2018; Wang et al., 2019a).", "21.5",
     ("Bai et al., 2018; Wang et al., 2019a", None)),
    ("The PCE rose from 18.2% [12] to 21.5% [13] after passivation.", "21.5", ("[13]", None)),
    ("The PCE rose from 18.2% [12] to 21.5% [13] after passivation.", "18.2", ("[12]", None)),
    ("Earlier works [12], [13] obtained 21.5% for this composition.", "21.5", (None, "ambiguous_marker")),
    ("A PCE of 21.5% was obtained with the same recipe.", "21.5", (None, "marker_not_found")),
    ("Other cells [12] gave 20.1%. Fig. 2 shows 21.5% [14].", "21.5", ("[14]", None)),
    ("A PCE of 21.55% was reported [12].", "21.5", (None, "marker_not_found")),
])
def test_cited_reference(text, value, expected):
    assert cited_reference([text], value) == expected


def test_cited_reference_conflicting_sentences_ambiguous():
    texts = ["A PCE of 21.5% was reported [12].", "In the table, 21.5% refers to [15]."]
    assert cited_reference(texts, "21.5") == (None, "ambiguous_marker")


def cited(rid, cited_id, blocks, raw="21.5", origin="cited"):
    return result(rid, raw_value=raw, result_origin=origin, cited_publication_id=cited_id,
                  provenance={"source_block_ids": blocks})


SOURCES = {
    "b1": {"text": "A PCE of 21.5% was reported for CsPbI3 cells [12].", "page": 2},
    "b2": {"text": "A PCE of 21.5% was obtained with the same recipe.", "page": 3},
    "cell": {"text": "21.5", "page": 4, "parent": "tab"},
    "tab": {"text": "Table 1. Literature: 21.5% (Bai et al., 2018).", "page": 4},
}


def test_refine_cited_reference():
    rows = [cited("r1", PUB, ["b1"]),               # self-citation: cleared, re-derived from text
            cited("r2", PUB, ["b2"]),               # self-citation, no marker: cleared only
            cited("r3", "[7]", ["b1"]),             # another publication: untouched
            cited("r4", PUB, ["b1"], origin="primary"),  # not cited: untouched
            cited("r5", None, ["cell"]),            # marker from the parent table caption
            cited("r6", None, ["missing"])]         # no source text
    before = deepcopy(rows)
    out, diagnostics = run(["cited_reference"], {"Result": rows}, SOURCES)
    r1, r2, r3, r4, r5, r6 = out["Result"]
    assert r1["cited_publication_id"] == "[12]" and "note" in r1
    assert r2["cited_publication_id"] is None and "note" in r2
    assert r3 == before[2] and r4 == before[3]
    assert r5["cited_publication_id"] == "Bai et al., 2018"
    assert r6["cited_publication_id"] is None
    assert [(c, rid) for c, _, rid in diagnostics] == [("cited_reference_missing", "r2"),
                                                       ("cited_reference_missing", "r6")]


# 5. Values without a device -------------------------------------------------------------

def test_unanchored_results():
    rows = [result("hedge", metric_name="Jsc", raw_value="close to 24", raw_unit="mA/cm2", result_origin="primary"),
            result("plain", raw_value="22.1", result_origin="primary"),
            result("cited", raw_value="about 25", result_origin="cited"),
            result("device", raw_value="up to 23", result_origin="primary", device_id="D1"),
            result("kept_hedge", raw_value="nearly 20", result_origin="primary"),
            result("dup", raw_value="20", result_origin="primary", device_id="D2", duplicate_of="kept_hedge")]
    out, diagnostics = run(["unanchored_results"], {"Result": rows})
    kept = {r["result_id"]: r for r in out["Result"]}
    # Nothing is dropped (audit 2026-11-21): candidates stay with the reason in note and diagnostics.
    assert list(kept) == ["hedge", "plain", "cited", "device", "kept_hedge", "dup"]
    assert all("note" in kept[k] for k in ("hedge", "plain", "kept_hedge"))
    assert all("note" not in kept[k] for k in ("cited", "device", "dup"))
    assert [(c, rid) for c, _, rid in diagnostics] == [
        ("unanchored_candidate", "hedge"), ("unanchored_result", "plain"), ("unanchored_candidate", "kept_hedge")]


# 6. Shared layer stacks -----------------------------------------------------------------

NIP = [("substrate", "FTO glass"), ("ETL", "SnO2"), ("absorber", None), ("HTL", "Spiro-OMeTAD"), ("electrode", "Au")]
PIN = [("substrate", "ITO glass"), ("HTL", "PTAA"), ("absorber", None), ("ETL", "C60"), ("electrode", "Ag")]


def stack(device_id, absorber, template=NIP):
    return [{"layer_id": f"{device_id}-{i}", "device_id": device_id, "layer_order": i, "layer_function": fn,
             "layer_material": material or absorber, "layer_thickness": 500 if fn == "absorber" else 50,
             "thickness_unit": "nm", "deposition_method": "spin coating",
             "provenance": {"source_block_ids": ["group"]}}
            for i, (fn, material) in enumerate(template, 1)]


# Explicit statement that the fabrication covers the group (required for any transfer).
GROUP = {"group": {"text": "All devices were fabricated with the same stack and conditions.", "page": 2}}


def device(device_id, material_id=None, architecture="n-i-p"):
    return {"device_id": device_id, "absorber_material_id": material_id, "architecture": architecture,
            "device_type": "cell", "substrate_type": "glass"}


def material(material_id, name):
    return {"material_id": material_id, "material_name_raw": name}


def article(**overrides):
    records = {
        "Device": [device("D1", "M1"), device("D2", "M2"), device("D3", "M3"), device("D4", "M4"),
                   device("D5", "M5", architecture="p-i-n"), device("D6", "M_unknown")],
        "Material": [material(f"M{i}", name) for i, name in
                     enumerate(["MAPbI3", "FAPbI3", "CsFAPbI3", "Cs0.05FA0.95PbI3", "MAPbBr3"], 1)],
        "Layer": stack("D1", "MAPbI3") + stack("D2", "FAPbI3"),
    }
    records.update(overrides)
    return records


def layers_of(records, device_id):
    return sorted((l for l in records["Layer"] if l["device_id"] == device_id), key=lambda l: l["layer_order"])


def test_shared_layers_applied():
    records = article()
    out, diagnostics = run(["shared_layers"], records, GROUP)
    for device_id, absorber in (("D3", "CsFAPbI3"), ("D4", "Cs0.05FA0.95PbI3")):
        new = layers_of(out, device_id)
        assert [(l["layer_function"], l["layer_material"]) for l in new] == [
            (fn, material or absorber) for fn, material in NIP]
        assert all(l["note"] and l["layer_thickness"] in (50, 500) for l in new)
    assert layers_of(out, "D5") == []
    # D6: confirmed shared layers only; its absorber material is unknown, so no absorber layer.
    assert [l["layer_function"] for l in layers_of(out, "D6")] == ["substrate", "ETL", "HTL", "electrode"]
    assert layers_of(out, "D1") == records["Layer"][:5] and layers_of(out, "D2") == records["Layer"][5:]
    ids = [l["layer_id"] for l in out["Layer"]]
    assert len(ids) == len(set(ids)) == 24
    template = {l["layer_function"] for l in records["Layer"]}
    assert {l["layer_function"] for l in out["Layer"]} <= template
    assert [(c, rid) for c, _, rid in diagnostics] == [
        ("shared_stack_applied", "D3"), ("shared_stack_applied", "D4"),
        ("shared_stack_no_absorber", "D6"), ("shared_stack_applied", "D6")]
    assert len(records["Layer"]) == 10  # input untouched


def test_shared_layers_new_ids_do_not_collide():
    records = article(Layer=stack("D1", "MAPbI3") + stack("D2", "FAPbI3"))
    records["Layer"][0]["layer_id"] = "D3_L1"
    out, _ = run(["shared_layers"], records, GROUP)
    ids = [l["layer_id"] for l in out["Layer"]]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("layers", [
    stack("D1", "MAPbI3"),                                                       # only one documented stack
    stack("D1", "MAPbI3") + [dict(l, layer_thickness=80) if l["layer_function"] == "ETL" else l
                             for l in stack("D2", "FAPbI3")],                     # stacks differ beyond absorber
    [],
])
def test_shared_layers_needs_two_identical_stacks(layers):
    out, diagnostics = run(["shared_layers"], article(Layer=deepcopy(layers)), GROUP)
    assert len(out["Layer"]) == len(layers) and diagnostics == []


def test_shared_layers_multi_architecture():
    records = {
        "Device": [device("N1", "M1"), device("N2", "M2"), device("N3", "M3"),
                   device("P1", "M1", "p-i-n"), device("P2", "M2", "p-i-n"), device("P3", "M4", "p-i-n")],
        "Material": [material("M1", "MAPbI3"), material("M2", "FAPbI3"), material("M3", "CsPbI3"),
                     material("M4", "CsFAPbI3")],
        "Layer": stack("N1", "MAPbI3") + stack("N2", "FAPbI3")
        + stack("P1", "MAPbI3", PIN) + stack("P2", "FAPbI3", PIN),
    }
    out, diagnostics = run(["shared_layers"], records, GROUP)
    assert [(l["layer_function"], l["layer_material"]) for l in layers_of(out, "N3")] == [
        (fn, material or "CsPbI3") for fn, material in NIP]
    assert [(l["layer_function"], l["layer_material"]) for l in layers_of(out, "P3")] == [
        (fn, material or "CsFAPbI3") for fn, material in PIN]
    assert codes(diagnostics) == ["shared_stack_applied", "shared_stack_applied"]


def test_all_steps_together():
    rows = {"Result": [result("r1", metric_name="V_oc", raw_value="1.12 ± 0.01 V", raw_unit=None, device_id="D1"),
                       result("r2", metric_name="pce", raw_value="close to 24 %", raw_unit=None, result_origin="primary")],
            **article()}
    out, diagnostics = run(["metric_names", "value_spread", "cited_reference", "unanchored_results", "shared_layers"],
                           rows, GROUP)
    assert [(r["result_id"], r["metric_name"], r["raw_value"], r["raw_unit"]) for r in out["Result"]] == [
        ("r1", "Voc", "1.12", "V"), ("r2", "PCE", "close to 24", "%")]
    assert out["Result"][0]["spread_value"] == 0.01
    assert "unanchored_candidate" in codes(diagnostics)


def test_refine_cited_reference_ambiguous():
    sources = {"b": {"text": "Earlier works [12], [13] obtained 21.5% for this composition.", "page": 1}}
    out, diagnostics = run(["cited_reference"], {"Result": [cited("r1", None, ["b"])]}, sources)
    assert out["Result"][0]["cited_publication_id"] is None and "note" in out["Result"][0]
    assert codes(diagnostics) == ["cited_reference_ambiguous"]


def test_shared_layers_two_fitting_stacks_ambiguous():
    other = [dict(l, deposition_method="blade coating") for l in stack("D3", "CsFAPbI3") + stack("D4", "X")]
    records = article(Layer=stack("D1", "MAPbI3") + stack("D2", "FAPbI3") + other)
    records["Device"].append(device("D7", "M1"))
    out, diagnostics = run(["shared_layers"], records)
    assert layers_of(out, "D7") == []
    assert ("shared_stack_ambiguous", "D7") in [(c, rid) for c, _, rid in diagnostics]
