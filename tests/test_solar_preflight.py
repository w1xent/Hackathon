import json
from pathlib import Path

import pytest

from core.extract import ExtractionResult, Extractor, LocalResponse
from core.filter import load_filter
from core.llm import LLMClient
from eval.preflight_solar import percentage_locations, plan
from tests.test_role3_extract import answers, decision, document


def parsed_dev(publication):
    path = Path(f"data/parsed/solar/dev/{publication}.json")
    if not path.is_file():
        pytest.skip(f"Parse official Solar dev {publication} first")
    return json.loads(path.read_bytes())


@pytest.mark.data
def test_d001_priority_table_has_every_original_cell():
    parsed = parsed_dev("D001")
    table = next(block for block in parsed["blocks"] if block["block_id"] == "p5_t1")
    expected = {cell["cell_id"] for cell in table["cells"]}
    assert len(expected) == 30
    planned = plan(Extractor("solar"), parsed)
    for name in ("publication_materials", "devices_layers"):
        assert expected.issubset(planned[name]["groups"][0]["source_ids"])
    assert len({block["block_id"] for block in parsed["blocks"]}) == len(parsed["blocks"])


@pytest.mark.data
def test_d021_filter_and_conflicting_pce_are_available_to_results():
    parsed = parsed_dev("D021")
    assert load_filter("solar").classify(parsed).in_scope is True
    planned = plan(Extractor("solar"), parsed)
    located = percentage_locations(parsed, planned)
    for value in ("3.85", "5.25"):
        assert any(entry["value"] == value and entry["result_parts"] for entry in located)
    assert any(entry["value"] == "5.25" and entry["source_id"] == "p12_x1" and entry["result_parts"]
               for entry in located)
    table = next(block for block in parsed["blocks"] if block["block_id"] == "p13_t1")
    ff = next(cell for cell in table["cells"] if cell["cell_id"] == "p13_t1_r5c3")
    assert Extractor._printed_metric_column(table, ff, "42.2") == "FF"
    assert any({"p12_x1", "p13_c1"}.issubset(group["source_ids"]) for group in planned["results"]["groups"])


@pytest.mark.data
@pytest.mark.parametrize(("publication", "expected"), [("D006", False), ("D016", False), ("D018", True)])
def test_solar_scope_on_official_dev(publication, expected):
    assert load_filter("solar").classify(parsed_dev(publication)).in_scope is expected


def test_replay_rejects_reused_id_for_a_changed_device(tmp_path):
    parsed = document()
    canned = answers()
    calls = []

    def transport(_, messages, schema, options):
        phase = schema["title"].removeprefix("Pass_")
        calls.append(phase)
        return json.dumps(canned[phase])

    response = LocalResponse(json.dumps(canned["measurements"]), "archive-key", frozenset(),
                             {"Device": [{"device_id": "DV1", "device_label": "a different device"}]})
    result = Extractor("solar", cache_dir=tmp_path).extract(
        parsed, decision(), LLMClient("offline", transport), max_requests=2,
        stop_on_llm_error=True, local_responses={"measurements": response},
    )
    assert calls == ["publication_materials", "devices_layers"]
    assert result.requests_used == 2
    assert result.passes["measurements"] == "failed"
    assert "results" not in result.passes
    assert any(item.code == "replay_identity_mismatch" for item in result.diagnostics)


def test_measurement_link_to_the_wrong_device_is_a_scope_conflict():
    models = Extractor("solar").models
    result = ExtractionResult("solar", "D", "completed", records={
        "Result": [models.validate_record("Result", {
            "publication_id": "D", "result_id": "R", "device_id": "DV2", "measurement_id": "M",
        })],
        "Measurement": [models.validate_record("Measurement", {
            "publication_id": "D", "measurement_id": "M", "device_id": ["DV1"],
        })],
    })
    Extractor._check_solar_result_scopes(result)
    assert [(item.code, item.record_id) for item in result.diagnostics] == [("result_scope_conflict", "R")]
