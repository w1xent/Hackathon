"""Plan or explicitly run the remaining D001 parts using the paid archives."""

import argparse
import csv
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from core.extract import Extractor, LocalResponse
from core.filter import FilterResult
from core.llm import GenerationOptions, LLMClient, create_client


REPORT = Path("data/reports/role3/solar/D001")
ARCHIVE = Path("data/cache/extract/solar/D001")
MEASUREMENT_KEY = "e1eec0e19e40eececd44c69967b1614edd4d6b57dda6df5c11f071140251ec83"
MEASUREMENT_SHA = "9e134a8519da9df06fb6e48561008825856327ddf6af1aa22fc9f8b5937a8586"


def _read(path):
    return json.loads(path.read_bytes())


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _legacy_responses():
    plan = _read(REPORT / "offline_resume_plan.json")
    for key in ("publication_id", "domain"):
        if plan[key] != {"publication_id": "D001", "domain": "solar"}[key]:
            raise ValueError("Invalid archived run manifest.")
    replies = {}
    for item in plan["replay"]:
        path = ARCHIVE / Path(item["file"]).name
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError("Archived response checksum mismatch.")
        replies[item["stage"]] = LocalResponse(
            raw.decode("utf-8"), path.stem, frozenset(item["source_block_ids"]),
        )
    raw = (ARCHIVE / f"{MEASUREMENT_KEY}.json").read_bytes()
    if sha256(raw).hexdigest() != MEASUREMENT_SHA:
        raise ValueError("Archived measurement response checksum mismatch.")
    previous = _read(REPORT / "resume-gpt-6-astra" / "extraction.json")
    measurements = previous["records"]["Measurement"]
    if [row["measurement_id"] for row in json.loads(raw)["Measurement"]] != [
        row["measurement_id"] for row in measurements
    ]:
        raise ValueError("Measurement archive differs from the previously validated report.")
    scope = frozenset(
        block for row in measurements for block in row.get("provenance", {}).get("source_block_ids", [])
    )
    replies["measurements"] = LocalResponse(raw.decode("utf-8"), MEASUREMENT_KEY, scope)
    if set(replies) != {"publication_materials", "devices_layers", "measurements"}:
        raise ValueError("Missing a prerequisite archive.")
    return replies


def _gold(table):
    with Path(f"data/packs/solar/dev_gold/{table}.csv").open(encoding="utf-8-sig", newline="") as file:
        return [row for row in csv.DictReader(file) if row["publication_id"] == "D001"]


def _sample(label):
    if "pristine" in label.lower():
        return "pristine"
    match = re.search(r"(\d+\.\d+)\s*M\s*(Sr|Ni)Cl\s*2", label, re.I)
    return (Decimal(match[1]), match[2].lower()) if match else None


def _number(value):
    try:
        return Decimal(str(value))
    except InvalidOperation:
        return str(value or "")


def _compare(result):
    gold = _gold("results")
    gold_devices = {row["device_id"]: row for row in _gold("devices")}
    gold_measurements = {row["measurement_id"]: row for row in _gold("measurements")}
    devices = {row.device_id: row for row in result.records["Device"]}
    measurements = {row.measurement_id: row for row in result.records["Measurement"]}
    unmatched = {row["result_id"]: row for row in gold}
    details = []
    for row in result.records.get("Result", []):
        checks = []
        for key, expected in unmatched.items():
            if row.metric_name != expected["metric_name"]:
                continue
            actual_device, gold_device = devices.get(row.device_id), gold_devices.get(expected["device_id"])
            actual_measurement = measurements.get(row.measurement_id)
            gold_measurement = gold_measurements.get(expected["measurement_id"])
            both_devices = actual_device is not None and gold_device is not None
            actual_sample = _sample(actual_device.device_label or "") if both_devices else None
            expected_sample = _sample(gold_device["device_label"]) if both_devices else None
            same_device = (actual_sample == expected_sample if actual_sample is not None and expected_sample is not None
                           else bool(actual_device) == bool(gold_device) if not both_devices else None)
            both_measurements = actual_measurement is not None and gold_measurement is not None
            same_measurement = (
                actual_measurement.measurement_type == gold_measurement["measurement_type"]
                and (actual_measurement.scan_direction or "") == gold_measurement["scan_direction"]
                if both_measurements else bool(actual_measurement) == bool(gold_measurement)
            )
            matches = {
                "raw_value": _number(row.raw_value) == _number(expected["raw_value"]),
                "raw_unit": (row.raw_unit or "") == expected["raw_unit"],
                "origin": (row.result_origin or "") == expected["result_origin"],
                "aggregation": (row.aggregation or "") == expected["aggregation"],
                "page": str(row.source_page or "") == expected["source_page"],
                "device_id": same_device, "measurement_id": same_measurement,
            }
            score = (4 * matches["raw_value"] + 3 * matches["page"] + 2 * (same_device is True)
                     + matches["raw_unit"] + matches["origin"] + matches["aggregation"])
            checks.append((score, key, matches))
        checks.sort(key=lambda item: -item[0])
        ground = result.grounding.get(("Result", row.result_id), {}).get("_ground", {})
        item = {"result_id": row.result_id, "metric_name": row.metric_name,
                "ground_status": ground.get("status", "not_checked")}
        if checks and checks[0][0] >= 4 and (len(checks) == 1 or checks[0][0] > checks[1][0]):
            _, key, matches = checks[0]
            item.update(gold_id=key, field_matches=matches,
                        status="matched" if all(matches.values()) else "differences")
            unmatched.pop(key)
        else:
            item["status"] = "ambiguous" if checks else "extra"
        details.append(item)
    return {"method": "Preliminary one-to-one matching. Null field matches mean insufficient evidence.",
            "gold_total": len(gold), "details": details, "unmatched_gold_ids": list(unmatched)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Explicitly authorize the given number of KIE requests.")
    parser.add_argument("--max-requests", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--max-output-tokens", type=int, default=5500)
    args = parser.parse_args()
    if args.max_requests < 0 or args.timeout <= 0 or (args.run and not args.max_requests):
        parser.error("Use --run with a positive --max-requests and a positive timeout.")

    parsed = _read(Path("data/parsed/solar/dev/D001.json"))
    if (parsed["domain"], parsed["publication_id"]) != ("solar", "D001"):
        raise ValueError("Only Solar D001 may be processed.")
    previous_parse = _read(REPORT / "resume-gpt-6-astra" / "parsed_summary.json")
    if parsed["sha256"] != previous_parse["pdf_sha256"] or parsed.get("text_version") != previous_parse["text_version"]:
        raise ValueError("The parser input differs from the paid archives.")
    decision = FilterResult.model_validate({
        key: value for key, value in _read(REPORT / "filter_result.json").items() if key != "controls"
    })
    local = _legacy_responses()
    if args.run:
        from dotenv import dotenv_values

        settings = dotenv_values(".env", interpolate=False, encoding="utf-8-sig")
        endpoint = os.environ.get("KIE_BASE_URL", settings.get("KIE_BASE_URL") or "")
        mode = os.environ.get("KIE_API_MODE", settings.get("KIE_API_MODE") or "responses")
        if endpoint.rstrip("/") != "https://api.kie.ai/codex/v1" or mode != "responses":
            raise ValueError("Expected KIE Responses at the approved endpoint.")
        os.environ["LLM_TIMEOUT"] = str(args.timeout)
        client = create_client("kie")
        if client.model != "gpt-6-astra":
            raise ValueError("Expected GPT 6 Astra.")
    else:
        def no_external_call(*_):
            raise RuntimeError("Offline planning cannot send API requests.")
        client = LLMClient("gpt-6-astra", no_external_call)

    output = REPORT / "chunked"
    result = Extractor("solar", cache_dir=ARCHIVE, cache_namespace="kie-gpt6-astra-d001-result-parts").extract(
        parsed, decision, client, local_responses=local, max_part_requests=args.max_requests if args.run else 0,
        pass_options={"results": GenerationOptions(max_tokens=args.max_output_tokens)},
        verify_pdf=args.run, stop_on_llm_error=True,
    )
    _save(output / ("run.json" if args.run else "plan.json"), {
        "model": client.model, "timeout_seconds": args.timeout, "passes": result.passes,
        "parts": result.parts, "replayed_requests": result.replayed_requests,
        "diagnostics": [asdict(item) for item in result.diagnostics],
        "links_valid": result.links_valid,
    })
    if args.run:
        _save(output / "records.json", {
            key: [row.model_dump(mode="json", exclude_unset=True) for row in rows]
            for key, rows in result.records.items()
        })
        _save(output / "grounding.json", [
            {"entity": entity, "record_id": record_id, **data}
            for (entity, record_id), data in result.grounding.items()
        ])
        if result.passes.get("results") == "completed":
            _save(output / "comparison.json", _compare(result))
    print(f"{result.passes} | parts: {len(result.parts)} | requests: {sum(p['requests'] for p in result.parts)}")


if __name__ == "__main__":
    main()
