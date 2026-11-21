"""Inspect Solar dev request plans without a model or gold inputs."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

from core.extract import ExtractionResult, Extractor, _Document, _json
from core.filter import load_filter
from eval.continue_solar_d001 import REPORT, _read, _save
from eval.refresh_solar_d001 import previous_identities


PACK = Path("data/packs/solar")
PARSED = Path("data/parsed/solar/dev")
OUTPUT = REPORT.parent / "final_preflight"


def source_ids(blocks):
    return {node[key] for block in blocks for collection, key in (
        ([block], "block_id"), (block.get("cells", ()), "cell_id"), (block.get("captions", ()), "block_id"),
    ) for node in collection}


def plan(extractor, parsed, *, prior=None, identities=None, records=None):
    document = _Document(parsed)
    stages = {}
    previous = {}
    for spec, response, prompt in extractor.stages:
        instructions, request = extractor._stage_request(
            spec, prompt, parsed["publication_id"], extractor._request_prior(spec, previous, records), identities,
        )
        omitted = []
        blocks, _, overflow = extractor._stage_context(
            document, spec, response.model_json_schema(), instructions, request, omitted,
        )
        if overflow or any(extractor._table_over_limit(block, spec) for block in blocks):
            instructions, request = extractor._part_inputs(spec, instructions, request)
            groups, omitted = extractor._part_requests(document, spec, response, instructions, request)
        else:
            groups = [blocks] if blocks else []
        stages[spec.id] = {"omitted": omitted, "groups": [
            {"block_ids": [block["block_id"] for block in group],
             "source_ids": sorted(source_ids(group)),
             "input_bytes": len((instructions + _json({**request, "blocks": group})
                                 + _json(response.model_json_schema())).encode("utf-8"))}
            for group in groups
        ]}
        if prior:
            previous = {**previous, **{entity: prior[entity] for entity in spec.entities if entity in prior}}
    return stages


def percentage_locations(parsed, plans):
    entries = []
    for block in parsed["blocks"]:
        for node in (block, *block.get("cells", ())):
            value = " ".join((node.get("text") or "", node.get("text_pdf") or ""))
            for candidate in ("5.25", "3.85", "42.2"):
                if re.search(r"(?<!\d)" + candidate.replace(".", "[.,]") + r"(?!\d)", value):
                    key = node.get("cell_id") or node["block_id"]
                    entries.append({"value": candidate, "source_id": key, "page": block["page"],
                                    "kind": block["kind"], "result_parts": [
                                        index for index, group in enumerate(plans["results"]["groups"], 1)
                                        if key in group["source_ids"]
                                    ]})
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    pdfs = sorted((PACK / "dev").glob("*.pdf"))
    extractor, classifier = Extractor("solar"), load_filter("solar")
    reports = {}
    missing = []
    for path in pdfs:
        parsed_file = PARSED / f"{path.stem}.json"
        if not parsed_file.is_file():
            missing.append(path.stem)
            continue
        parsed = _read(parsed_file)
        if parsed.get("status") != "success" or parsed.get("sha256") != sha256(path.read_bytes()).hexdigest():
            missing.append(path.stem)
            continue
        decision = classifier.classify(parsed)
        prior = identities = None
        if path.stem == "D001":
            archive = _read(REPORT / "chunked" / "records.json")
            identities = previous_identities(archive)
            cached = ExtractionResult("solar", path.stem, "completed", records={
                name: [extractor.models.validate_record(name, row) for row in rows] for name, rows in archive.items()
            })
            prior = extractor._prior(cached)
        stages = plan(extractor, parsed, prior=prior, identities=identities)
        info = reports[path.stem] = {
            "decision": decision.model_dump(mode="json"), "pages": len(parsed["pages"]),
            "blocks": len(parsed["blocks"]), "tables": sum(b["kind"] == "table" for b in parsed["blocks"]),
            "prior_basis": "archived D001 entities" if prior else "empty prior; limits can change after extraction",
            "estimated_requests": sum(len(item["groups"]) for item in stages.values()), "stages": stages,
        }
        if path.stem == "D001":
            expected = {cell["cell_id"] for block in parsed["blocks"] if block["block_id"] == "p5_t1"
                        for cell in block["cells"]}
            info["priority_table"] = {key: len(expected & {
                source for group in stages[key]["groups"] for source in group["source_ids"]
            }) for key in ("publication_materials", "devices_layers")}
        elif path.stem == "D021":
            info["pce_sources"] = percentage_locations(parsed, stages)
    with (PACK / "dev_gold" / "publications.csv").open(encoding="utf-8-sig", newline="") as file:
        gold = {row["publication_id"]: row["in_scope"] for row in csv.DictReader(file)}
    included = [key for key, value in reports.items() if value["decision"]["in_scope"] is True]
    statuses = {status: [key for key, value in reports.items() if value["decision"]["decision_status"] == status]
                for status in ("included", "excluded", "needs_review")}
    parts = sum(len(reports[key]["stages"]["results"]["groups"]) for key in included)
    usage = [part["usage"]["credits_consumed"] for part in _read(REPORT / "chunked" / "run.json")["parts"]]
    result = {"dev_pdfs": len(pdfs), "gold_csv": len(list((PACK / "dev_gold").glob("*.csv"))),
              "available_parse": len(reports), "missing": missing,
              "statuses": statuses, "articles": reports, "scope_gold": gold,
              "cold_request_estimate": sum(reports[key]["estimated_requests"] for key in included),
              "result_parts": parts, "observed_d001_credits_per_result_part": usage,
              "estimated_result_credits_at_d001_mean": round(parts * sum(usage) / len(usage), 2)}
    _save(args.output / "solar_dev.json", result)
    _save(args.output / "D021-context.json", reports.get("D021", {}))
    _save(args.output / "D001-context.json", reports.get("D001", {}))
    print(json.dumps({key: value for key, value in result.items() if key not in {"articles", "scope_gold"}}))
    return int(bool(missing))


if __name__ == "__main__":
    raise SystemExit(main())
