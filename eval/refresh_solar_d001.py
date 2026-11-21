"""Refresh Solar D001's first two passes and replay the guarded paid archive."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

from core.extract import Extractor, LocalResponse, _Document, _digest
from core.filter import load_filter
from core.llm import GenerationOptions, LLMClient, create_client
from eval.continue_solar_d001 import ARCHIVE, REPORT, _legacy_responses, _read, _save


MODEL = "gpt-6-astra"
IDENTITY_FIELDS = {
    "Material": ("material_id", "material_name_raw", "formula_normalized", "additives"),
    "Device": ("device_id", "device_label", "device_role", "device_type", "architecture", "absorber_material_id"),
}
CAPS = {"publication_materials": GenerationOptions(max_tokens=6144),
        "devices_layers": GenerationOptions(max_tokens=12288)}


def previous_identities(snapshots):
    return {entity: [{name: row[name] for name in names if row.get(name) is not None}
                     for row in snapshots[entity]] for entity, names in IDENTITY_FIELDS.items()}


def load_replay(parsed):
    """Validate archive origin and dependencies before reusing observation IDs."""
    baseline = _read(REPORT / "resume-gpt-6-astra" / "parsed_summary.json")
    if (parsed["domain"], parsed["publication_id"]) != ("solar", "D001") or (
        parsed["sha256"], parsed["text_version"]
    ) != (baseline["pdf_sha256"], baseline["text_version"]):
        raise ValueError("The parsed PDF or text version differs from the original paid archive.")
    snapshots = _read(REPORT / "chunked" / "records.json")
    run = _read(REPORT / "chunked" / "run.json")
    if run["model"] != MODEL or run["passes"]["results"] != "completed":
        raise ValueError("Expected the completed GPT 6 Astra result archive.")
    document = _Document(parsed)
    allowed = set()
    for part in run["parts"]:
        cached = _read(ARCHIVE / f"{part['key']}.part.json")
        if cached["model"] != MODEL or cached["key"] != part["key"] or cached["block_ids"] != part["block_ids"]:
            raise ValueError("A cached Result part does not match the manifest.")
        if len(json.loads(cached["raw_response"])["Result"]) != part["row_count"]:
            raise ValueError("A cached Result answer differs from its recorded row count.")
        for block_id in part["block_ids"]:
            block = document.blocks[block_id]
            allowed.update((block_id, *block.get("caption_ids", ())))
            allowed.update(cell["cell_id"] for cell in block.get("cells", ()))
    rows = snapshots["Result"]
    if len(rows) != sum(part["row_count"] for part in run["parts"]) or any(
        set(row.get("provenance", {}).get("source_block_ids", ())) - allowed for row in rows
    ):
        raise ValueError("Cached Results do not match the recorded row count and source scope.")
    required = previous_identities(snapshots)
    original = _legacy_responses()
    downstream = {
        "measurements": replace(original["measurements"], required_prior={"Device": required["Device"]}),
        "results": LocalResponse(json.dumps({"Result": rows}, ensure_ascii=False),
                                 _digest([part["key"] for part in run["parts"]]), frozenset(allowed), required),
    }
    return original, downstream, required


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--max-requests", type=int, default=0)
    parser.add_argument("--parsed", type=Path, default=Path("data/parsed/solar/dev/D001.json"))
    parser.add_argument("--output", type=Path, default=REPORT.parent / "final_preflight" / "D001-replay.json")
    args = parser.parse_args()
    if args.max_requests < 0 or bool(args.max_requests) != args.run:
        parser.error("Offline replay uses zero requests. A refresh requires --run and an explicit positive budget.")
    parsed = _read(args.parsed)
    decision = load_filter("solar").classify(parsed)
    original, downstream, identities = load_replay(parsed)
    local = downstream if args.run else {**original, **downstream}
    if args.run:
        client = create_client("kie")
        if client.model != MODEL:
            raise ValueError(f"Set KIE_MODEL={MODEL} to refresh this archive.")
    else:
        def forbid_transport(*_):
            raise AssertionError("Offline replay attempted an API call")
        client = LLMClient(MODEL, forbid_transport)
    extractor = Extractor("solar", cache_dir=ARCHIVE / "refresh-first-two",
                          cache_namespace="solar-d001-refresh-first-two")
    result = extractor.extract(parsed, decision, client, max_requests=args.max_requests,
                               local_responses=local, identity_reference=identities, pass_options=CAPS,
                               verify_pdf=True, stop_on_llm_error=True)
    records = {name: [row.model_dump(mode="json", exclude_unset=True) for row in rows]
               for name, rows in result.records.items()}
    _save(args.output, {
        "domain": "solar", "publication_id": "D001", "model": MODEL, "status": result.status,
        "requests_used": result.requests_used, "passes": result.passes, "links_valid": result.links_valid,
        "incomplete": result.incomplete, "unprocessed_blocks": result.unprocessed_blocks,
        "parts": result.parts, "request_log": result.request_log,
        "diagnostics": [asdict(item) for item in result.diagnostics], "records": records,
        "grounding": [{"entity": entity, "record_id": key, "publication_id": "D001", **value}
                      for (entity, key), value in result.grounding.items()],
    })
    print(result.passes, result.requests_used, result.links_valid)
    return int(any(status.startswith("failed") for status in result.passes.values()))


if __name__ == "__main__":
    raise SystemExit(main())
