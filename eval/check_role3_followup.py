"""Prepare source-checked diagnostic input and offline plans for the lead's controls."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from core.extract import ExtractionResult, Extractor, _Document, _atomic_write
from core.llm import LLMClient
from core.models import DOMAINS_DIR
from eval.preflight_solar import plan
from eval.score_extraction import read_json


OUTPUT = Path("data/reports/role3/team-lead-followup")
D021_PDF = "3968b5e6c80ec3a90fbd54360bf9a329034b3fe2278b87e7a73a167ce31645f9"


def save(path, value):
    _atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def load_article(domain, pid):
    parsed = read_json(Path(f"data/parsed/{domain}/dev/{pid}.json"))
    pdf = Path(f"data/packs/{domain}/dev/{pid}.pdf")
    if sha256(pdf.read_bytes()).hexdigest() != parsed["sha256"]:
        raise ValueError(f"Parsed PDF differs from {pdf}")
    return parsed


def reviewed_d021(parsed):
    if parsed["sha256"] != D021_PDF:
        raise ValueError("The visual review belongs to a different RAG D021 PDF")
    blocks = []
    for block in parsed["blocks"]:
        if block["block_id"] == "p11_t1" and block["page"] == 11 and block["kind"] == "table":
            block = {**block, "label": "Table 1", "reviewed_context": (
                "Visually checked against physical PDF page 11. Table 1 compares ROC-AUC in section 4.1. "
                "Printed rows: TRUE, SQuAD, PubmedQA. Printed columns, after Dataset: Deepchecks Grounded in Context; "
                "RAGAS Faithfulness (GPT-4o); Langsmith Answer Faithfulness (GPT-4o). "
                "Some OCR cells span multiple printed rows. Use a cell only when its row and column are unambiguous. "
                "This reviewed context is a locator and does not provide a quotable numeric value.")}
        blocks.append(block)
    if not any(block.get("reviewed_context") for block in blocks):
        raise ValueError("RAG D021 Table 1 was not found in the source parse")
    return {**parsed, "blocks": blocks}


def solar_profile(output):
    source = DOMAINS_DIR / "solar"
    root = output / "d005-domains"
    target = root / "solar"
    config = yaml.safe_load((source / "extract.yaml").read_text(encoding="utf-8"))
    stage = next(stage for stage in config["passes"] if stage["id"] == "results")
    stage["table_rows_per_part"] = 2
    stage["exclude_table_terms"] = [r"(?s)\A(?!.*\b(?:pce|voc|jsc|fill factor)\b)(?=.*λ\s*max)(?=.*homo)"]
    for name in ("schema.yaml", "filter.yaml", *(f"prompts/{stage['prompt']}" for stage in config["passes"])):
        _atomic_write(target / name, (source / name).read_text(encoding="utf-8"))
    _atomic_write(target / "extract.yaml", yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    return root


def parts_with(stage, source):
    return [i for i, part in enumerate(stage["groups"], 1) if source in part["source_ids"]]


def check_solar_d021():
    source = Path("data/reports/role3/solar/priority_handoff/acceptance/offline-reconciled/D021.json")
    archive = read_json(source)
    devices = {d["device_id"]: d for d in archive["records"]["Device"]}
    expected = (("pce", 5.25, "p12_x1"), ("pce", 3.85, "p13_t1_r5c4"), ("ff", 42.2, "p13_t1_r5c3"))
    matches = []
    for metric, value, source_id in expected:
        rows = [row for row in archive["records"]["Result"] if row["metric_name"].casefold() == metric
                and row.get("metric_value") == value and row.get("aggregation") == "champion"
                and source_id in row["provenance"]["source_block_ids"]
                and devices.get(row.get("device_id"), {}).get("device_label", "").casefold() == "b4"]
        scopes = {(row.get("device_id"), row.get("measurement_id")) for row in rows}
        if len(scopes) != 1 or not rows[0].get("measurement_id"):
            raise ValueError(f"Missing or ambiguous Solar D021 B4 evidence: {metric} {value}")
        best = max(rows, key=lambda row: len(row["provenance"]["source_block_ids"]))
        matches.append({**best, "checked_source_id": source_id, "other_archived_mentions": [
            row["result_id"] for row in rows if row is not best
        ]})
    if matches[0]["measurement_id"] == matches[1]["measurement_id"] or any(
        row["metric_name"].casefold() == "pce" and row.get("metric_value") == 42.2
        for row in archive["records"]["Result"]
    ):
        raise ValueError("Solar D021 collapsed the measurement scopes or labelled FF as PCE")
    return {"archive": str(source), "checks": matches}


def simulate_rag_recovery(parsed, output):
    """Exercise the actual PDF partitions with mock responses and one malformed middle reply."""
    pid = parsed["publication_id"]
    with TemporaryDirectory(dir=output) as cache:
        extractor = Extractor("rag", cache_dir=Path(cache))
        stage, model, prompt = extractor.stages[-1]
        instructions, payload = extractor._stage_request(stage, prompt, pid, {})
        failing = True
        calls = []

        def respond(_model, messages, _schema, _options):
            calls.append(json.loads(messages[-1]["content"])["blocks"][0]["block_id"])
            return '{"Result":[' if failing and len(calls) == 2 else '{"Result":[]}'

        llm = LLMClient("offline-fixture", respond)
        document = _Document(parsed)

        def extract():
            result = ExtractionResult("rag", pid, "completed", links_valid=True)
            extractor._extract_parts(parsed, document, stage, model, instructions, payload, result, llm, None, None)
            return result

        first = extract()
        failing = False
        calls.clear()
        resumed = extract()
        if (first.parts[1].get("error") != "invalid_json" or first.parts[2]["status"] != "completed"
                or not first.incomplete or resumed.incomplete or resumed.requests_used != 1):
            raise ValueError(f"RAG {pid} did not recover only the failed part")
        return {"source": "real PDF partitioning with simulated responses", "paid_requests": 0,
                "first": first.processing([stage.id]), "resume": resumed.processing([stage.id])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output
    rag, solar = Extractor("rag"), Extractor("solar")
    d021 = reviewed_d021(load_article("rag", "D021"))
    save(output / "RAG-D021-reviewed.json", d021)
    d021_plan = plan(rag, d021)
    for stage, required in {"results": ("p11_t1", "p11_t1_r1c1", "p11_t1_r1c2", "p11_t1_r1c3"),
                            "configurations": ("p11_x1", "p11_t1_r0c2", "p12_x11", "p13_t1")}.items():
        if missing := [source for source in required if not parts_with(d021_plan[stage], source)]:
            raise ValueError(f"RAG D021 {stage} is missing {missing}")
    d016 = load_article("rag", "D016")
    d010 = load_article("rag", "D010")
    d016_plan = plan(rag, d016)
    for bundle in (("p5_t1", "p5_c1"), ("p6_f1", "p6_c1", "p6_x2"), ("p6_f2", "p6_c2", "p6_x14")):
        if not set.intersection(*(set(parts_with(d016_plan["results"], source)) for source in bundle)):
            raise ValueError(f"D016 split or omitted evidence: {bundle}")
    d005 = load_article("solar", "D005")
    default = plan(solar, d005)
    reduced = plan(Extractor("solar", domains_dir=solar_profile(output)), d005)
    if (not parts_with(reduced["publication_materials"], "p4_t1")
            or parts_with(reduced["results"], "p4_t1")):
        raise ValueError("Solar D005 must send the spectroscopy table only to the materials pass")
    table = next(b for b in d005["blocks"] if b["block_id"] == "p6_t1")
    slices = [group for group in reduced["results"]["groups"] if table["block_id"] in group["source_ids"]]
    expected = {cell["cell_id"] for cell in table["cells"]}
    if len(slices) < 2 or expected - {source for group in slices for source in group["source_ids"]}:
        raise ValueError("Solar D005 slices did not retain all original cell IDs")
    if any(not {"p6_c2", "p6_t1_r0c0", "p6_t1_r0c5"} <= set(group["source_ids"]) for group in slices):
        raise ValueError("Solar D005 slice lost the caption or table headers")
    plans = {"requests_sent": 0, "RAG-D021": d021_plan, "RAG-D016": d016_plan,
             "RAG-D010": plan(rag, d010), "Solar-D005": {"default": default, "bounded_rows": reduced},
             "Solar-D021": check_solar_d021()}
    save(output / "input-plans.json", plans)
    save(output / "mock-resume.json", {"D016": simulate_rag_recovery(d016, output),
                                       "D010": simulate_rag_recovery(d010, output)})
    print("D005 table request bytes", [group["input_bytes"] for group in default["results"]["groups"]
                                      if table["block_id"] in group["source_ids"]], "->", [g["input_bytes"] for g in slices])
    print("Verified D005, D010, D016 and D021 inputs without inference")


if __name__ == "__main__":
    main()
