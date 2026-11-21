"""Reproduce the offline diagnostic packet for the Solar and RAG acceptance archives."""

import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cli
from core import adapter
from core.contracts import Article, Decision, Review
from core.extract import Diagnostic, ExtractionResult, Extractor, _Document, _digest
from core.filter import load_filter
from core.models import DomainModels
from core.rag_records import without_topic_table_copies
from core.pipeline import Stages
from core.rules import load_rules
from eval.preflight_solar import plan
from eval.score_extraction import label_key, locator, metric, read_gold, read_json, result_quantity, score_rag, score_solar


REPORT = Path("data/reports/role3")
RAG = REPORT / "rag/acceptance"
SOLAR = REPORT / "solar/priority_handoff/acceptance"
VIEW = SOLAR / "offline-reconciled"
PARSED = Path("data/parsed")
PACKS = Path("data/packs")
PILOT = {
    "solar": {"D002": "short table-rich paper", "D006": "known screening exclusion", "D009": "large paper",
              "D021": "known contradictory measurements; diagnostic control"},
    "rag": {"D008": "held-out native-text paper with tables", "D011": "long held-out native-text paper",
            "D013": "held-out scan", "D016": "known table/figure control"},
}
# PDF source IDs checked against the printed RAG article, independently of the extracted records.
RAG_D016_SOURCES = {
    **{f"R{i:03}": ["p6_f2", "p6_c2"] for i in range(1, 9)},
    **{f"R{i:03}": ["p6_x14"] for i in range(9, 16)},
    "R066": ["p5_x6"], "R067": ["p5_x6", "p5_x9"], "R068": ["p5_x7"], "R069": ["p5_x9"],
    **{f"R{i:03}": ["p5_x10"] for i in range(70, 74)}, "R074": ["p5_x7"],
    **{f"R{i:03}": ["p6_f1", "p6_c1", "p6_x2"] for i in range(75, 78)}, "R078": ["p7_x6"],
}
RAG_D016_PROSE = {"R068": "Optimal cluster count", "R074": "Decomposition runtime"}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def parsed(domain, pid):
    return read_json(PARSED / domain / "dev" / f"{pid}.json")


def replay(pid, document):
    """Use the archived cache replay for the original prompts and reapply table consolidation."""
    archive = read_json(RAG / "cache-replay" / f"{pid}.json")
    if archive["publication_id"] != pid or archive["pdf_sha256"] != document["sha256"]:
        raise ValueError(f"Cached replay refers to a different PDF: {pid}")
    if archive["requests_used"] != 0:
        raise ValueError(f"Expected a zero-request cached replay: {pid}")
    models = DomainModels("rag")
    records = models.validate_records(archive["records"])
    copies = {}
    if records.get("Result"):
        records["Result"], copies = without_topic_table_copies(records["Result"], _Document(document))
        archive["records"]["Result"] = [row.model_dump(mode="json", exclude_unset=True) for row in records["Result"]]
        archive["grounding"] = [row for row in archive["grounding"]
                                if row["entity"] != "Result" or row["record_id"] not in copies]
    original_diagnostics = [Diagnostic(**row) for row in archive["diagnostics"] if row["record_id"] not in copies]
    result = ExtractionResult(
        "rag", pid, archive["status"], records=records, passes=archive["passes"], diagnostics=original_diagnostics,
        links_valid=archive["links_valid"], parts=archive["parts"], unprocessed_blocks=archive["unprocessed_blocks"],
    )
    archive.update(result.processing(archive["passes"]))
    archive["diagnostics"] = [asdict(row) for row in original_diagnostics]
    archive["refinements"] = [asdict(Diagnostic("results", "table_copy", f"Same observation as {target}.", record_id))
                              for record_id, target in copies.items()]
    archive["audit_input"] = "historical_cache_replay"
    return archive


def sources_sent(archive, stage):
    return {identifier for part in [*archive.get("parts", ()), *archive.get("request_log", ())]
            if part["stage"] == stage and part["status"] in {"completed", "cached"}
            for identifier in part.get("source_ids", ())}


def dataset_pass(archive, pid):
    cache = Path(f"data/cache/extract/rag-{pid}-official")
    stages = []
    for part in archive["parts"]:
        if part["stage"] not in {"publication_datasets_tasks", "results"} or part["status"] != "completed":
            continue
        raw = json.loads(read_json(cache / f"{part['key']}.part.json")["raw_response"])
        rows = raw.get("Result", [])
        stages.append({"stage": part["stage"], "part": part["part"], "cache_key": part["key"],
                       "raw_results": len(rows), "raw_results_with_dataset_id": sum(bool(r.get("dataset_id")) for r in rows),
                       "datasets": [r.get("dataset_name") for r in raw.get("Dataset", [])]})
    return stages


def audit_rag(archive, replayed, document):
    expected = read_gold(PACKS / "rag/dev_gold", DomainModels("rag").schema, {"D016"})
    score = score_rag(replayed["records"], expected, replayed["grounding"], [document])
    sent = sources_sent(archive, "results")
    sent_dataset = sources_sent(archive, "publication_datasets_tasks")
    by_id = _Document(document).sources
    rows = []
    for item in score["unmatched_gold"]:
        target = item["gold"]
        ids = RAG_D016_SOURCES.get(target["result_id"], [])
        expected_value = result_quantity(target)
        candidates = [r["result_id"] for r in archive["records"]["Result"]
                      if expected_value is not None and result_quantity(r) == expected_value
                      and set(ids) & set(r["provenance"]["source_block_ids"])]
        prose_candidates = [r["result_id"] for r in archive["records"]["Result"]
                            if r["metric_name"] == RAG_D016_PROSE.get(target["result_id"])
                            and set(ids) & set(r["provenance"]["source_block_ids"])]
        evidence = [{"id": i, "page": by_id[i]["page"], "kind": by_id[i]["kind"],
                     "text": by_id[i].get("text"), "text_pdf": by_id[i].get("text_pdf"),
                     "in_provider_input": i in sent} for i in ids]
        if not item["annotated_extractable"]:
            reason = "annotated_non_extractable"
        elif not ids:
            reason = "source_not_reviewed"
        elif target.get("source_figure"):
            reason = ("figure_and_any_known_text_omitted" if set(ids).isdisjoint(sent) else
                      "figure_evidence_not_aligned")
        elif prose_candidates:
            reason = "prose_metric_alias_and_unit_need_review"
        elif candidates:
            reason = "same_value_and_source_candidate_identity_unresolved"
        elif set(ids).isdisjoint(sent):
            reason = "source_block_not_sent_to_results"
        else:
            reason = "source_sent_no_equal_value_found_on_source"
        rows.append({"gold_id": target["result_id"], "metric": target["metric_name"], "reason": reason,
                     "candidate_result_ids": sorted(set(candidates + prose_candidates)), "sources": evidence})
    return {"raw_stage_counts": dataset_pass(archive, "D016"),
            "dataset_task_scope_available_to_dataset_pass": sorted(sent_dataset & {"p6_x11", "p6_x14", "p6_x16"}),
            "figures": [{"id": key, "sent_to_results": key in sent, "text": by_id[key].get("text"),
                         "text_pdf": by_id[key].get("text_pdf"), "bbox": by_id[key].get("bbox")}
                        for key in ("p5_t1", "p6_f1", "p6_c1", "p6_f2", "p6_c2")],
            "replay_metrics": score["metrics"], "unmatched_gold": rows,
            "unmatched_reasons": dict(Counter(row["reason"] for row in rows))}


def audit_d001(archive, expected):
    registry = archive["records"]["Device"]
    # Five variants are explicitly ordered in Table 1. NiCl2 is resolved from the textual procedure.
    subset = ("D001_DEV001", "device_a6355c8580c2742d6aa5fd43", "device_09543785894e2b0a4d50662c",
              "device_b739d9be9a86336c4ea886fa", "device_d2d2bc7e4c54051f02c9e7d1", "device_288036c04aa3ef315fa2c3c0")
    selected = {label_key(r["device_label"]): r for r in registry if r["device_id"] in subset}
    gold_devices = {r["device_id"]: r for r in expected["Device"]}
    evidence = dict(zip(subset, ({"p5_t1_r1c0"}, {"p5_t1_r2c0"}, {"p5_t1_r3c0"}, {"p5_t1_r4c0"},
                                 {"p5_t1_r5c0"}, {"p3_x1", "p4_c2"}), strict=True))
    layers = []
    for layer in expected["Layer"]:
        identity = label_key(gold_devices[layer["device_id"]]["device_label"])
        device = selected[identity]
        candidates = [r for r in archive["records"]["Layer"] if r["device_id"] == device["device_id"]
                      and r["layer_function"] == layer["layer_function"]]
        status = ("conflicting_contact_in_article" if layer["layer_function"] == "back_contact" else
                  "documented_layer" if len(candidates) == 1 else "layer_candidate_unresolved")
        layers.append({"gold_layer_id": layer["layer_id"], "sample": gold_devices[layer["device_id"]]["device_label"],
                       "candidate_device_id": device["device_id"], "function": layer["layer_function"],
                       "expected_material": layer["layer_material"], "status": status,
                       "device_identity_source_ids": sorted(evidence[device["device_id"]]),
                       "expected_layer_order": layer["layer_order"],
                       "candidates": [{"id": row["layer_id"], "material": row["layer_material"],
                                       "layer_order": row.get("layer_order"),
                                       "source_ids": row["provenance"]["source_block_ids"]} for row in candidates]})
    return {"layers": layers, "by_status": dict(Counter(row["status"] for row in layers)),
            "contact_conflict_source_ids": ["p2_x3", "p3_x3"]}


def audit_d021(archive, original, expected, document):
    score = score_solar(archive["records"], expected, archive["grounding"], [document])
    sent = sources_sent(original, "results")
    rows = []
    for item in score["unmatched_gold"]:
        target = item["gold"]
        value = result_quantity(target)
        same = [r for r in archive["records"]["Result"] if value is not None and result_quantity(r) == value
                and metric(r["metric_name"]) == metric(target["metric_name"])]
        same_page = [r["result_id"] for r in same if str(r.get("source_page") or
                     r["provenance"].get("source_page")) == str(target["source_page"])]
        table = locator(target.get("source_table"))
        labelled_tables = [b for b in document["blocks"] if b["kind"] == "table" and table and
                           locator(b.get("label")) == table and str(b["page"]) == target["source_page"]]
        has_table_input = any(b["block_id"] in sent for b in labelled_tables)
        reason = ("same_metric_value_on_page_scope_unresolved" if same_page else
                  "labelled_table_not_in_input" if labelled_tables and not has_table_input else
                  "same_metric_value_elsewhere_scope_unresolved" if same else "no_equal_metric_value_candidate")
        rows.append({"gold_id": target["result_id"], "reason": reason, "metric": target["metric_name"],
                     "page": target["source_page"], "labelled_table_ids": [b["block_id"] for b in labelled_tables],
                     "same_page_candidate_ids": same_page, "other_candidate_ids": [r["result_id"] for r in same
                                                                                    if r["result_id"] not in same_page]})
    return {"metrics": score["metrics"], "unmatched_gold": rows,
            "unmatched_reasons": dict(Counter(row["reason"] for row in rows))}


def stored_extraction(models, archive):
    return SimpleNamespace(records=models.validate_records(archive["records"]), grounding={
        (row["entity"], row["record_id"]): row for row in archive["grounding"]
    }, refinements=[Diagnostic(**row) for row in archive.get("refinements", ())])


def build(domain, pdf_dir):
    """Exercise the current CLI against the archived, offline extraction reports."""
    models = DomainModels(domain)

    def parse(article):
        return adapter._document(article, parsed(domain, article.publication_id))

    def extract(doc, _decision):
        archive = replay(doc.article.publication_id, doc.parsed)
        processing = {field: archive[field] for field in
                      ("incomplete", "passes", "unprocessed_blocks", "processing_diagnostics", "source_review",
                       "requests_used", "parts")}
        return adapter.extraction_handoff(doc, models.schema, stored_extraction(models, archive), processing)

    return Stages("role3-offline-cached-evidence", parse, lambda doc: Decision(True), extract,
                  lambda _doc, records: Review(records), adapter._normalize, adapter._validate)


def check_cli(output):
    with TemporaryDirectory(dir=output) as scratch, redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
        db = str(Path(scratch) / "audit.sqlite")
        report = output / "cli-outcomes.jsonl"
        args = ["rag", str(PACKS / "rag/dev"), "--db", db]
        run = cli.main(["run", *args, "--pdf", "D002", "--pdf", "D016", "--adapter",
                        "eval.audit_role3_followup:build", "--report", str(report)])
        out = Path(scratch) / "csv"
        d002 = cli.main(["export", *args, "--pdf", "D002", str(out)])
        d016 = cli.main(["export", *args, "--pdf", "D016", str(output / "D016-csv")])
        if run != 1 or d002 != 1 or d016 != 0 or out.exists():
            raise RuntimeError(f"Unexpected run or export result: {run}, {d002}, {d016}. {stderr.getvalue()}")
    (output / "cli-transcript.log").write_text(stdout.getvalue() + stderr.getvalue(), encoding="utf-8")

    original = read_json(RAG / "D002.json")
    partial = read_json(output / "RAG-D002.json")
    complete = read_json(output / "RAG-D016.json")
    with (output / "D016-csv/results.csv").open(encoding="utf-8", newline="") as file:
        exported_ids = {row["result_id"] for row in csv.DictReader(file)}
    disputed = [{"id": row["record_id"], **row["_ground"]} for row in complete["grounding"]
                if row["entity"] == "Result" and row["_ground"]["status"] != "verified"]
    save(output / "role1-contract.json", {
        "D002": {"original_failed_part": next(p for p in original["parts"] if p["status"] == "failed"),
                 "incomplete": partial["incomplete"], "passes": partial["passes"],
                 "unprocessed_blocks": partial["unprocessed_blocks"], "cli_export_exit_code": d002,
                 "reused_parts": sum(x.get("cached", False) for x in partial["parts"])},
        "D016": {"incomplete": complete["incomplete"], "passes": complete["passes"],
                 "unprocessed_blocks": complete["unprocessed_blocks"], "cli_export_exit_code": d016,
                 "exported_results": len(exported_ids), "disputed_results": disputed,
                 "disputed_ids_present_in_csv": sorted(exported_ids & {row["id"] for row in disputed})},
    })


def validator_snapshot(archive, data):
    domain, pid = archive["domain"], archive["publication_id"]
    article = Article(domain, PACKS / domain / "dev" / f"{pid}.pdf")
    document = adapter._document(article, data)
    models = DomainModels(domain)
    records = adapter._records(document, models.schema, stored_extraction(models, archive))
    contexts = list(adapter._validation_input(document, records))
    issues = adapter._validate(document, adapter._normalize(document, records))
    absent = [asdict(issue) for issue in issues if issue.status == "not_evaluable"]
    rules = load_rules(domain)
    return {"rule_context": rules["checks"], "contradiction_context": rules["comparison"]["contradiction_context"],
            "context_by_result": [{"id": r["record_id"], "metric": r["metric_name"], "context": r["context"]}
                                  for r in contexts],
            "not_evaluable_by_rule": dict(Counter(issue["check_name"] for issue in absent)),
            "not_evaluable": absent}


def source_snapshot():
    scan = parsed("rag", "D002")
    native = parsed("rag", "D016")
    paid = read_json(RAG / "D016.json")
    sample = _Document(native).sources
    ids = ("p5_t1", "p5_t1_r1c2", "p5_t1_r1c3", "p6_f1", "p6_c1", "p6_x2", "p6_f2", "p6_c2")
    ocr_table = next(block for block in scan["blocks"] if block["kind"] == "table")
    return {"D002": {"ocr_pages": len(scan["ocr_pages"]), "physical_pages": len(scan["pages"]),
                     "source_types": dict(Counter(block.get("text_source") for block in scan["blocks"])),
                     "sample_ocr_table": {key: ocr_table.get(key) for key in
                                          ("block_id", "page", "source", "text_source", "bbox", "caption_ids")},
                     "sample_cell": ocr_table["cells"][0]},
            "D016": [{**{key: sample[identifier].get(key) for key in
                         ("page", "parent", "kind", "source", "text_source", "bbox", "caption_ids", "text_pdf")},
                      "source_id": identifier, "sent_to_results": identifier in sources_sent(paid, "results")}
                     for identifier in ids]}


def prepare_pilot(output):
    entries = []
    settings = {}
    for domain, ids in PILOT.items():
        extractor = Extractor(domain)
        settings[domain] = {stage.id: {"input_bytes": stage.part_input_bytes or extractor.config.max_input_bytes,
                                      "max_output_tokens": stage.max_output_tokens, "prompt_sha256": _digest(prompt),
                                      "response_schema_sha256": _digest(response.model_json_schema())}
                            for stage, response, prompt in extractor.stages}
        for pid, purpose in ids.items():
            doc = parsed(domain, pid)
            pdf = PACKS / domain / "dev" / f"{pid}.pdf"
            if doc["sha256"] != sha256(pdf.read_bytes()).hexdigest():
                raise ValueError(f"Changed PDF: {pdf}")
            decision = load_filter(domain).classify(doc)
            stages = plan(extractor, doc) if decision.in_scope else {}
            entries.append({"domain": domain, "publication_id": pid, "purpose": purpose,
                            "diagnostic_control": (domain, pid) in {("solar", "D006"), ("solar", "D021"), ("rag", "D016")},
                            "parser_version": doc["parser_version"], "pdf_sha256": doc["sha256"],
                            "pages": len(doc["pages"]), "ocr_pages": len(doc.get("ocr_pages", ())),
                            "tables": sum(b["kind"] == "table" for b in doc["blocks"]),
                            "decision": decision.decision_status,
                            "plan_with_empty_prior": {key: {"parts": len(value["groups"]), "omitted": value["omitted"]}
                                                      for key, value in stages.items()}})
    save(output / "pilot-proposal.json", {"gold_used_for_selection": False, "model": "gpt-6-astra",
                                         "new_requests": 0, "stage_settings": settings, "articles": entries})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT / "offline_followup")
    output = parser.parse_args().output
    prepare_pilot(output)
    save(output / "role2-sources.json", source_snapshot())
    for pid in ("D002", "D016"):
        data = parsed("rag", pid)
        cached = replay(pid, data)
        save(output / f"RAG-{pid}.json", cached)
        if pid == "D016":
            save(output / "RAG-D016-gaps.json", audit_rag(read_json(RAG / f"{pid}.json"), cached, data))
            save(output / "RAG-D016-validator.json", validator_snapshot(cached, data))
    for pid in ("D001", "D021"):
        current = read_json(VIEW / f"{pid}.json")
        expected = read_gold(PACKS / "solar/dev_gold", DomainModels("solar").schema, {pid})
        data = parsed("solar", pid)
        result = audit_d001(current, expected) if pid == "D001" else audit_d021(
            current, read_json(SOLAR / "completed/D021.json"), expected, data,
        )
        save(output / f"Solar-{pid}-gaps.json", result)
        if pid == "D021":
            save(output / "Solar-D021-validator.json", validator_snapshot(current, data))
    check_cli(output)


if __name__ == "__main__":
    main()
