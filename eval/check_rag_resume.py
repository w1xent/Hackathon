"""Verify D016 inputs and reconstruct the original D002 request plan without network access."""

import argparse
import json
from pathlib import Path
import re
import subprocess

import yaml

from core.extract import ExtractionResult, Extractor, _atomic_write
from core.filter import load_filter
from core.llm import create_client
from eval.preflight_solar import plan
from eval.run_extraction import check_resume, run_document
from eval.score_extraction import read_json


ACCEPTANCE = Path("data/reports/role3/rag/acceptance")
PARSED = Path("data/parsed/rag/dev")
CACHE = Path("data/cache/extract/rag-D002-official")
ORIGINAL_CONFIG = "f8a962aba4dabed8c4e72194073a31ac1803955c"
D016_SOURCES = {
    "publication_datasets_tasks": ("p6_x7", "p6_x11", "p6_x14", "p6_x16"),
    "results": ("p6_f1", "p6_c1", "p6_x2", "p6_f2", "p6_c2", "p6_x14"),
}


def save(path, data):
    _atomic_write(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def original_profile(output, git):
    """Recover the versioned schema and prompts; preserve the historical table ranking and split strategy."""
    root = output / "domains"
    domain = root / "rag"

    def read_versioned(path):
        return subprocess.check_output([git, "show", f"{ORIGINAL_CONFIG}:domains/rag/{path}"]).decode("utf-8")

    config = yaml.safe_load(read_versioned("extract.yaml"))
    for stage in config["passes"]:
        stage["part_selection"] = "context"
        name = stage["prompt"]
        if not re.fullmatch(r"[a-z][a-z0-9_]*\.md", name):
            raise ValueError(f"Invalid prompt path in the original configuration: {name!r}")
        _atomic_write(domain / "prompts" / name, read_versioned(f"prompts/{name}"))
    for name in ("schema.yaml", "filter.yaml"):
        _atomic_write(domain / name, read_versioned(name))
    _atomic_write(domain / "extract.yaml", yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    return root


def verify_d002(output, git):
    original = read_json(ACCEPTANCE / "D002.json")
    parsed = read_json(PARSED / "D002.json")
    if parsed["sha256"] != original["pdf_sha256"] or parsed["parser_version"] != original["parser_version"]:
        raise ValueError("Use the original parsed D002 and parser version before resuming")
    finished = [part["key"] for part in original["parts"] if part["status"] in {"cached", "completed"}]
    failed = next(part for part in original["parts"] if part["status"] == "failed")
    contract = {"original_failed_part": failed, "reused_parts": len(finished)}
    domains = original_profile(output, git)
    extractor = Extractor("rag", domains_dir=domains, cache_dir=CACHE, cache_namespace=original["cache_namespace"])
    client = create_client("kie", model=original["model"], offline=True)
    report = run_document(extractor, load_filter("rag", domains_dir=domains), parsed, client,
                          budget=0, options=None, verify_pdf=False)
    check_resume(report, contract)
    cached = [part["key"] for part in report["parts"] if part["status"] == "cached"]
    if report["requests_used"] or cached != finished or report["configuration"] != original["configuration"]:
        raise ValueError("The original successful parts or effective stage settings changed")
    save(output / "resume-contract.json", {"D002": contract})
    save(output / "D002-preview.json", report)
    return {"cached_parts": len(cached), "next_stage": failed["stage"], "next_part": failed["part"],
            "key": failed["key"], "pending_parts_planned": sum(p["status"] == "pending" for p in report["parts"]),
            "results_planned": report["passes"]["results"] != "not_started", "requests": report["requests_used"]}


def verify_d016(output):
    parsed = read_json(PARSED / "D016.json")
    original = read_json(ACCEPTANCE / "D016.json")
    if parsed["sha256"] != original["pdf_sha256"]:
        raise ValueError("The archived D016 registries refer to a different PDF")
    extractor = Extractor("rag")
    entities = {name: rows for name, rows in original["records"].items() if name != "Result"}
    records = extractor.models.validate_records(entities)
    archived = ExtractionResult("rag", "D016", "completed", records=records)
    result = {}
    for basis, stages in (("empty_prior", plan(extractor, parsed)),
                          ("archived_prior", plan(extractor, parsed, prior=extractor._prior(archived), records=records))):
        result[basis] = {}
        for stage, identifiers in D016_SOURCES.items():
            groups = stages[stage]["groups"]
            selected = {identifier: [i for i, group in enumerate(groups, 1) if identifier in group["source_ids"]]
                        for identifier in identifiers}
            if missing := [identifier for identifier, parts in selected.items() if not parts]:
                raise ValueError(f"D016 missing {stage} sources with {basis}: {', '.join(missing)}")
            if stage == "results":
                for related in (("p6_f1", "p6_c1", "p6_x2"), ("p6_f2", "p6_c2", "p6_x14")):
                    if not set.intersection(*(set(selected[identifier]) for identifier in related)):
                        raise ValueError(f"D016 figure evidence was split with {basis}: {', '.join(related)}")
            result[basis][stage] = {"parts": len(groups), "source_parts": selected}
    save(output / "D016-inputs.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ACCEPTANCE / "input-verification")
    parser.add_argument("--git", default="git", help="Full path to git.exe if Git is not on PATH")
    args = parser.parse_args()
    print(json.dumps({"D016": verify_d016(args.output), "D002": verify_d002(args.output, args.git)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
