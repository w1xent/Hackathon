"""Plan official RAG dev requests from parsed PDFs without reading gold or calling an LLM."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from core.extract import Extractor, _atomic_write
from core.filter import load_filter
from eval.preflight_solar import plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=Path("data/packs/rag"))
    parser.add_argument("--parsed", type=Path, default=Path("data/parsed/rag/dev"))
    parser.add_argument("--output", type=Path, default=Path("data/reports/role3/rag/preflight.json"))
    args = parser.parse_args()
    extractor = Extractor("rag")
    classifier = load_filter("rag")
    for entity in extractor.models.schema.entities.values():
        with (args.pack / "submission_template" / entity.csv_file).open(encoding="utf-8-sig", newline="") as file:
            if tuple(next(csv.reader(file))) != entity.csv_columns():
                parser.error(f"Official CSV columns changed: {entity.csv_file}")
    pdfs = sorted((args.pack / "dev").glob("*.pdf"))
    articles, missing = {}, []
    for path in pdfs:
        parsed_path = args.parsed / f"{path.stem}.json"
        if not parsed_path.is_file():
            missing.append(path.stem)
            continue
        document = json.loads(parsed_path.read_bytes())
        if (document.get("status") != "success" or document.get("domain") != "rag"
                or document.get("publication_id") != path.stem
                or sha256(path.read_bytes()).hexdigest() != document.get("sha256")):
            missing.append(path.stem)
            continue
        decision = classifier.classify(document)
        stages = plan(extractor, document) if decision.in_scope else {}
        articles[path.stem] = {
            "pages": len(document["pages"]), "ocr_pages": len(document.get("ocr_pages", ())),
            "tables": sum(block["kind"] == "table" for block in document["blocks"]),
            "decision": decision.model_dump(mode="json"),
            "cold_requests_with_empty_prior": sum(len(stage["groups"]) for stage in stages.values()),
            "stages": stages,
        }
    included = sorted((pid for pid, row in articles.items() if row["decision"]["in_scope"]),
                      key=lambda pid: (articles[pid]["pages"], pid))
    text = next((pid for pid in included if not articles[pid]["ocr_pages"]), None)
    scan = next((pid for pid in included if articles[pid]["ocr_pages"]), None)
    summary = {"pdfs": len(pdfs), "parsed": len(articles), "missing": missing, "pilot": {"text": text, "scan": scan},
               "included": included, "articles": articles, "new_requests": 0}
    _atomic_write(args.output, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "articles"}, ensure_ascii=False))
    return int(bool(missing))


if __name__ == "__main__":
    raise SystemExit(main())
