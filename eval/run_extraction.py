"""Run or resume extraction of already-parsed articles with a total request budget."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from core.extract import Extractor, _atomic_write
from core.filter import load_filter, load_reviews, resolve_review
from core.llm import GenerationOptions, create_client


def run_document(extractor, classifier, parsed, llm, *, budget, options, pass_options=None,
                 review=None, verify_pdf=True):
    automatic = classifier.classify(parsed)
    decision = resolve_review(parsed, automatic, **review) if review is not None else automatic
    result = extractor.extract(parsed, decision, llm, options=options, pass_options=pass_options, max_requests=budget,
                               verify_pdf=verify_pdf, stop_on_llm_error=True)
    return {
        "domain": result.domain, "publication_id": result.publication_id, "status": result.status,
        "model": llm.model, "decision": decision.model_dump(mode="json"),
        "automatic_decision": automatic.model_dump(mode="json"),
        "requests_used": result.requests_used,
        "passes": {spec.id: result.passes.get(spec.id, "not_started") for spec, _, _ in extractor.stages},
        "parts": result.parts, "diagnostics": [asdict(item) for item in result.diagnostics],
        "refinements": [asdict(item) for item in result.refinements],
        "links_valid": result.links_valid,
        "records": {name: [row.model_dump(mode="json", exclude_unset=True) for row in rows]
                    for name, rows in result.records.items()},
        "grounding": [{"entity": entity, "record_id": key, "publication_id": result.publication_id, **data}
                      for (entity, key), data in result.grounding.items()],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", required=True, choices=["solar", "rag"])
    parser.add_argument("--parsed", required=True, nargs="+", type=Path)
    parser.add_argument("--provider", required=True, choices=["kie", "mock"])
    parser.add_argument("--model")
    parser.add_argument("--max-requests", type=int, default=0)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--pass-max-tokens", action="append", default=[], metavar="PASS=TOKENS")
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args()
    if args.max_requests < 0 or args.max_output_tokens <= 0:
        parser.error("Use a nonnegative request budget and a positive output token limit")
    docs = [json.loads(path.read_bytes()) for path in args.parsed]
    ids = [doc["publication_id"] for doc in docs]
    if len(set(ids)) != len(ids) or any(not isinstance(pid, str) or not pid.isascii()
                                      or not pid.replace("-", "").replace("_", "").isalnum() for pid in ids):
        parser.error("Publication IDs must be distinct and safe as filenames")
    if any(doc.get("domain", args.domain) != args.domain for doc in docs):
        parser.error("All parsed documents must belong to the selected domain")
    try:
        reviews = load_reviews(args.reviews) if args.reviews else {}
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if reviews.keys() - set(ids):
        parser.error("Reviews must be keyed by IDs of the submitted publications")
    classifier, llm = load_filter(args.domain), create_client(args.provider, model=args.model)
    extractor = Extractor(args.domain, cache_dir=args.cache_dir, cache_namespace=f"benchmark-{args.provider}")
    options = GenerationOptions(max_tokens=args.max_output_tokens)
    stage_ids = {spec.id for spec, _, _ in extractor.stages}
    pass_options = {}
    for override in args.pass_max_tokens:
        stage, _, tokens = override.partition("=")
        if stage not in stage_ids or stage in pass_options or not tokens.isascii() or not tokens.isdecimal() or int(tokens) == 0:
            parser.error("Each --pass-max-tokens must name a different existing pass and a positive limit")
        pass_options[stage] = GenerationOptions(max_tokens=int(tokens))
    remaining = args.max_requests
    for doc in docs:
        pid = doc["publication_id"]
        result = run_document(extractor, classifier, doc, llm, budget=remaining,
                              options=options, pass_options=pass_options, review=reviews.get(pid))
        remaining -= result["requests_used"]
        _atomic_write(args.output / f"{pid}.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(f"{pid} {result['status']} · {result['requests_used']} new requests", flush=True)
        if "failed" in result["passes"].values() or "failed_validation" in result["passes"].values() or any(
            part["status"] == "failed" for part in result["parts"]
        ):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
