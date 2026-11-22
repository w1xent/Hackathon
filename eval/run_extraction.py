"""Run or resume extraction of already-parsed articles with a total request budget."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from core.extract import Extractor, _atomic_write, _digest
from core.filehash import sha256_file
from core.filter import load_filter, load_reviews, resolve_review
from core.llm import GenerationOptions, LLMError, create_client
from core.models import DOMAINS_DIR


def run_document(extractor, classifier, parsed, llm, *, budget, options, pass_options=None,
                 review=None, verify_pdf=True, persist=None, max_gateway_retries=None):
    automatic = classifier.classify(parsed)
    decision = resolve_review(parsed, automatic, **review) if review is not None else automatic
    result = extractor.extract(parsed, decision, llm, options=options, pass_options=pass_options, max_requests=budget,
                               verify_pdf=verify_pdf, stop_on_llm_error=True,
                               max_gateway_retries=max_gateway_retries)
    processing = result.processing(spec.id for spec, _, _ in extractor.stages)
    configuration = {}
    for spec, response, prompt in extractor.stages:
        effective = (pass_options or {}).get(spec.id, options)
        if effective is None and spec.max_output_tokens is not None:
            effective = GenerationOptions(max_tokens=spec.max_output_tokens)
        configuration[spec.id] = {
            "input_bytes": spec.part_input_bytes or extractor.config.max_input_bytes,
            "max_output_tokens": llm.generation_options(effective).max_tokens,
            "prompt_sha256": _digest(prompt), "schema_sha256": _digest(response.model_json_schema()),
        }
    report = {
        "domain": result.domain, "publication_id": result.publication_id, "status": result.status,
        "model": llm.model, "decision": decision.model_dump(mode="json"),
        "automatic_decision": automatic.model_dump(mode="json"),
        **processing,
        "request_log": result.request_log,
        "configuration": configuration, "cache_namespace": extractor.cache_namespace,
        "parser_version": parsed.get("parser_version"), "pdf_sha256": parsed.get("sha256"),
        "pdf_type": "scan_or_mixed" if parsed.get("ocr_pages") else
                    "tables" if any(block["kind"] == "table" for block in parsed["blocks"]) else "text",
        "diagnostics": [asdict(item) for item in result.diagnostics],
        "refinements": [asdict(item) for item in result.refinements],
        "links_valid": result.links_valid,
        "records": {name: [row.model_dump(mode="json", exclude_unset=True) for row in rows]
                    for name, rows in result.records.items()},
        "grounding": [{"entity": entity, "record_id": key, "publication_id": result.publication_id, **data}
                      for (entity, key), data in result.grounding.items()],
    }
    if persist is not None:
        report["sqlite"] = persist(parsed, decision, result, processing)
    return report


def check_resume(report, contract):
    expected = contract["original_failed_part"]
    cached = sum(part["status"] == "cached" for part in report["parts"])
    first = next((part for part in report["parts"] if part["status"] != "cached"), {})
    if (cached != contract["reused_parts"] or first.get("status") != "pending"
            or any(first.get(key) != expected[key] for key in ("stage", "part", "key"))):
        raise ValueError(
            f"Resume cache mismatch: expected {contract['reused_parts']} cached parts and "
            f"{expected['stage']}/{expected['part']} ({expected['key']}); found {cached} and "
            f"{first.get('stage')}/{first.get('part')} ({first.get('key')}). No requests were sent."
        )


def _persist(path, extractor, llm, options, pass_options):
    from core.adapter import _document, assembled_stages, extraction_handoff, screen_document
    from core.bibliography import extract as bibliography
    from core.contracts import Article
    from core.pipeline import process_article
    from core.store import Store

    version = "benchmark/" + _digest({
        "namespace": extractor.cache_namespace, "model": llm.model,
        "options": options.model_dump(mode="json") if options is not None else None,
        "pass_options": {name: item.model_dump(mode="json") for name, item in pass_options.items()},
        "config": extractor.config.model_dump(mode="json"),
        "stages": [(spec.id, response.model_json_schema(), prompt) for spec, response, prompt in extractor.stages],
    })

    def save(parsed, decision, result, processing):
        article = Article(extractor.domain, Path(parsed["pdf"]))
        if sha256_file(article.path) != parsed["sha256"]:
            raise ValueError(f"{article.publication_id}: PDF changed after extraction")
        stages = assembled_stages(version, lambda item: _document(item, parsed),
                                  lambda doc: screen_document(doc, decision, bibliography),
                                  lambda doc, _: extraction_handoff(doc, extractor.models.schema, result, processing))
        with Store(path) as store:
            return asdict(process_article(article, stages, store))

    return save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", required=True, choices=["solar", "rag"])
    parser.add_argument("--parsed", required=True, nargs="+", type=Path)
    parser.add_argument("--provider", required=True, choices=["kie", "mock"])
    parser.add_argument("--model")
    parser.add_argument("--max-requests", type=int, default=0)
    parser.add_argument("--max-gateway-retries", type=int, help="Cap transient retries per article within the request budget.")
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument("--pass-max-tokens", action="append", default=[], metavar="PASS=TOKENS")
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--cache-namespace", help="Keep the exact namespace used to populate the cache.")
    parser.add_argument("--domains-dir", type=Path, default=DOMAINS_DIR, help="Use the original domain configuration.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--resume-contract", type=Path, help="Verify previous cached parts and next request key offline.")
    parser.add_argument("--pdf-dir", type=Path, help="Match parsed PDF hashes against files in this directory.")
    parser.add_argument("--db", type=Path, help="Persist the same run in SQLite for cli status and export.")
    args = parser.parse_args()
    if args.max_requests < 0 or (args.max_output_tokens is not None and args.max_output_tokens <= 0):
        parser.error("Use a nonnegative request budget and a positive output token limit")
    if args.max_gateway_retries is not None and args.max_gateway_retries < 0:
        parser.error("Use a nonnegative gateway retry limit")
    docs = [json.loads(path.read_bytes()) for path in args.parsed]
    from core.charts import enrich as read_charts
    for doc in docs:
        read_charts(doc, domain=args.domain)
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
    if args.resume_contract and len(docs) != 1:
        parser.error("--resume-contract requires exactly one parsed publication")
    try:
        if args.pdf_dir or args.db:
            for doc in docs:
                pdf = (args.pdf_dir.resolve() / f"{doc['publication_id']}.pdf"
                       if args.pdf_dir else Path(doc["pdf"]).resolve())
                if pdf.stem != doc["publication_id"] or sha256_file(pdf) != doc["sha256"]:
                    raise ValueError(f"{doc['publication_id']}: PDF differs from the parsed document")
                doc["pdf"] = str(pdf)
        classifier = load_filter(args.domain, domains_dir=args.domains_dir)
        extractor = Extractor(args.domain, domains_dir=args.domains_dir, cache_dir=args.cache_dir,
                              cache_namespace=args.cache_namespace or f"benchmark-{args.provider}")
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    options = GenerationOptions(max_tokens=args.max_output_tokens) if args.max_output_tokens is not None else None
    stage_ids = {spec.id for spec, _, _ in extractor.stages}
    pass_options = {}
    for override in args.pass_max_tokens:
        stage, _, tokens = override.partition("=")
        if stage not in stage_ids or stage in pass_options or not tokens.isascii() or not tokens.isdecimal() or int(tokens) == 0:
            parser.error("Each --pass-max-tokens must name a different existing pass and a positive limit")
        pass_options[stage] = GenerationOptions(max_tokens=int(tokens))
    try:
        if args.resume_contract:
            contract = json.loads(args.resume_contract.read_bytes())[ids[0]]
            offline = create_client(args.provider, model=args.model, offline=True)
            preview = run_document(extractor, classifier, docs[0], offline, budget=0, options=options,
                                   pass_options=pass_options, review=reviews.get(ids[0]), verify_pdf=False)
            check_resume(preview, contract)
        llm = create_client(args.provider, model=args.model, offline=args.max_requests == 0)
    except (LLMError, OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))

    persist = _persist(args.db, extractor, llm, options, pass_options) if args.db else None
    remaining = args.max_requests
    incomplete = False
    for doc in docs:
        pid = doc["publication_id"]
        result = run_document(extractor, classifier, doc, llm, budget=remaining,
                              options=options, pass_options=pass_options, review=reviews.get(pid), persist=persist,
                              max_gateway_retries=args.max_gateway_retries)
        remaining -= result["requests_used"]
        _atomic_write(args.output / f"{pid}.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(f"{pid} {result['status']} · {result['requests_used']} new requests", flush=True)
        if "failed" in result["passes"].values() or "failed_validation" in result["passes"].values() or any(
            part["status"] == "failed" for part in result["parts"]
        ):
            return 1
        incomplete |= (result["incomplete"] or result["decision"]["in_scope"] is None
                       or result.get("sqlite", {}).get("status", "ok") != "ok")
    return int(incomplete)


if __name__ == "__main__":
    raise SystemExit(main())
