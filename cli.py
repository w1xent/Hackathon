"""Command line interface for the shared extraction pipeline."""

import argparse
import json
import os
import sqlite3
import sys
from dataclasses import asdict
from importlib import import_module
from pathlib import Path

from core.contracts import Article
from core.export import check_template, export_csv
from core.pipeline import Stages, process_article, select_pdfs
from core.store import Store
from core.submission import HEADERS


def _args(argv):
    parser = argparse.ArgumentParser(prog="viniti")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="process a corpus or selected PDFs")
    for command in (run, commands.add_parser("export", help="write seven CSVs"),
                    commands.add_parser("status", help="show each PDF's latest status")):
        command.add_argument("domain", choices=HEADERS)
        command.add_argument("pdf_dir", type=Path)
        command.add_argument("--db", type=Path, default=Path("data/viniti.sqlite"))
        command.add_argument("--pdf", action="append", default=[], metavar="ID",
                             help="select one publication ID or filename; repeat as needed")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--provider", choices=("kie",), help="run the built-in production pipeline")
    source.add_argument("--adapter", metavar="MODULE:FACTORY",
                        help="factory(domain, pdf_dir) returning Stages")
    source.add_argument("--replay-dev-gold", action="store_true",
                        help="replay reference annotations from dev_gold for an integration run")
    run.add_argument("--cache-dir", type=Path, default=Path("data/cache/viniti"))
    run.add_argument("--max-part-requests", type=int, help="maximum new result-part requests per PDF")
    run.add_argument("--max-requests", type=int, help="maximum new model requests across all passes per PDF")
    run.add_argument("--ocr-language", help="Tesseract language for the dev_gold replay")
    run.add_argument("--failed-only", action="store_true",
                     help="retry failures, incomplete PDFs and PDFs with newly supplied reviews")
    run.add_argument("--reviews", type=Path, help="JSON of manual scope decisions keyed by publication ID")
    run.add_argument("--report", type=Path, help="write JSONL with one outcome per attempted PDF")
    export = commands.choices["export"]
    export.add_argument("output", type=Path)
    export.add_argument("--template", type=Path, help="verify headers against the participant package")
    return parser.parse_args(argv)


def _adapter(spec, domain, directory):
    module, separator, factory = spec.partition(":")
    if not (module and separator and factory):
        raise ValueError("Adapter must use MODULE:FACTORY syntax")
    build = getattr(import_module(module), factory)
    stages = build(domain, directory)
    if not isinstance(stages, Stages) or not stages.version.strip():
        raise ValueError("Adapter factory must return Stages with a nonempty version")
    return stages


def _run(args, directory, pdfs, store):
    if args.max_part_requests is not None and (not args.provider or args.max_part_requests < 0):
        raise ValueError("--max-part-requests requires --provider and a nonnegative limit")
    if args.max_requests is not None and (not args.provider or args.max_requests < 0):
        raise ValueError("--max-requests requires --provider and a nonnegative limit")
    reviews = {}
    if args.reviews:
        if not args.provider:
            raise ValueError("--reviews requires --provider")
        from core.filter import load_reviews

        reviews = load_reviews(args.reviews)
        if unknown := reviews.keys() - {path.stem for path in select_pdfs(directory)}:
            raise ValueError(f"Reviews refer to unknown PDFs: {', '.join(sorted(unknown))}")
    if args.replay_dev_gold:
        if directory.name != "dev":
            raise ValueError("dev_gold replay requires the participant dev/ directory")
        from core.dev_gold import build
        stages = build(args.domain, directory, ocr_language=args.ocr_language)
        mode = "dev_gold"
    else:
        if args.ocr_language:
            raise ValueError("--ocr-language applies to --replay-dev-gold")
        if args.provider:
            from core.adapter import build
            from core.llm import LLMError
            try:
                stages = build(args.domain, directory, provider=args.provider, cache_dir=args.cache_dir,
                               max_part_requests=args.max_part_requests, max_requests=args.max_requests,
                               reviews=reviews)
            except LLMError as exc:
                raise ValueError(f"{exc.code}: {exc}") from exc
        else:
            stages = _adapter(args.adapter, args.domain, directory)
        mode = "pipeline"
    if args.failed_only:
        attempts = store.attempts(args.domain, directory)
        retry = {pid for pid, attempt in attempts.items()
                 if attempt["status"] == "failed" or attempt["incomplete"]
                 or (attempt["status"] == "needs_review" and pid in reviews)}
        pdfs = [path for path in pdfs if path.stem in retry]
    outcomes = []
    failed = False
    for path in pdfs:
        outcome = process_article(Article(args.domain, path), stages, store, mode)
        record = {**asdict(outcome), "domain": args.domain, "mode": mode,
                  "pipeline_version": stages.version}
        line = json.dumps(record, ensure_ascii=False)
        print(line, flush=True)
        outcomes.append(line)
        failed |= outcome.status != "ok" or outcome.incomplete
        if args.provider and any(
            event.get("http_status") in {401, 402, 403}
            or event.get("error") in {"authorization", "billing_required", "missing_token"}
            for stream in ("parts", "request_log") for event in outcome.processing.get(stream, ())
        ):
            break
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text("".join(f"{line}\n" for line in outcomes), encoding="utf-8")
    return int(failed)


def main(argv=None):
    args = _args(argv)
    try:
        pdfs = select_pdfs(args.pdf_dir, args.pdf)
        directory = pdfs[0].parent
        with Store(args.db) as store:
            if args.command == "run":
                return _run(args, directory, pdfs, store)
            if args.command == "export":
                if args.template:
                    check_template(args.domain, args.template)
                review = []
                counts = export_csv(store, args.domain, directory, pdfs, args.output, review=review)
                print(json.dumps({**counts, "results_for_review": sum(row["table"] == "results" for row in review),
                                  "review": review}, ensure_ascii=False))
            else:
                attempts = store.attempts(args.domain, directory)
                for path in pdfs:
                    print(json.dumps(attempts.get(path.stem) or {
                        "domain": args.domain, "publication_id": path.stem, "status": "pending",
                    }, ensure_ascii=False))
        return 0
    except (OSError, ValueError, ImportError, AttributeError, KeyError, sqlite3.Error) as exc:
        print(f"viniti: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    if os.environ.get("VINITI_DEFAULTS", "best") != "off":
        from core.defaults import apply as _apply_best_defaults
        _apply_best_defaults()  # лучший проверенный режим; VINITI_DEFAULTS=off — как раньше, все флаги выключены
    raise SystemExit(main())
