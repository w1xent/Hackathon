"""Re-run the production pipeline strictly from the LLM cache (no paid requests).

The KIE client is created as usual so that cache keys (model, generation options)
stay identical, but its transport is replaced by a stub that fails on any network
call. A cache miss therefore ends in an explicit error instead of a paid request.

    python -m eval.replay_offline solar data/packs/solar/dev --pdf D001 \
        --cache-dir data/cache/llm/solar-dev --db data/runs/replay-offline.sqlite \
        --output data/out/replay-offline-D001
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from core.adapter import build
from core.contracts import Article
from core.export import export_csv
from core.llm import LLMError, create_client
from core.pipeline import process_article, select_pdfs
from core.store import Store


def offline_client(provider: str = "kie"):
    client = create_client(provider)

    def refuse(*_args, **_kwargs):
        raise LLMError("offline_cache_miss", "Offline replay: the answer is not cached; no request was sent.")

    client._transport = refuse
    return client


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("domain")
    parser.add_argument("pdf_dir", type=Path)
    parser.add_argument("--pdf", action="append", default=[], metavar="ID")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="CSV output directory")
    args = parser.parse_args(argv)
    pdfs = select_pdfs(args.pdf_dir, args.pdf)
    stages = build(args.domain, pdfs[0].parent, provider="kie", cache_dir=args.cache_dir,
                   max_part_requests=0, client=offline_client())
    failed = False
    with Store(args.db) as store:
        for path in pdfs:
            outcome = process_article(Article(args.domain, path), stages, store, "pipeline")
            print(json.dumps({**asdict(outcome), "pipeline_version": stages.version}, ensure_ascii=False))
            failed |= outcome.status != "ok"
        if args.output and not failed:
            print(json.dumps(export_csv(store, args.domain, pdfs[0].parent, pdfs, args.output)))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
