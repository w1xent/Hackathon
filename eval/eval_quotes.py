"""Оценка подбора цитат (core.quote.suggest_fragment) на эталоне dev.

Для каждой строки results эталона (текст и таблицы, не графики, не сканы) подбираем
цитату по странице, значению и области таблицы/ячейки и смотрим:
- status=ok: фрагмент однозначен на странице и засчитывается чекером комплекта;
- same_place: подсвеченное число совпадает с местом, которое подтверждает эталон
  (считается по строкам, где сам эталон получил verified).

    python -m eval.eval_quotes --domain solar
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from core.ground import PdfDoc
from core.parse import load_parsed, ocr_pages_of
from core.pdftext import Rect
from core.quote import suggest_fragment


def _overlap(a: list[dict], b: list[dict]) -> bool:
    return any(Rect(**x).intersects(Rect(**y), 1.0) for x in a for y in b)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--set", default="dev")
    args = ap.parse_args(argv)
    checker = {"solar": "alnum"}.get(args.domain, "nfkc")
    gold = Path("data/gold") / args.domain / args.set / "results.jsonl"
    rows = [json.loads(l) for l in gold.open(encoding="utf-8")]
    docs, stat, place, kinds = {}, Counter(), Counter(), Counter()
    seen = set()
    for r in rows:
        g = r.get("_ground")
        if not g or r.get("source_figure") and not r.get("source_table") or not r.get("raw_value"):
            continue
        if g["reasons"] == ["no_text_layer"]:
            continue
        key = (r["publication_id"], r["source_page"], r["raw_value"], g.get("region_block_id"), g.get("block_id"))
        if key in seen:
            continue
        seen.add(key)
        pid = r["publication_id"]
        if pid not in docs:
            parsed = load_parsed(args.domain, args.set, pid)
            docs[pid] = PdfDoc(Path("data/packs") / args.domain / args.set / f"{pid}.pdf",
                               ocr_pages_of(parsed), checker=checker)
        page = int(float(r["source_page"]))
        # подсказка: ячейка (если эталон её нашёл), иначе таблица, иначе без области
        hint = None
        if g.get("value_where") == "cell" and g.get("value_rects"):
            hint = Rect(**g["value_rects"][0])
        elif g.get("region"):
            hint = Rect(**g["region"])
        s = suggest_fragment(docs[pid], page, r["raw_value"], hint=hint)
        kind = "table" if r.get("source_table") else "text"
        stat[(kind, s["status"])] += 1
        kinds[kind] += 1
        if g["status"] == "verified" and g.get("value_rects") and s["value_rects"]:
            place[(kind, _overlap(s["value_rects"], g["value_rects"]))] += 1
    print(f"# Подбор цитат: {args.domain}/{args.set} (уникальных значений: {sum(kinds.values())})\n")
    print("| Источник | Значений | ok | ambiguous | не найдено число | не засчитает чекер | Место совпало с эталоном |")
    print("|---|---|---|---|---|---|---|")
    for k in sorted(kinds):
        n = kinds[k]
        same = place[(k, True)] / max(1, place[(k, True)] + place[(k, False)])
        print(f"| {k} | {n} | {stat[(k, 'ok')] / n:.1%} | {stat[(k, 'ambiguous')] / n:.1%} | "
              f"{stat[(k, 'value_not_found')] / n:.1%} | {stat[(k, 'not_checker_safe')] / n:.1%} | {same:.1%} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
