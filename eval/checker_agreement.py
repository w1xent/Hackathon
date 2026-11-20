"""Сверка нашей привязки с официальным проверяющим скриптом — по каждой записи.

Берёт папку с CSV в формате сдачи (results.csv, issues.csv), привязывает каждую цитату через
core.batch.Grounder и для той же строки вычисляет решение официального скрипта комплекта
(его же функции norm и извлечение текста; для RAG — по желанию с Tesseract, как --ocr).

Главная метрика — **ложные verified**: наш статус verified, а чекер цитату не находит.
Их должно быть 0. Также считаются все расхождения checker_ok и доли статусов.

    python -m eval.checker_agreement data/packs/rag/dev_gold --domain rag --set dev --ocr
    python -m eval.checker_agreement <папка с CSV роли 3> --domain solar --set test
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

from core.batch import Grounder
from core.textnorm import main_number, to_float


def load_checker(pack: Path):
    spec = importlib.util.spec_from_file_location("official_checker", pack / "tools" / "check_submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class OfficialPages:
    """Тексты страниц ровно так, как их видит официальный скрипт комплекта."""

    def __init__(self, checker, pdf_dir: Path, profile: str, ocr: bool):
        self.ck, self.pdf_dir, self.profile, self.ocr = checker, pdf_dir, profile, ocr
        self.cache: dict[str, list[list[str]]] = {}

    def pages(self, pid: str) -> list[list[str]]:
        if pid not in self.cache:
            path = self.pdf_dir / f"{pid}.pdf"
            if self.profile == "alnum":  # Solar: только pypdf
                from pypdf import PdfReader
                self.cache[pid] = [[self.ck.norm(p.extract_text() or "")] for p in PdfReader(path).pages]
            else:
                from core import tesseract
                reader = (lambda p: self.ck.read_pages_with_ocr(p, tesseract.executable())) \
                    if self.ocr and tesseract.available() else self.ck.read_pages
                self.cache[pid] = [[self.ck.norm(t) for t in v] for v in reader(path)]
        return self.cache[pid]

    def checks(self, frag: str) -> bool:
        """Проверяет ли скрипт эту цитату вообще (Solar пропускает Table…/Supplementary…)."""
        return not (self.profile == "alnum" and re.match(r"^(Table|TABLE|Supplementary)", frag.strip()))

    def matched(self, pid: str, page: int, frag: str) -> bool:
        pages = self.pages(pid)
        needle = self.ck.norm(frag.strip() if self.profile == "alnum" else frag)
        return bool(needle) and 1 <= page <= len(pages) and any(needle in t for t in pages[page - 1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("submission", type=Path, help="папка с results.csv (и issues.csv)")
    ap.add_argument("--domain", required=True)
    ap.add_argument("--set", dest="set_name", required=True)
    ap.add_argument("--pack", type=Path, help="комплект (по умолчанию data/packs/<domain>)")
    ap.add_argument("--ocr", action="store_true", help="как check_submission.py --ocr (нужен Tesseract)")
    ap.add_argument("--out", type=Path, help="CSV с расхождениями")
    ap.add_argument("--gold", type=Path, help="папка эталона (dev_gold): полнота по всем ожидаемым значениям")
    args = ap.parse_args(argv)

    pack = args.pack or Path("data/packs") / args.domain
    gr = Grounder(args.domain, args.set_name)
    off = OfficialPages(load_checker(pack), pack / args.set_name, gr.checker, args.ocr)
    conf = Counter()
    mismatches, memo = [], {}
    outputs: list[dict] = []  # каждая запись results выхода: publication_id, page, value, status
    n_checked = n_skipped = 0
    for table in ("results", "issues"):
        path = args.submission / f"{table}.csv"
        if not path.exists():
            continue
        with path.open(encoding="utf-8-sig", newline="") as f:
            for line, row in enumerate(csv.DictReader(f), 2):
                frag, page = (row.get("source_fragment") or ""), (row.get("source_page") or "").strip()
                has_source = bool(frag.strip()) and bool(re.fullmatch(r"[1-9]\d*(\.0)?", page))
                g = None
                if has_source:
                    rec = {k: row.get(k, "") for k in ("publication_id", "source_page", "source_fragment",
                                                       "raw_value", "source_table", "source_figure")}
                    key = tuple(rec.values())
                    if key not in memo:
                        memo[key] = gr.ground_record(rec, suggest=False)["_ground"]
                    g = memo[key]
                if table == "results" and row.get("extraction_status", "extracted") in ("", "extracted"):
                    outputs.append({"publication_id": row["publication_id"], "page": page,
                                    "value": _value(row.get("raw_value")), "status": g["status"] if g else "no_source"})
                if not has_source:
                    continue
                if not off.checks(frag):  # Solar: «Table 2, строка X» скрипт не проверяет
                    n_skipped += 1
                    continue
                n_checked += 1
                theirs = off.matched(row["publication_id"], int(float(page)), frag)
                ours_ok, st = g.get("checker_ok"), g.get("status")
                conf[(ours_ok, theirs)] += 1
                false_verified = st == "verified" and not theirs
                if false_verified or (ours_ok is not None and ours_ok != theirs):
                    mismatches.append({"table": table, "line": line, "publication_id": row["publication_id"],
                                       "page": page, "fragment": frag[:80], "our_status": st,
                                       "our_checker_ok": ours_ok, "checker_matched": theirs,
                                       "false_verified": false_verified})
    gr.close()
    fv = sum(m["false_verified"] for m in mismatches)
    passed = sum(v for (o, t), v in conf.items() if t)
    print(f"# Сверка с официальным чекером: {args.domain}/{args.set_name} ({args.submission})\n")
    print(f"Цитат проверено чекером: {n_checked}; локаторов, которые чекер не проверяет: {n_skipped}")
    print(f"Чекер засчитал: {passed} ({passed / max(1, n_checked):.1%})")
    print(f"**Ложные verified (verified, а чекер не нашёл): {fv}**")
    print(f"Расхождения checker_ok с чекером: {sum(1 for m in mismatches if m['our_checker_ok'] is not None and m['our_checker_ok'] != m['checker_matched'])}; "
          f"checker_ok не определён (скан без Tesseract): {sum(v for (o, t), v in conf.items() if o is None)}")

    # Полнота: знаменатель — все записи выхода (включая без источника) или, с --gold, все ожидаемые значения эталона
    print("\n## Статусы по всем записям results выхода (включая записи без страницы/цитаты)\n")
    _print_statuses(Counter(o["status"] for o in outputs))
    summary = {"false_verified": fv, "checked": n_checked, "output_records": len(outputs)}
    if args.gold:
        cov = completeness(outputs, args.gold)
        print(f"\n## Полнота по эталону: знаменатель — все {sum(cov.values())} ожидаемых значений, "
              "включая полностью пропущенные (missing)\n")
        _print_statuses(cov)
        summary.update({"expected": sum(cov.values()), "verified": cov["verified"]})
    if args.out:
        with args.out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(mismatches[0]) if mismatches else ["table"])
            w.writeheader()
            w.writerows(mismatches)
    print(json.dumps(summary, ensure_ascii=False))
    return 1 if fv else 0


ORDER = ["verified", "visual_only", "needs_review", "no_source", "missing"]


def _value(raw: str | None) -> float | None:
    tok = main_number(raw or "")
    return to_float(tok) if tok else None


def _print_statuses(c: Counter) -> None:
    n = sum(c.values())
    print("| Статус | Записей | Доля |\n|---|---|---|")
    for k in ORDER:
        if k in c:
            print(f"| {k} | {c[k]} | {c[k] / max(1, n):.1%} |")
    print(f"| **всего** | {n} | |")


def completeness(outputs: list[dict], gold_dir: Path) -> Counter:
    """Каждое ожидаемое значение эталона (results, extraction_status=extracted) сопоставляется с записью
    выхода той же статьи с тем же числом (предпочтительно на той же странице). Не нашлось — missing."""
    rank = {s: i for i, s in enumerate(ORDER)}
    by_pub: dict[str, list[dict]] = {}
    for o in outputs:
        by_pub.setdefault(o["publication_id"], []).append(o)
    out = Counter()
    with (gold_dir / "results.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("extraction_status", "extracted") not in ("", "extracted"):
                continue
            v, page = _value(row.get("raw_value")), (row.get("source_page") or "").strip()
            cand = [o for o in by_pub.get(row["publication_id"], [])
                    if v is not None and o["value"] is not None and abs(o["value"] - v) < 1e-9]
            same_page = [o for o in cand if o["page"] == page]
            pool = same_page or cand
            out[min((o["status"] for o in pool), key=lambda s: rank.get(s, 99)) if pool else "missing"] += 1
    return out


if __name__ == "__main__":
    raise SystemExit(main())
