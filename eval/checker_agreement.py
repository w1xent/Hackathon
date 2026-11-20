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
    args = ap.parse_args(argv)

    pack = args.pack or Path("data/packs") / args.domain
    gr = Grounder(args.domain, args.set_name)
    off = OfficialPages(load_checker(pack), pack / args.set_name, gr.checker, args.ocr)
    status, conf = Counter(), Counter()
    mismatches, memo = [], {}
    for table in ("results", "issues"):
        path = args.submission / f"{table}.csv"
        if not path.exists():
            continue
        with path.open(encoding="utf-8-sig", newline="") as f:
            for line, row in enumerate(csv.DictReader(f), 2):
                frag, page = (row.get("source_fragment") or ""), (row.get("source_page") or "").strip()
                if not frag.strip() or not re.fullmatch(r"[1-9]\d*(\.0)?", page):
                    continue
                if not off.checks(frag):
                    status["not_checked_by_checker"] += 1
                    continue
                rec = {k: row.get(k, "") for k in ("publication_id", "source_page", "source_fragment", "raw_value",
                                                   "source_table", "source_figure")}
                key = tuple(rec.values())
                if key not in memo:
                    memo[key] = gr.ground_record(rec, suggest=False)["_ground"]
                g = memo[key]
                theirs = off.matched(row["publication_id"], int(float(page)), frag)
                ours_ok, st = g.get("checker_ok"), g.get("status")
                status[st] += 1
                conf[(ours_ok, theirs)] += 1
                false_verified = st == "verified" and not theirs
                if false_verified or (ours_ok is not None and ours_ok != theirs):
                    mismatches.append({"table": table, "line": line, "publication_id": row["publication_id"],
                                       "page": page, "fragment": frag[:80], "our_status": st,
                                       "our_checker_ok": ours_ok, "checker_matched": theirs,
                                       "false_verified": false_verified})
    gr.close()
    n = sum(v for k, v in status.items() if k != "not_checked_by_checker")
    fv = sum(m["false_verified"] for m in mismatches)
    print(f"# Сверка с официальным чекером: {args.domain}/{args.set_name} ({args.submission})\n")
    print(f"Цитат проверено чекером: {n}; не проверяются чекером: {status['not_checked_by_checker']}")
    print("Статусы: " + ", ".join(f"{k} {v} ({v / max(1, n):.1%})" for k, v in status.most_common()
                                   if k != "not_checked_by_checker"))
    print(f"Чекер засчитал: {sum(v for (o, t), v in conf.items() if t)} ({sum(v for (o, t), v in conf.items() if t) / max(1, n):.1%})")
    print(f"**Ложные verified (verified, а чекер не нашёл): {fv}**")
    print(f"Расхождения checker_ok с чекером: {sum(1 for m in mismatches if m['our_checker_ok'] is not None and m['our_checker_ok'] != m['checker_matched'])}; "
          f"checker_ok не определён (скан без Tesseract): {sum(v for (o, t), v in conf.items() if o is None)}")
    if args.out:
        with args.out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(mismatches[0]) if mismatches else ["table"])
            w.writeheader()
            w.writerows(mismatches)
    print(json.dumps({"false_verified": fv, "checked": n}, ensure_ascii=False))
    return 1 if fv else 0


if __name__ == "__main__":
    raise SystemExit(main())
