"""Качество извлечения по эталону dev одной командой: сколько эталонных значений найдено, точность,
разбивка по типу источника, статусы привязки и причины пропусков.

Вход — SQLite штатного прогона (`cli.py run … --db`) и/или архивы извлечения (`eval.run_extraction --output`).
«Найдено» — та же страница и то же число, что в эталоне (`results.csv`); значения, которые сам эталон оценил по
графику («~», «≈», «approximately»), засчитываются с допуском 3% размаха значений страницы или 3% значения.

    python -m eval.quality_report --domain rag --db data/runs/proto5/D016.sqlite data/runs/proto5/D010.sqlite
    python -m eval.quality_report --domain rag --db data/runs/new.sqlite --baseline-archives data/runs/full5b/archives/rag
    python -m eval.quality_report --domain solar --archives data/runs/proto5/archives/solar --json report.json

Причины пропуска (`--parsed-root`, по умолчанию data/parsed/<домен>/<набор>):
* `figure_value_not_in_text` — значение с графика, числа нет в тексте PDF;
* `in_failed_or_unsent_part` — блок с числом был в части этапа results, которая упала или не отправлялась;
* `sent_not_extracted` — блок отправлен модели, значение не извлечено;
* `never_sent` — блок не попал к модели (отбор контекста);
* `number_not_in_pdf_text` — числа нет в тексте PDF (словами, вычислено);
* `no_page_in_gold` — у эталонной строки нет страницы.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APPROX = re.compile(r"[~≈]|approx", re.I)
_NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def num(value) -> float | None:
    m = _NUM.search(str(value or "").replace("−", "-").replace(",", ""))
    return float(m.group()) if m else None


def same(a: float | None, b: float | None) -> bool:
    """Равенство с учётом записи в процентах и долях (0.78 и 78%)."""
    if a is None or b is None:
        return False
    return any(abs(x - y) <= 1e-9 + 1e-6 * max(abs(x), abs(y)) for x, y in ((a, b), (a * 100, b), (a, b * 100)))


def kind_of(gold: dict) -> str:
    if gold.get("source_figure") and not gold.get("source_table"):
        return "figure"
    return "table" if gold.get("source_table") else "text"


# ------------------------------------------------------------------ вход

def load_gold(gold_dir: Path, ids: set[str] | None = None) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    with open(gold_dir / "results.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if ids is None or row["publication_id"] in ids:
                out.setdefault(row["publication_id"], []).append(row)
    return out


def load_scope(gold_dir: Path) -> dict[str, str]:
    with open(gold_dir / "publications.csv", encoding="utf-8-sig", newline="") as f:
        return {r["publication_id"]: r["in_scope"] for r in csv.DictReader(f)}


def from_db(path: Path, domain: str | None = None) -> dict[str, dict]:
    """{publication_id: {preds, parts, status, in_scope}} из SQLite штатного прогона (только домен domain, если задан)."""
    con = sqlite3.connect(path)
    where = " and domain = ?" if domain else ""
    args = (domain,) if domain else ()
    out: dict[str, dict] = {}
    for pid, status, processing in con.execute("select publication_id, status, processing from attempts where 1=1" + where, args):
        proc = json.loads(processing) if processing else {}
        out.setdefault(pid, {"preds": [], "parts": [], "status": None, "in_scope": None})
        out[pid].update(status=status, parts=proc.get("parts", []) or out[pid]["parts"])
    sources = {}
    for pid, rid, position, page, payload in con.execute(
            "select publication_id, record_id, position, page, payload from sources where table_name='results'" + where, args):
        if position == 0:
            sources[(pid, rid)] = (page, (json.loads(payload) if payload else {}).get("status"))
    for pid, rid, fields in con.execute("select publication_id, record_id, fields from records where table_name='results'" + where, args):
        f = json.loads(fields)
        page, status = sources.get((pid, rid), (None, None))
        out.setdefault(pid, {"preds": [], "parts": [], "status": None, "in_scope": None})
        out[pid]["preds"].append({"page": page, "raw_value": f.get("raw_value") or f.get("metric_value"),
                                  "status": status, "source_figure": f.get("source_figure")})
    con.close()
    return out


def from_archives(paths: list[Path]) -> dict[str, dict]:
    """{publication_id: …} из архивов eval.run_extraction (файл или каталог с *.json)."""
    files = [f for p in paths for f in (sorted(p.glob("*.json")) if p.is_dir() else [p])]
    out = {}
    for f in files:
        a = json.loads(f.read_text(encoding="utf-8"))
        if "publication_id" not in a or "records" not in a:
            continue
        preds = []
        for r in a["records"].get("Result", []):
            prov = r.get("provenance") or {}
            preds.append({"page": prov.get("source_page"), "raw_value": prov.get("raw_value") or r.get("raw_value"),
                          "status": prov.get("grounding_status"), "source_figure": prov.get("source_figure")})
        out[a["publication_id"]] = {"preds": preds, "parts": a.get("parts", []), "status": a.get("status"),
                                    "in_scope": (a.get("decision") or {}).get("in_scope")}
    return out


# ------------------------------------------------------------------ сопоставление

def match(preds: list[dict], golds: list[dict]) -> list[int | None]:
    """Для каждой эталонной строки — индекс найденного предсказания (каждое не больше одного раза) или None."""
    by_page: dict[str, list[float]] = {}
    for g in golds:
        v = num(g.get("raw_value") or g.get("metric_value"))
        if v is not None:
            by_page.setdefault(str(g.get("source_page") or ""), []).append(v)
    used, out = set(), []
    for g in golds:
        raw = str(g.get("raw_value") or g.get("metric_value") or "")
        gv, gp = num(raw), str(g.get("source_page") or "")
        vals = by_page.get(gp) or [gv or 0.0]
        span = (max(vals) - min(vals)) or max(abs(x) for x in vals) or 1.0
        approx = bool(APPROX.search(raw))
        best = None
        for i, p in enumerate(preds):
            pv = num(p.get("raw_value"))
            if i in used or gv is None or pv is None or str(p.get("page") or "") != gp:
                continue
            if same(gv, pv) or approx and (abs(gv - pv) <= 0.03 * span or abs(gv - pv) <= 0.03 * abs(gv)):
                if best is None or abs(gv - pv) < best[1]:
                    best = (i, abs(gv - pv))
        out.append(best[0] if best else None)
        if best:
            used.add(best[0])
    return out


def _blocks_with_value(parsed: dict, page: int, value) -> list[tuple[str, str]]:
    v = num(value)
    hits = []
    for b in parsed.get("blocks", []):
        if b.get("page") != page:
            continue
        for uid, unit in [(b["block_id"], b)] + [(c["cell_id"], c) for c in b.get("cells", [])]:
            text = " ".join(filter(None, (unit.get("text_pdf"), unit.get("text"))))
            if any(same(v, num(tok)) for tok in re.findall(r"[-+−]?\d[\d,]*\.?\d*%?", text)):
                hits.append((uid, b["block_id"]))
    return hits


def miss_cause(gold: dict, parsed: dict | None, part_status: dict[str, str]) -> str:
    try:
        page = int(gold.get("source_page") or "")
    except ValueError:
        return "no_page_in_gold"
    if parsed is None:
        return "unknown"
    locs = _blocks_with_value(parsed, page, gold.get("raw_value") or gold.get("metric_value"))
    if not locs:
        return "figure_value_not_in_text" if kind_of(gold) == "figure" else "number_not_in_pdf_text"
    states = {part_status.get(uid) or part_status.get(bid) for uid, bid in locs}
    if "done" in states:
        return "sent_not_extracted"
    return "in_failed_or_unsent_part" if "lost" in states else "never_sent"


def _part_status(parts: list[dict]) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in parts:
        if part.get("stage") != "results":
            continue
        state = "done" if part.get("status") in ("completed", "cached") else "lost"
        for i in part.get("block_ids", []) + part.get("cell_ids", []) + part.get("source_ids", []):
            if out.get(i) != "done":
                out[i] = state
    return out


def evaluate(run: dict[str, dict], gold: dict[str, list[dict]], scope: dict[str, str],
             parsed_root: Path | None = None) -> dict:
    per, total = {}, Counter()
    for pid in sorted(set(run) | {p for p in scope if p in run}):
        r = run[pid]
        golds = gold.get(pid, [])
        hit = match(r["preds"], golds)
        found = [g for g, h in zip(golds, hit) if h is not None]
        kinds = {k: (sum(kind_of(g) == k for g in found), sum(kind_of(g) == k for g in golds))
                 for k in ("table", "text", "figure")}
        parsed = None
        if parsed_root is not None and (parsed_root / f"{pid}.json").exists():
            parsed = json.loads((parsed_root / f"{pid}.json").read_text(encoding="utf-8"))
        status_map = _part_status(r["parts"])
        causes = Counter(miss_cause(g, parsed, status_map) for g, h in zip(golds, hit) if h is None)
        parts = [p for p in r["parts"] if p.get("stage")]
        row = {"gold": len(golds), "predicted": len(r["preds"]), "found": len(found),
               "recall": round(len(found) / len(golds), 3) if golds else None,
               "precision": round(sum(h is not None for h in hit) / len(r["preds"]), 3) if r["preds"] else None,
               "by_kind": kinds, "grounding": dict(Counter(p.get("status") for p in r["preds"])),
               "miss_causes": dict(causes), "run_status": r.get("status"), "gold_in_scope": scope.get(pid),
               "parts_failed": sum(p.get("status") not in ("completed", "cached") for p in parts), "parts": len(parts)}
        per[pid] = row
        total["gold"] += row["gold"]
        total["predicted"] += row["predicted"]
        total["found"] += row["found"]
        total["parts_failed"] += row["parts_failed"]
        for k, (f, n) in kinds.items():
            total[f"{k}_found"] += f
            total[f"{k}_gold"] += n
        for c, n in causes.items():
            total[f"miss:{c}"] += n
    t = dict(total)
    t["recall"] = round(t["found"] / t["gold"], 3) if t.get("gold") else None
    t["precision"] = round(sum(per[p]["predicted"] and per[p]["precision"] * per[p]["predicted"] or 0 for p in per)
                           / t["predicted"], 3) if t.get("predicted") else None
    return {"publications": per, "total": t}


# ------------------------------------------------------------------ вывод

def _pct(a, b):
    return f"{a}/{b}" + (f" ({a / b:.0%})" if b else "")


def render(report: dict, baseline: dict | None = None) -> str:
    lines = ["| Статья | Найдено | Точность | Таблицы | Текст | Рисунки | Сбоев частей | Статус |",
             "|---|---|---|---|---|---|---|---|"]
    for pid, r in report["publications"].items():
        b = (baseline or {}).get("publications", {}).get(pid)
        found = _pct(r["found"], r["gold"]) + (f" (было {b['found']})" if b else "")
        k = r["by_kind"]
        lines.append(f"| {pid} | {found} | {r['precision'] if r['precision'] is not None else '—'} | "
                     f"{k['table'][0]}/{k['table'][1]} | {k['text'][0]}/{k['text'][1]} | {k['figure'][0]}/{k['figure'][1]} | "
                     f"{r['parts_failed']}/{r['parts']} | {r['run_status'] or '—'} |")
    t = report["total"]
    bt = (baseline or {}).get("total")
    lines.append(f"| **Всего** | **{_pct(t.get('found', 0), t.get('gold', 0))}**"
                 + (f" (было {bt.get('found', 0)}/{bt.get('gold', 0)})" if bt else "")
                 + f" | {t.get('precision')} | {t.get('table_found', 0)}/{t.get('table_gold', 0)} | "
                 f"{t.get('text_found', 0)}/{t.get('text_gold', 0)} | {t.get('figure_found', 0)}/{t.get('figure_gold', 0)} | "
                 f"{t.get('parts_failed', 0)} | |")
    causes = {k[5:]: v for k, v in t.items() if k.startswith("miss:")}
    if causes:
        lines += ["", "Причины пропусков: " + ", ".join(f"{k} {v}" for k, v in sorted(causes.items(), key=lambda x: -x[1]))]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", required=True, choices=["solar", "rag"])
    ap.add_argument("--set", dest="set_name", default="dev")
    ap.add_argument("--db", type=Path, nargs="*", default=[])
    ap.add_argument("--archives", type=Path, nargs="*", default=[])
    ap.add_argument("--baseline-db", type=Path, nargs="*", default=[])
    ap.add_argument("--baseline-archives", type=Path, nargs="*", default=[])
    ap.add_argument("--gold-dir", type=Path)
    ap.add_argument("--parsed-root", type=Path)
    ap.add_argument("--json", type=Path, help="сохранить полный отчёт в JSON")
    args = ap.parse_args(argv)
    if not args.db and not args.archives:
        ap.error("укажите --db и/или --archives")
    gold_dir = args.gold_dir or ROOT / "data" / "packs" / args.domain / f"{args.set_name}_gold"
    parsed_root = args.parsed_root or ROOT / "data" / "parsed" / args.domain / args.set_name

    def load(dbs, archives):
        run = {}
        for db in dbs:
            run.update(from_db(db, args.domain))
        run.update(from_archives(archives) if archives else {})
        return run

    run = load(args.db, args.archives)
    gold, scope = load_gold(gold_dir, set(run)), load_scope(gold_dir)
    report = evaluate(run, gold, scope, parsed_root)
    baseline = None
    if args.baseline_db or args.baseline_archives:
        base_run = {k: v for k, v in load(args.baseline_db, args.baseline_archives).items() if k in run}
        baseline = evaluate(base_run, gold, scope, parsed_root)
        report["baseline"] = baseline
    print(render(report, baseline))
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
