"""Качество извлечения по эталону dev одной командой: сколько эталонных значений найдено, точность,
разбивка по типу источника, статусы привязки и причины пропусков.

Вход — SQLite штатного прогона (`cli.py run … --db`) и/или архивы извлечения (`eval.run_extraction --output`).
Числовое покрытие — только совпадение числа и страницы, НЕ качество записи.
Строгое сопоставление выполняет eval.score_extraction с полными сущностями,
метриками, единицами, экспериментальным контекстом и проверкой источника.
Произвольные допуски для графиков и пересчёт процентов без единиц не применяются.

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


def first_value(*values):
    return next((v for v in values if v is not None and v != ""), None)


def num(value) -> float | None:
    from core.numbers import parse_number, split_reported, decimal_or_none
    parts = split_reported(value)
    if parts and parts.get("asymmetric"):
        return None
    amount, status, _, _ = parse_number(parts["value"] if parts else value, {}, None)
    if status != "parsed":
        amount = decimal_or_none(parts["value"] if parts else value)
    return float(amount) if amount is not None else None


def same(a: float | None, b: float | None) -> bool:
    # Diagnostic equality only. Units and scale belong to the record evaluator.
    return a is not None and b is not None and a == b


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
    # Publication IDs are local to a domain/corpus. Never join unrelated runs.
    identities = {}
    for table in ("attempts", "records", "sources"):
        columns = {row[1] for row in con.execute(f"pragma table_info({table})")}
        corpus = "pdf_dir" if "pdf_dir" in columns else "''"
        for pid, entry_domain, pdf_dir in con.execute(
                f"select distinct publication_id, domain, {corpus} from {table} where 1=1" + where, args):
            identity = (entry_domain, pdf_dir)
            if pid in identities and identities[pid] != identity:
                con.close()
                raise ValueError(f"Duplicate publication {pid} across SQLite corpora; evaluate runs separately")
            identities[pid] = identity
    out: dict[str, dict] = {}
    for pid, status, processing in con.execute("select publication_id, status, processing from attempts where 1=1" + where, args):
        proc = json.loads(processing) if processing else {}
        out.setdefault(pid, {"preds": [], "parts": [], "status": None, "in_scope": None})
        out[pid].update(status=status, parts=proc.get("parts", []) or out[pid]["parts"])
    sources, source_fields = {}, {}
    for pid, rid, position, page, payload in con.execute(
            "select publication_id, record_id, position, page, payload from sources where table_name='results'" + where, args):
        if position == 0:
            source_fields[(pid, rid)] = json.loads(payload) if payload else {}
            sources[(pid, rid)] = (page, source_fields[(pid, rid)].get("status"))
    for pid, rid, fields in con.execute("select publication_id, record_id, fields from records where table_name='results'" + where, args):
        f = json.loads(fields)
        page, status = sources.get((pid, rid), (None, None))
        out.setdefault(pid, {"preds": [], "parts": [], "status": None, "in_scope": None})
        out[pid]["preds"].append({"page": page, "raw_value": first_value(f.get("raw_value"), f.get("metric_value")),
                                  "status": status, "source_figure": f.get("source_figure")})
    if domain:
        from core.models import load_schema
        entities = {Path(e.csv_file).stem: (name, e.id_field) for name, e in load_schema(domain).entities.items()}
        for pid, table, rid, fields in con.execute(
                "select publication_id, table_name, record_id, fields from records where domain = ?", (domain,)):
            if table not in entities or pid not in out:
                continue
            name, id_field = entities[table]
            row = {**json.loads(fields), "publication_id": pid, id_field: rid}
            if table == "results":
                page, status = sources.get((pid, rid), (None, None))
                row["source_page"] = first_value(row.get("source_page"), page)
                for column in ("table", "figure", "section", "fragment"):
                    key = "source_" + column
                    row[key] = first_value(row.get(key), source_fields.get((pid, rid), {}).get(column))
                row["provenance"] = {"validation": {key: row[key] for key in
                    ("metric_canonical", "metric_definition_kind", "metric_definition_text") if key in row}}
                out[pid].setdefault("grounding", []).append({"entity":"Result", "record_id":rid,
                    "publication_id":pid, "_ground":{"status":status}})
            out[pid].setdefault("records", {}).setdefault(name, []).append(row)
    con.close()
    return out


def from_archives(paths: list[Path], domain: str | None = None) -> dict[str, dict]:
    """{publication_id: …} из архивов eval.run_extraction (файл или каталог с *.json)."""
    files = [f for p in paths for f in (sorted(p.glob("*.json")) if p.is_dir() else [p])]
    out = {}
    for f in files:
        a = json.loads(f.read_text(encoding="utf-8"))
        if "publication_id" not in a or "records" not in a:
            continue
        if domain and a.get("domain") and a["domain"] != domain:
            continue
        if a["publication_id"] in out:
            raise ValueError(f"Duplicate publication {a['publication_id']} in archives; evaluate runs separately")
        preds = []
        for r in a["records"].get("Result", []):
            prov = r.get("provenance") or {}
            preds.append({"page": first_value(prov.get("source_page"), r.get("source_page")), "raw_value": first_value(prov.get("raw_value"), r.get("raw_value"), r.get("metric_value")),
                          "status": prov.get("grounding_status"), "source_figure": prov.get("source_figure")})
        out[a["publication_id"]] = {"preds": preds, "parts": a.get("parts", []), "status": a.get("status"),
                                    "in_scope": (a.get("decision") or {}).get("in_scope"),
                                    "records": a["records"], "grounding": a.get("grounding", [])}
    return out


# ------------------------------------------------------------------ сопоставление

def page_number(value):
    text = str(value).strip()
    return int(text) if text.isascii() and text.isdigit() and int(text) > 0 else None


def merge_runs(target, incoming):
    duplicates = target.keys() & incoming.keys()
    if duplicates:
        raise ValueError("Duplicate publications; evaluate runs separately: " + ", ".join(sorted(duplicates)))
    target.update(incoming)


def match(preds: list[dict], golds: list[dict]) -> list[int | None]:
    """Для каждой эталонной строки — индекс найденного предсказания (каждое не больше одного раза) или None."""
    used, out = set(), []
    for g in golds:
        raw = first_value(g.get("raw_value"), g.get("metric_value"))
        gv, gp = num(raw), page_number(g.get("source_page"))
        best = None
        for i, p in enumerate(preds):
            pv = num(p.get("raw_value"))
            if i in used or gv is None or pv is None or gp is None or page_number(p.get("page")) != gp:
                continue
            if same(gv, pv):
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
    page = page_number(gold.get("source_page"))
    if page is None:
        return "no_page_in_gold"
    if parsed is None:
        return "unknown"
    locs = _blocks_with_value(parsed, page, first_value(gold.get("raw_value"), gold.get("metric_value")))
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
               "numeric_coverage": round(len(found) / len(golds), 3) if golds else None,
               "numeric_hit_fraction": round(sum(h is not None for h in hit) / len(r["preds"]), 3) if r["preds"] else None,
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
    t["numeric_coverage"] = round(t["found"] / t["gold"], 3) if t.get("gold") else None
    t["numeric_hit_fraction"] = round(t.get("found", 0) / t["predicted"], 3) if t.get("predicted") else None
    return {"evaluation_contract": "numeric_coverage_v2; not record accuracy", "publications": per, "total": t}


def record_evaluation(run, domain, gold_dir):
    """Delegate semantic identity and units to the existing domain evaluator."""
    from core.models import load_schema
    from eval.score_extraction import read_gold, score_solar, score_rag
    try:
        gold = read_gold(gold_dir, load_schema(domain), set(run))
    except (FileNotFoundError, ValueError) as exc:
        return {"status":"unavailable", "reason":str(exc), "metrics":None}
    if not run:
        return {"status":"unavailable", "reason":"No runs selected", "metrics":None}
    predictions, grounding = {}, []
    for pid, article in run.items():
        if "records" not in article:
            return {"status":"unavailable", "reason":"Full entities missing for " + pid, "metrics":None}
        for name, rows in article["records"].items():
            predictions.setdefault(name, []).extend(rows)
        grounding.extend(article.get("grounding", []))
    result = (score_solar if domain == "solar" else score_rag)(predictions, gold, grounding)
    return {"status":"evaluated", "scope":"Saved records before official CSV filtering; full corpus precision is not inferred from numeric coverage.", **result}



# ------------------------------------------------------------------ вывод

def _pct(a, b):
    return f"{a}/{b}" + (f" ({a / b:.0%})" if b else "")


def render(report: dict, baseline: dict | None = None) -> str:
    lines = ["Числовое покрытие: совпадение числа и страницы; метрики, единицы и связи здесь НЕ проверяются.", "", "| Статья | Чисел эталона найдено | Доля числовых совпадений | Таблицы | Текст | Рисунки | Сбоев частей | Статус |",
             "|---|---|---|---|---|---|---|---|"]
    for pid, r in report["publications"].items():
        b = (baseline or {}).get("publications", {}).get(pid)
        found = _pct(r["found"], r["gold"]) + (f" (было {b['found']})" if b else "")
        k = r["by_kind"]
        lines.append(f"| {pid} | {found} | {r['numeric_hit_fraction'] if r['numeric_hit_fraction'] is not None else '—'} | "
                     f"{k['table'][0]}/{k['table'][1]} | {k['text'][0]}/{k['text'][1]} | {k['figure'][0]}/{k['figure'][1]} | "
                     f"{r['parts_failed']}/{r['parts']} | {r['run_status'] or '—'} |")
    t = report["total"]
    bt = (baseline or {}).get("total")
    lines.append(f"| **Всего** | **{_pct(t.get('found', 0), t.get('gold', 0))}**"
                 + (f" (было {bt.get('found', 0)}/{bt.get('gold', 0)})" if bt else "")
                 + f" | {t.get('numeric_hit_fraction')} | {t.get('table_found', 0)}/{t.get('table_gold', 0)} | "
                 f"{t.get('text_found', 0)}/{t.get('text_gold', 0)} | {t.get('figure_found', 0)}/{t.get('figure_gold', 0)} | "
                 f"{t.get('parts_failed', 0)} | |")
    causes = {k[5:]: v for k, v in t.items() if k.startswith("miss:")}
    if causes:
        lines += ["", "Причины пропусков: " + ", ".join(f"{k} {v}" for k, v in sorted(causes.items(), key=lambda x: -x[1]))]
    strict = report.get("record_evaluation")
    if strict and strict["status"] == "evaluated":
        metrics = strict["metrics"]
        numeric = metrics["numeric_accuracy"]
        lines += ["", "Сопоставление записей с учётом метрики, единиц, контекста и источника:",
                  f"Сопоставлено: {metrics['result_detection']['aligned']}; числа совпали на сопоставленных парах: {numeric['correct']}/{numeric['compared']}; строгих совпадений: {metrics['strict_matches']}.",
                  "Отсутствие подтверждённого контекста/источника не считается правильной записью. Причины и пары — в JSON."]
    else:
        lines += ["", "Качество полных записей не оценено: " + (strict["reason"] if strict else "нужны полные сущности и доменный оценщик")]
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
            merge_runs(run, from_db(db, args.domain))
        merge_runs(run, from_archives(archives, args.domain) if archives else {})
        return run

    run = load(args.db, args.archives)
    gold, scope = load_gold(gold_dir, set(run)), load_scope(gold_dir)
    report = evaluate(run, gold, scope, parsed_root)
    report["record_evaluation"] = record_evaluation(run, args.domain, gold_dir)
    baseline = None
    if args.baseline_db or args.baseline_archives:
        base_run = {k: v for k, v in load(args.baseline_db, args.baseline_archives).items() if k in run}
        baseline = evaluate(base_run, gold, scope, parsed_root)
        baseline["record_evaluation"] = record_evaluation(base_run, args.domain, gold_dir)
        report["baseline"] = baseline
    print(render(report, baseline))
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
