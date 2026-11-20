"""Импорт эталона организаторов (dev_gold) в общий формат проекта.

Эталон уже лежит в целевых семи CSV, поэтому «конвертация» — это:
1. загрузка таблиц как есть (пустая ячейка -> null, исходные строки не меняются);
2. составной ключ (domain, set, publication_id, <id>) для каждой строки;
3. проверка связей внутри публикации, `duplicate_of`, `record_ids`, исключённых статей;
4. сверка состава PDF с publications.csv и CHECKLIST.txt;
5. привязка каждой цитаты эталона к PDF через core.ground;
6. отчёт: что не сопоставилось и почему.

Скрипт не зависит от домена: ключ таблицы — первая колонка `*_id` после
`publication_id`, ссылка — колонка, имя которой совпадает с ключом другой
таблицы. Работает для RAG и для Solar.

    python -m eval.convert_gold --pack data/packs/rag --set dev --domain rag
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from core.batch import kind_of, pack_config, resolve_region
from core.ground import REASONS, PdfDoc, ground
from core.parse import load_parsed, ocr_pages_of

NOT_FK = {"cited_publication_id"}  # по README это текст ссылки из статьи, а не ключ
LIST_SEP = ";"
CLOSED_VOCAB = {
    "in_scope": {"true", "false"},
    "result_origin": {"primary", "cited"},
    "extraction_status": {"extracted", "present_not_extractable", "absent"},
}


def load_tables(gold_dir: Path) -> dict[str, pd.DataFrame]:
    return {p.stem: pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8")
            for p in sorted(gold_dir.glob("*.csv"))}


def key_column(name: str, df: pd.DataFrame) -> str:
    if name == "publications":
        return "publication_id"
    for c in df.columns:
        if c != "publication_id" and c.endswith("_id"):
            return c
    raise ValueError(f"{name}: не найден ключевой столбец")


def read_checklist(path: Path, set_name: str) -> dict[str, dict]:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 4 and parts[0].startswith(f"{set_name}/"):
            out[Path(parts[0]).stem] = {"pages": int(parts[1]), "bytes": int(parts[2]), "sha256": parts[3]}
    return out


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_CTX_COLS = ("_name", "_label", "_variant", "_model")


def build_context_index(tables: dict[str, pd.DataFrame], keys: dict[str, str]) -> dict:
    """(таблица, publication_id, id) -> подписи строки: поля *_name, *_label, *_variant, *_model."""
    idx = {}
    for name, df in tables.items():
        cols = [c for c in df.columns if c.endswith(_CTX_COLS)]
        for row in df.to_dict("records"):
            idx[(name, row["publication_id"], row[keys[name]])] = [row[c] for c in cols if row[c]]
    return idx


def record_context(row: dict, key2table: dict[str, str], ctx_index: dict) -> list[str]:
    """Контекст записи для выбора ячейки: её метрика + подписи связанных сущностей
    (конфигурация, датасет, прибор, материал...). Не зависит от домена."""
    out = [row[c] for c in row if c.endswith(_CTX_COLS) and row[c]]
    for col, val in row.items():
        target = fk_target(col, key2table) if val and col != "duplicate_of" else None
        if target:
            out += ctx_index.get((target, row["publication_id"], val), [])
    return out


def fk_target(col: str, key2table: dict[str, str]) -> str | None:
    """Ссылка по имени колонки: точное совпадение с ключом или суффикс
    (absorber_material_id -> material_id -> materials)."""
    if col in key2table:
        return key2table[col]
    hits = [k for k in key2table if col.endswith("_" + k)]
    return key2table[max(hits, key=len)] if hits else None


class Problems:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, table, pub, rid, problem, detail=""):
        self.rows.append({"table": table, "publication_id": pub, "id": rid, "problem": problem, "detail": detail})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True, type=Path, help="каталог комплекта участников")
    ap.add_argument("--set", default="dev", help="набор: dev (эталон есть только для dev)")
    ap.add_argument("--domain", required=True, help="solar | rag")
    ap.add_argument("--out", type=Path, help="куда писать (по умолчанию data/gold/<domain>/<set>)")
    ap.add_argument("--no-ground", action="store_true", help="не привязывать цитаты к PDF")
    ap.add_argument("--checker", choices=["nfkc", "alnum"],
                    help="профиль проверяющего скрипта комплекта (по умолчанию из domains/<domain>/pack.json)")
    args = ap.parse_args(argv)

    checker = args.checker or pack_config(args.domain).get("checker", "nfkc")
    pdf_dir = args.pack / args.set
    gold_dir = args.pack / f"{args.set}_gold"
    out = args.out or Path("data/gold") / args.domain / args.set
    out.mkdir(parents=True, exist_ok=True)
    P = Problems()

    tables = load_tables(gold_dir)
    keys = {n: key_column(n, df) for n, df in tables.items()}
    key2table = {k: n for n, k in keys.items() if n != "publications"}

    # --------------------------------------------------- состав PDF
    pdfs = {p.stem: p for p in sorted(pdf_dir.glob("*.pdf"))}
    pubs = tables["publications"]
    pub_ids = list(pubs.publication_id)
    checklist = read_checklist(args.pack / "CHECKLIST.txt", args.set)
    for pid in sorted(set(pdfs) - set(pub_ids)):
        P.add("publications", pid, pid, "pdf_without_gold_row")
    for pid in sorted(set(pub_ids) - set(pdfs)):
        P.add("publications", pid, pid, "gold_row_without_pdf")
    articles = []
    for pid, path in pdfs.items():
        doc = PdfDoc(path)
        no_text = [i for i in range(1, doc.page_count + 1) if doc.page_text(i) is None]
        digest = sha256(path)
        cl = checklist.get(pid)
        if cl and cl["sha256"] != digest:
            P.add("publications", pid, pid, "checksum_mismatch", f"CHECKLIST {cl['sha256'][:12]}… != {digest[:12]}…")
        articles.append({"domain": args.domain, "set": args.set, "publication_id": pid, "pdf": str(path),
                         "sha256": digest, "pages": doc.page_count, "pages_without_text": no_text,
                         "is_scan": len(no_text) == doc.page_count})
        doc.close()
    scans = {a["publication_id"] for a in articles if a["is_scan"]}

    # --------------------------------------------------- ключи и словари
    index: dict[str, set[tuple[str, str]]] = {}
    for name, df in tables.items():
        k = keys[name]
        dup = df[df.duplicated(["publication_id", k], keep=False)] if name != "publications" else \
            df[df.duplicated(["publication_id"], keep=False)]
        for _, r in dup.iterrows():
            P.add(name, r.publication_id, r[k], "duplicate_key")
        index[name] = set(zip(df.publication_id, df[k]))
        for col, vocab in CLOSED_VOCAB.items():
            if col in df.columns:
                for _, r in df[(df[col] != "") & ~df[col].isin(vocab)].iterrows():
                    P.add(name, r.publication_id, r[k], "bad_vocab", f"{col}={r[col]!r}")
        for _, r in df[~df.publication_id.isin(pub_ids)].iterrows():
            P.add(name, r.publication_id, r[k], "unknown_publication")

    # --------------------------------------------------- связи
    all_keys = {(p, i) for n, s in index.items() if n != "publications" for p, i in s}
    for name, df in tables.items():
        k = keys[name]
        for col in df.columns:
            if col in NOT_FK or col == k or col == "publication_id":
                continue
            target = fk_target(col, key2table) or (name if col == "duplicate_of" else None)
            if target is None and col != "record_ids":
                continue
            for _, r in df[df[col] != ""].iterrows():
                for ref in r[col].split(LIST_SEP):  # в Solar measurements.device_id бывает списком
                    ref = ref.strip()
                    ok = (r.publication_id, ref) in (all_keys if col == "record_ids" else index[target])
                    if not ok:
                        P.add(name, r.publication_id, r[k], "unresolved_ref", f"{col}={ref}")
        if "duplicate_of" in df.columns:
            dmap = {(p, i): d for p, i, d in zip(df.publication_id, df[k], df.duplicate_of) if d}
            for (p, i), d in dmap.items():
                if d == i:
                    P.add(name, p, i, "duplicate_self")
                elif (p, d) in dmap:
                    P.add(name, p, i, "duplicate_chain", f"{i}->{d}->{dmap[(p, d)]}")

    excluded = set(pubs[pubs.get("in_scope", pd.Series(dtype=str)) == "false"].publication_id)
    for name, df in tables.items():
        if name == "publications":
            continue
        for pid in excluded & set(df.publication_id):
            P.add(name, pid, "", "rows_for_excluded_publication", f"{(df.publication_id == pid).sum()} rows")

    # --------------------------------------------------- привязка цитат
    ground_stats = []
    grounded: dict[str, list[dict | None]] = {}
    if not args.no_ground:
        docs: dict[str, PdfDoc] = {}
        ctx_index = build_context_index(tables, keys)
        parsed_cache: dict[str, dict | None] = {}
        memo: dict[tuple, dict] = {}
        for name, df in tables.items():
            if not {"source_page", "source_fragment"} <= set(df.columns):
                continue
            k = keys[name]
            res_col: list[dict | None] = []
            for row in df.to_dict("records"):
                pid, frag, page = row["publication_id"], row["source_fragment"], row["source_page"]
                if not frag or not page or pid not in pdfs:
                    res_col.append(None)
                    continue
                kind = kind_of(row)
                if pid not in parsed_cache:
                    parsed_cache[pid] = load_parsed(args.domain, args.set, pid)
                hint, hint_id, tblock = resolve_region(parsed_cache[pid], row, kind)
                ctx = record_context(row, key2table, ctx_index) if kind == "table" else []
                mk = (pid, page, frag, row.get("raw_value", ""), kind, hint_id, tuple(ctx))
                if mk not in memo:
                    if pid not in docs:
                        docs[pid] = PdfDoc(pdfs[pid], ocr_pages_of(parsed_cache[pid]), checker=checker)
                    g = ground(docs[pid], int(float(page)), frag, row.get("raw_value") or None, kind=kind,
                               hint=hint, table=tblock, context=ctx).to_dict()
                    g["region_block_id"] = hint_id
                    memo[mk] = g
                g = memo[mk]
                res_col.append(g)
                ground_stats.append({"table": name, "publication_id": pid, "kind": kind, "scan": pid in scans,
                                     "region": g["region_block_id"] is not None, "value_where": g["value_where"],
                                     "status": g["status"], "mode": g["mode"], "reasons": g["reasons"],
                                     "located": bool(g["rects"]), "value_in_fragment": g["value_in_fragment"]})
                hard = [x for x in g["reasons"] if x in ("fragment_not_found", "wrong_page", "ambiguous_location",
                                                          "value_not_found", "checker_mismatch",
                                                          "table_not_found", "row_not_found", "column_not_found")]
                if hard and pid not in scans:
                    P.add(name, pid, row[k], hard[0],
                          f"p{page} {kind}: {frag[:60]!r}" + (f" found_pages={g['found_pages']}" if g["found_pages"] else ""))
            grounded[name] = res_col
        for d in docs.values():
            d.close()

    # --------------------------------------------------- выгрузка
    for name, df in tables.items():
        k = keys[name]
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for i, row in enumerate(df.to_dict("records")):
                rec = {c: (v if v != "" else None) for c, v in row.items()}
                rec["_key"] = {"domain": args.domain, "set": args.set,
                               "publication_id": row["publication_id"], "id": row[k]}
                if name in grounded and grounded[name][i] is not None:
                    rec["_ground"] = grounded[name][i]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with (out / "articles.json").open("w", encoding="utf-8") as f:
        json.dump(articles, f, ensure_ascii=False, indent=1)
    probs = pd.DataFrame(P.rows, columns=["table", "publication_id", "id", "problem", "detail"])
    probs.to_csv(out / "problems.csv", index=False, encoding="utf-8")
    coverage = coverage_table(tables.get("results"), grounded.get("results"), scans)
    if coverage is not None:
        coverage.to_csv(out / "coverage_by_publication.csv", index=False, encoding="utf-8")
    report = build_report(args, tables, keys, articles, probs, pd.DataFrame(ground_stats), coverage)
    (out / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"\n-> {out}")
    return 0


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


STATUSES = ["verified", "visual_only", "needs_review", "no_source"]


def coverage_table(results: pd.DataFrame | None, grounded: list | None, scans: set) -> pd.DataFrame | None:
    """Статус привязки для КАЖДОЙ ожидаемой записи results (extraction_status=extracted),
    а не только для тех, где фрагмент нашёлся: no_source — у записи нет страницы или цитаты."""
    if results is None:
        return None
    rows = []
    for i, r in enumerate(results.to_dict("records")):
        if r.get("extraction_status", "extracted") not in ("", "extracted"):
            continue
        g = grounded[i] if grounded else None
        kind = "table" if r.get("source_table") else "figure" if r.get("source_figure") else "text"
        rows.append({"publication_id": r["publication_id"], "kind": kind, "scan": r["publication_id"] in scans,
                     "status": g["status"] if g else "no_source"})
    df = pd.DataFrame(rows)
    if df.empty:
        return None
    by_pub = (df.groupby(["publication_id", "status"]).size().unstack(fill_value=0)
              .reindex(columns=STATUSES, fill_value=0))
    by_pub["expected"] = by_pub.sum(axis=1)
    by_pub = by_pub.reset_index()
    by_pub.attrs["rows"] = df
    return by_pub


def _coverage_section(cov: pd.DataFrame) -> list[str]:
    df = cov.attrs["rows"]
    n = len(df)
    L = ["", "## Полнота подтверждения по всем ожидаемым записям", "",
         "Знаменатель — все записи results эталона со статусом `extracted`, включая те, где цитата не нашлась. "
         "Доля `verified` среди найденных не показывает пропущенные значения, поэтому смотреть нужно сюда.", "",
         "| Срез | Ожидается | verified | visual_only | needs_review | нет источника |", "|---|---|---|---|---|---|"]

    def line(name, d):
        c = d.status.value_counts()
        m = max(1, len(d))
        L.append(f"| {name} | {len(d)} | " + " | ".join(f"{c.get(s, 0)} ({c.get(s, 0) / m:.1%})" for s in STATUSES) + " |")

    line("**Все**", df)
    for k in ("text", "table", "figure"):
        if (df.kind == k).any():
            line(k, df[df.kind == k])
    if df.scan.any():
        line("текстовые PDF", df[~df.scan])
        line("сканы", df[df.scan])
    vis = cov.assign(share=cov.visual_only / cov.expected.clip(lower=1)).sort_values("visual_only", ascending=False)
    top = vis[vis.visual_only > 0].head(5)
    L += ["", f"`visual_only` (значения с графиков) — {int(cov.visual_only.sum())} из {n} "
              f"({cov.visual_only.sum() / max(1, n):.1%}). Больше всего: "
          + (", ".join(f"{r.publication_id} {int(r.visual_only)} ({r.share:.0%})" for r in top.itertuples()) or "нет")
          + ". По статьям — `coverage_by_publication.csv`."]
    return L


def build_report(args, tables, keys, articles, probs: pd.DataFrame, gs: pd.DataFrame,
                 coverage: pd.DataFrame | None = None) -> str:
    L = [f"# Импорт эталона: {args.domain} / {args.set}", ""]
    L += ["## Таблицы", "", "| Таблица | Ключ | Строк | Статей |", "|---|---|---|---|"]
    for n, df in tables.items():
        L.append(f"| {n} | `{keys[n]}` | {len(df)} | {df.publication_id.nunique()} |")
    scans = [a["publication_id"] for a in articles if a["is_scan"]]
    partial = [f"{a['publication_id']} ({len(a['pages_without_text'])})" for a in articles
               if a["pages_without_text"] and not a["is_scan"]]
    L += ["", f"PDF: {len(articles)}. Сканы без текстового слоя: {', '.join(scans) or 'нет'}."]
    if partial:
        L.append(f"Отдельные страницы без текста: {', '.join(partial)}.")

    if len(gs):
        L += ["", "## Привязка цитат эталона к PDF", "",
              "Строка считается привязанной, если фрагмент найден на заявленной странице и получены координаты. "
              "`verified` — число найдено в указанном месте, место однозначно, чекер засчитает цитату. "
              "`visual_only` — найдено только место (рисунок), значение с графика автоматически не подтверждается.", ""]
        g = gs.assign(verified=gs.status == "verified", visual=gs.status == "visual_only")
        t = g.groupby(["scan", "kind"]).agg(rows=("status", "size"), located=("located", "mean"),
                                           verified=("verified", "mean"), visual=("visual", "mean")).reset_index()
        L += ["| Скан | Источник | Строк | Найдено место | verified | visual_only |", "|---|---|---|---|---|---|"]
        for _, r in t.iterrows():
            L.append(f"| {'да' if r.scan else 'нет'} | {r.kind} | {r.rows} | {_pct(r.located)} | "
                     f"{_pct(r.verified)} | {_pct(r.visual)} |")
        w = g[~g.scan].groupby("kind").agg(region=("region", "mean"))
        vw = g[~g.scan].groupby(["kind", "value_where"], dropna=False).size().unstack(fill_value=0)
        L += ["", "Найдена область таблицы или рисунка из разбора: " +
              ", ".join(f"{k} {_pct(v)}" for k, v in w.region.items()) + ".", "",
              "Где найдено число (текстовые PDF): fragment — во фрагменте, block — в области таблицы, "
              "page — только на странице:", "", vw.to_markdown() if hasattr(vw, "to_markdown") else vw.to_string()]
        rc = Counter(x for rs in gs.reasons for x in rs)
        if rc:
            L += ["", "Причины `needs_review` (по строкам):", ""]
            L += [f"- `{k}` — {REASONS.get(k, '')}: {v}" for k, v in rc.most_common()]

    if coverage is not None:
        L += _coverage_section(coverage)

    L += ["", "## Несопоставленные и неоднозначные строки", ""]
    if probs.empty:
        L.append("Нет.")
    else:
        L += ["| Проблема | Строк | Статьи |", "|---|---|---|"]
        for p, grp in probs.groupby("problem"):
            L.append(f"| `{p}` | {len(grp)} | {', '.join(sorted(grp.publication_id.unique()))[:120]} |")
        L += ["", "Полный список — `problems.csv`. Сканы в нём не перечислены по строкам: "
                  "их цитаты проверяются через OCR или по изображению страницы."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
