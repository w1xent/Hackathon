"""DOI и библиографические данные публикации.

`publication_id` — имя PDF без расширения (так требует формат сдачи), поэтому
DOI здесь не ключ, а поле публикации. Порядок источников DOI:
XMP-метаданные PDF -> метаданные -> текст первых страниц (для сканов — OCR
из кэша разбора). Crossref используется только с флагом online, когда
организаторы разрешили внешние запросы; ответы кэшируются.

    python -m core.bibliography data/packs/rag/dev --gold data/packs/rag/dev_gold/publications.csv
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

import pymupdf

from .textnorm import nfkc

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>{}|\\^`\[\]]+)", re.I)
_TRAIL = ".,;:)]}'\""
_JUNK_TITLES = re.compile(r"^(microsoft word|untitled|arxiv|doi|paper|\s*$)", re.I)
USER_AGENT = "viniti-hackathon/0.1 (research prototype)"
MAX_YEAR = datetime.date.today().year


def clean_doi(s: str) -> str:
    s = nfkc(s).strip().rstrip(_TRAIL)
    s = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", s, flags=re.I)
    return s


def find_dois(text: str) -> list[str]:
    # DOI, разорванный переносом строки, склеиваем: "10.18653/v1/2025.emnlp-\nindustry.53"
    text = re.sub(r"(10\.\d{4,9}/\S+)-\s*\n\s*(\S)", r"\1-\2", nfkc(text))
    return [clean_doi(m) for m in DOI_RE.findall(text)]


def _title_from_layout(page) -> str | None:
    """Самая крупная по кеглю строка в верхней половине первой страницы."""
    lines = []
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if spans and ln["bbox"][1] < page.rect.height * 0.5:
                lines.append((round(max(s["size"] for s in spans), 1), ln["bbox"][1], "".join(s["text"] for s in spans)))
    if not lines:
        return None
    top = max(s for s, _, _ in lines)
    parts = [t.strip() for s, _, t in sorted(lines, key=lambda x: x[1]) if s == top]
    title = " ".join(parts)
    return title if len(title) > 10 else None


def extract(pdf: Path, parsed: dict | None = None, pages: int = 2) -> dict:
    doc = pymupdf.open(pdf)
    out: dict = {"publication_id": pdf.stem, "doi": None, "doi_source": None,
                 "title": None, "title_source": None, "year": None, "year_source": None,
                 "doi_candidates": []}
    xmp = doc.get_xml_metadata() or ""
    meta = doc.metadata or {}
    sources = [("xmp", " ".join(re.findall(r"(?:doi|identifier)[^>]*>([^<]+)<", xmp, re.I))),
               ("metadata", " ".join(str(v) for v in meta.values() if v))]
    text = "\n".join(doc[i].get_text() for i in range(min(pages, doc.page_count)))
    if not text.strip() and parsed:  # скан: берём OCR-текст из кэша разбора
        text = "\n".join(b["text"] for b in parsed["blocks"] if b["page"] <= pages)
        sources.append(("ocr", text))
    else:
        sources.append(("text", text))
    for src, s in sources:
        for d in find_dois(s):
            if d not in out["doi_candidates"]:
                out["doi_candidates"].append(d)
            if out["doi"] is None:
                out["doi"], out["doi_source"] = d, src

    t = (meta.get("title") or "").strip()
    if t and not _JUNK_TITLES.match(t) and len(t) > 10:
        out["title"], out["title_source"] = t, "metadata"
    elif doc.page_count and (lt := _title_from_layout(doc[0])):
        out["title"], out["title_source"] = lt, "layout"
    elif parsed:
        hs = [b["text"] for b in parsed["blocks"] if b["page"] == 1 and b["kind"] in ("title", "section_header")]
        if hs:
            out["title"], out["title_source"] = hs[0], "docling"

    # год: максимальный год на первой странице (колонтитул площадки, копирайт);
    # ссылки на литературу дают более ранние годы. Эвристика, источник помечаем.
    first = doc[0].get_text() if doc.page_count else ""
    if not first.strip() and parsed:
        first = "\n".join(b["text"] for b in parsed["blocks"] if b["page"] == 1)
    years = [int(y) for y in re.findall(r"\b(199\d|20[0-3]\d)\b", first) if int(y) <= MAX_YEAR]
    if years:
        out["year"], out["year_source"] = max(years), "page1_max"
    doc.close()
    return out


def crossref(doi: str, cache_dir: Path = Path("data/cache/crossref"), timeout: float = 10.0) -> dict | None:
    """Метаданные Crossref (только при разрешённом доступе к внешним API)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp = cache_dir / (urllib.parse.quote(doi, safe="") + ".json")
    if cp.exists():
        return json.loads(cp.read_text(encoding="utf-8"))
    req = urllib.request.Request("https://api.crossref.org/works/" + urllib.parse.quote(doi),
                                 headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            msg = json.load(r)["message"]
    except Exception:
        return None
    rec = {"doi": msg.get("DOI"), "title": (msg.get("title") or [None])[0],
           "year": ((msg.get("issued") or {}).get("date-parts") or [[None]])[0][0],
           "authors": "; ".join(" ".join(filter(None, [a.get("given"), a.get("family")]))
                                for a in msg.get("author", []))}
    cp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    return rec


def crossref_by_title(title: str, min_score: float = 95.0, timeout: float = 10.0) -> dict | None:
    """Поиск DOI по названию (DOI статьи в PDF обычно не напечатан). Только online."""
    from rapidfuzz import fuzz

    q = urllib.parse.urlencode({"query.bibliographic": title, "rows": 3})
    req = urllib.request.Request(f"https://api.crossref.org/works?{q}", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            items = json.load(r)["message"]["items"]
    except Exception:
        return None
    for it in items:
        t = (it.get("title") or [""])[0]
        if fuzz.token_set_ratio(t.lower(), title.lower()) >= min_score:
            return {"doi": it.get("DOI"), "title": t, "score": fuzz.token_set_ratio(t.lower(), title.lower())}
    return None


def main(argv=None) -> int:
    import pandas as pd
    from rapidfuzz import fuzz

    from .parse import load_parsed

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf_dir", type=Path)
    ap.add_argument("--domain", default="rag")
    ap.add_argument("--set", dest="set_name", default="dev")
    ap.add_argument("--gold", type=Path, help="publications.csv эталона для сверки")
    ap.add_argument("--online", action="store_true", help="дополнять из Crossref")
    args = ap.parse_args(argv)

    rows = []
    for pdf in sorted(args.pdf_dir.glob("*.pdf")):
        r = extract(pdf, load_parsed(args.domain, args.set_name, pdf.stem))
        if args.online and not r["doi"] and r["title"] and (hit := crossref_by_title(r["title"])):
            r["doi"], r["doi_source"] = hit["doi"], "crossref_title"
        if args.online and r["doi"] and (cr := crossref(r["doi"])):
            r["crossref"] = cr
        rows.append(r)
    df = pd.DataFrame(rows)
    if args.gold:
        g = pd.read_csv(args.gold, dtype=str, keep_default_na=False).set_index("publication_id")
        df["gold_doi"] = df.publication_id.map(g["DOI"])
        df["doi_ok"] = df.apply(lambda r: (r.doi or "").lower() == (r.gold_doi or "").lower(), axis=1)
        df["title_score"] = df.apply(lambda r: fuzz.token_set_ratio(r.title or "", g.loc[r.publication_id, "title"]), axis=1)
        df["year"] = df.year.astype("Int64")
        df["year_ok"] = df.apply(lambda r: str(r.year) == g.loc[r.publication_id, "year"], axis=1)
        print(df[["publication_id", "doi", "doi_source", "gold_doi", "doi_ok", "title_score", "year", "year_ok"]]
              .to_string(index=False))
        print(f"\nDOI совпал: {df.doi_ok.sum()}/{len(df)} (пустой DOI в эталоне и у нас считается совпадением); "
              f"заголовок ≥90: {(df.title_score >= 90).sum()}/{len(df)}; год: {df.year_ok.sum()}/{len(df)}")
    else:
        print(df[["publication_id", "doi", "doi_source", "title", "year"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
