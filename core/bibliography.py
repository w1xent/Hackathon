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
import unicodedata
import urllib.request
from pathlib import Path

import pymupdf

from .textnorm import nfkc

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>{}|\\^`\[\]]+)", re.I)
_TRAIL = ".,;:)]}'\""
_JUNK_TITLES = re.compile(r"^(microsoft word|untitled|arxiv|doi|paper|\s*$)", re.I)

_BANNER = re.compile(r"(research|original|review|short|full)\s+(article|paper|communication)|"
                     r"\|\s*[A-Z]+\s+\d{1,2}\s+\d{4}|^\s*(abstract|introduction|keywords?)\s*$|open access", re.I)

def junk_title(t: str) -> bool:
    """Служебный заголовок из метаданных PDF: «cm4c02530 1..10», «fenrg-2021-692059 1..7»,
    «degruyter_htmp_htmp-2021-0047 439..445 ++», слитный текст без пробелов («PathTowardHigh-Eﬃciency…»)."""
    t = (t or "").strip()
    return (not t or len(t) <= 10 or bool(_JUNK_TITLES.match(t)) or bool(re.search(r"\d+\s*\.\.\s*\d+", t))
            or bool(re.fullmatch(r"[\w.\-]*\d[\w.\-]*", t)) or (len(t) > 25 and t.count(" ") < len(t) / 20))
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


def _join_spans(spans) -> str:
    """Текст строки из фрагментов: пробел, если между фрагментами есть зазор, а пробела нет
    (иначе «Domain-SpecificRetrieval-AugmentedGeneration»)."""
    out = ""
    for prev, cur in zip([None, *spans], spans):
        gap = prev is not None and cur["bbox"][0] - prev["bbox"][2] > 0.15 * max(cur.get("size") or 0, 1)
        if gap and out and not out.endswith(" ") and not cur["text"].startswith(" "):
            out += " "
        out += cur["text"]
    return re.sub(r"\s+", " ", out).strip()


def _title_from_layout(page) -> str | None:
    """Самая крупная по кеглю строка в верхней половине первой страницы."""
    lines = []
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if spans and ln["bbox"][1] < page.rect.height * 0.5:
                lines.append((round(max(s["size"] for s in spans), 1), ln["bbox"][1], _join_spans(spans)))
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
    scan = bool(doc.page_count) and not doc[0].get_text().strip()
    tess = _tesseract_line_boxes(doc) if scan else []
    if t and not junk_title(t):
        out["title"], out["title_source"] = t, "metadata"
    elif doc.page_count and (lt := _title_from_layout(doc[0])):
        out["title"], out["title_source"] = lt, "layout"
    elif tess and (tt := _title_from_tesseract(tess, doc[0].rect.height)):
        out["title"], out["title_source"] = tt, "tesseract_layout"
    elif parsed:
        # блок «title» Docling раньше заголовков разделов; баннеры «RESEARCH ARTICLE | FEBRUARY 15 2024» — не заголовок
        hs = [b["text"] for kind in ("title", "section_header") for b in parsed["blocks"]
              if b["page"] == 1 and b["kind"] == kind and not _BANNER.search(b["text"] or "") and len(b["text"] or "") > 10]
        if hs:
            out["title"], out["title_source"] = hs[0], "docling"

    first = doc[0].get_text() if doc.page_count else ""
    if not first.strip() and parsed:
        first = "\n".join(b["text"] for b in parsed["blocks"] if b["page"] == 1)
    if tess:  # скан: RapidOCR не читает отметку arXiv на полях, Tesseract — читает
        first = "\n".join(ln["text"] for ln in tess) + "\n" + first
    out["year"], out["year_source"] = publication_year(first, xmp, out["doi"])
    out["authors_list"], out["authors_source"] = authors(doc, xmp, meta, out["title"], parsed)
    domain = (parsed or {}).get("domain")
    out["authors"] = format_authors(out["authors_list"], "surname_initials" if domain == "solar" else "full")
    out["missing_reasons"] = {k: v for k, v in {
        "doi": None if out["doi"] else "doi_not_found_in_metadata_or_text",
        "title": None if out["title"] else "no_title_in_metadata_layout_or_ocr",
        "year": None if out["year"] else ("scan_without_tesseract" if scan and not tess else "no_year_on_page1"),
        "authors": None if out["authors_list"] else ("scan_without_tesseract" if scan and not tess
                                                     else "no_author_lines_under_title"),
    }.items() if v}
    doc.close()
    return out


# ------------------------------------------------------------------ авторы

_AFFIL = re.compile(r"universit|department|institut|school|college|laborator|@|abstract|received|"
                    r"corresponding|e-mail|email|faculty|center|centre|academy|ltd|inc\.|corp|"
                    r"\bresearcher\b|independent|\bcitation\b|cite this|how to cite|"
                    r"original research|research article|review article|open access|\bkeywords?\b", re.I)
_NAME = re.compile(r"^[A-ZÀ-ÖØ-ÞĀ-ſ][\w'’\-.]*(?:\s+[A-ZÀ-ÖØ-ÞĀ-ſa-z][\w'’\-.]*){0,4}$")


# строка аффилиации без слов «University…»: «Deepchecks, Ramat Gan, Israel»
_COUNTRY_TAIL = re.compile(r",\s*(israel|china|usa|u\.s\.a\.|united states|japan|korea|south korea|germany|france|"
                           r"italy|spain|india|uk|united kingdom|canada|australia|switzerland|netherlands|singapore|"
                           r"taiwan|sweden|iran|brazil|russia|poland|belgium|austria|denmark|finland|norway|portugal|"
                           r"greece|turkey|egypt|saudi arabia|mexico|chile|vietnam|thailand|malaysia|indonesia|"
                           r"pakistan|nigeria|south africa|lithuania|czech republic|hungary|ireland)\s*\.?\s*$", re.I)
_AFFIL_MARKS = re.compile(r"\d+(?:\s*,\s*\d+)*")  # номера аффилиаций: «1», «1,2,3»


def _clean_name_line(s: str) -> str:
    """Строка авторов без сносок: номера аффилиаций («Yang1,2,3» -> «Yang»), любые символы Unicode
    (†‡§¶∥∗✉… — категория S и прочая пунктуация, кроме . , ; ' - &), ORCID."""
    s = nfkc(s).translate({0x2010: "-", 0x2011: "-", 0x2012: "-", 0x2013: "-", 0x00A0: " "})
    s = re.sub(r"\(ORCID[^)]*\)", "", s)
    # значок аффилиации после фамилии в OCR («Gerner', Netta», «Zaikman’ Jonatan», «Barak!,») — граница имени
    s = re.sub(r"(?<=[a-z])[’'!¹²³](?=\s|,|$)", ",", s)
    s = _AFFIL_MARKS.sub(" ", s)
    keep = set(".,;'’-&")
    s = "".join(" " if (unicodedata.category(ch)[0] in "SP" and ch not in keep) else ch for ch in s)
    return re.sub(r"\b[a-h](?=[,\s]|$)(?<=\w)", " ", s)  # буквенные сноски «Smith a, b»


def _name_parts(s: str) -> list[str]:
    return [x for x in re.split(r"\s*(?:;|,|\band\b|&)\s*", _clean_name_line(s)) if x.strip(" .")]


def _split_names(s: str) -> list[str]:
    parts = _name_parts(s)
    out = []
    for p in parts:
        p = re.sub(r"\s+", " ", p).strip(" ,.;")
        if p and _NAME.match(p) and 1 <= len(p.split()) <= 5 and not _AFFIL.search(p):
            out.append(p)
    return out


def authors(doc, xmp: str, meta: dict, title: str | None, parsed: dict | None) -> tuple[list[str], str | None]:
    """Полные имена авторов в порядке статьи и источник: xmp > metadata > page1."""
    page1 = _authors_from_page1(doc, title, parsed)
    cre = re.search(r"<dc:creator>(.*?)</dc:creator>", xmp or "", re.S)
    if cre:
        names = [n for li in re.findall(r"<rdf:li[^>]*>([^<]+)</rdf:li>", cre.group(1)) for n in _split_names(li)]
        if len(names) >= 2:
            return _page_order(names, page1), "xmp"
    names = _split_names(meta.get("author") or "")
    if len(names) >= 2:
        return _page_order(names, page1), "metadata"
    if page1:
        return page1, "page1"
    return names, ("metadata" if names else None)


def _page_order(names: list[str], page1: list[str]) -> list[str]:
    """Метаданные PDF дают полные имена, но порядок в них бывает алфавитным; если на первой странице
    те же фамилии, берём порядок страницы (он и есть порядок авторов статьи)."""
    key = lambda n: re.sub(r"\W", "", n.split()[-1].lower()) if n.split() else ""  # noqa: E731
    pos = {}
    for i, n in enumerate(page1):
        pos.setdefault(key(n), i)
    if len(page1) >= 2 and {key(n) for n in names} == set(pos):
        return sorted(names, key=lambda n: pos[key(n)])
    return names


def _authors_from_page1(doc, title: str | None, parsed: dict | None) -> list[str]:
    """Строки сразу под названием до аффилиаций/аннотации, разбитые на имена."""
    if not doc.page_count:
        return []
    lines = []
    for b in doc[0].get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            t = "".join(s["text"] for s in ln["spans"]).strip()
            if t:
                lines.append((ln["bbox"][1], ln["bbox"][0], t))
    if not lines and parsed:  # скан: строки OCR-блоков первой страницы
        lines = [(b["bbox"][1], b["bbox"][0], b["text"]) for b in parsed["blocks"] if b["page"] == 1]
    if not lines:  # скан без кэша разбора: строки Tesseract первой страницы
        lines = _tesseract_lines(doc)
    # имена в одном ряду (несколько колонок авторов) — слева направо, а не по алфавиту
    lines.sort(key=lambda ln: (ln[0], ln[1]))
    rows: list[list] = []
    for ln in lines:
        if rows and abs(ln[0] - rows[-1][0][0]) <= 3:
            rows[-1].append(ln)
        else:
            rows.append([ln])
    lines = [(r[0][0], t) for r in rows for _, _, t in sorted(r, key=lambda ln: ln[1])]
    tkey = re.sub(r"\W+", "", (title or "").lower())
    start = 0
    if tkey:
        # блок названия — подряд идущие строки, входящие в название; повтор слов названия ниже
        # (в аннотации, в подписи) — не продолжение названия
        first = None
        for i, (_, t) in enumerate(lines[:40]):
            k = re.sub(r"\W+", "", t.lower())
            if len(k) > 8 and k in tkey:
                if first is None:
                    first = i
                elif i != start:
                    break
                start = i + 1
            elif first is not None:
                break
    names: list[str] = []
    carry = ""  # имя, разорванное переносом строки: «… Alex Zaikman’ Jonatan» / «Liberman!, Liron …»
    for _, t in lines[start:start + 8]:
        if _AFFIL.search(t) or _COUNTRY_TAIL.search(t):
            break
        line = (carry + " " + t).strip() if carry else t
        parts = _name_parts(line)
        tail = parts[-1].strip() if parts else ""
        carry = ""
        if parts and len(tail.split()) == 1 and not re.search(r"[,;]\s*$", _clean_name_line(line)):
            carry, line = tail, ", ".join(parts[:-1])
        found = _split_names(line) if line.strip() else []
        if found and len(found) >= len(_name_parts(line)) / 2:
            names += found
        elif names and not carry:
            break
    if carry and names:
        names += _split_names(carry)
    return names if len(names) >= 1 else []


def _tesseract_lines(doc) -> list[tuple[float, str]]:
    """Строки первой страницы скана по словам Tesseract (если установлен)."""
    from . import tesseract
    if not tesseract.available() or not doc.page_count or not doc.name:
        return []
    words = tesseract.page_words(doc.name, 1) or []
    lines: dict[tuple, list[dict]] = {}
    for w in words:
        lines.setdefault(tuple(w["line"]), []).append(w)
    return [(min(x["y0"] for x in ws), min(x["x0"] for x in ws), " ".join(x["text"] for x in sorted(ws, key=lambda x: x["x0"])))
            for ws in lines.values()]


def _tesseract_line_boxes(doc) -> list[dict]:
    """Строки Tesseract первой страницы с рамками (для заголовка и года скана)."""
    from . import tesseract
    if not tesseract.available() or not doc.page_count or not doc.name:
        return []
    lines: dict[tuple, list[dict]] = {}
    for w in tesseract.page_words(doc.name, 1) or []:
        lines.setdefault(tuple(w["line"]), []).append(w)
    out = [{"y0": min(x["y0"] for x in ws), "y1": max(x["y1"] for x in ws), "x0": min(x["x0"] for x in ws),
            "text": " ".join(x["text"] for x in sorted(ws, key=lambda x: x["x0"]))} for ws in lines.values()]
    return sorted(out, key=lambda ln: (ln["y0"], ln["x0"]))


def _title_from_tesseract(lines: list[dict], page_h: float) -> str | None:
    """Заголовок скана: подряд идущие строки с наибольшей высотой букв в верхней части страницы
    (отметка arXiv на полях и колонтитулы не учитываются)."""
    top = [ln for ln in lines if ln["y0"] < page_h * 0.45 and len(ln["text"]) > 3
           and not re.search(r"arxiv|\[cs\.|\d{4}\.\d{4,5}", ln["text"], re.I)]
    if not top:
        return None
    hmax = max(ln["y1"] - ln["y0"] for ln in top)
    title, prev = [], None
    for ln in top:
        if not title:
            if ln["y1"] - ln["y0"] >= 0.8 * hmax:
                title.append(ln["text"])
                prev = ln
            continue
        # продолжение заголовка: близко, не строка авторов (запятые, значки) и не одно имя, не аффилиация
        authorish = ln["text"].count(",") >= 1 or _AFFIL.search(ln["text"]) or (
            _NAME.match(re.sub(r"\s+", " ", _clean_name_line(ln["text"])).strip(" ,.;"))
            and not re.search(r"[():\d]", ln["text"]))
        if len(title) < 3 and ln["y0"] - prev["y1"] < 1.5 * hmax and not authorish:
            title.append(ln["text"])
            prev = ln
        else:
            break
    text = " ".join(title).strip()
    return text if len(text) > 10 else None


_SURNAME_PARTICLES = {"van", "von", "der", "den", "de", "del", "della", "da", "di", "du", "dos", "la", "le", "ter"}


def format_authors(names: list[str], style: str = "full") -> str:
    """full: «Yufeng Li; Zaijing Li» (как RAG). surname_initials: «Qiao H.W.; Chen M.» (как Solar)."""
    if style == "surname_initials":
        out = []
        for n in names:
            parts = n.replace(".", ". ").split()
            if len(parts) < 2:
                out.append(n)
                continue
            k = len(parts) - 1  # частицы фамилии: «Elena Del Canale» -> «Del Canale E.»
            while k > 1 and parts[k - 1].lower() in _SURNAME_PARTICLES:
                k -= 1
            last = " ".join(x.capitalize() if x.isupper() and len(x) > 2 else x for x in parts[k:])
            last = "-".join(w[:1].upper() + w[1:] if w.islower() else w for w in last.split("-")) \
                if last.isupper() else last
            init = "".join("-".join(x[0] + "." for x in p.split("-") if x) for p in parts[:k])
            out.append(f"{last} {init}")
        return "; ".join(out)
    return "; ".join(names)


_Y = r"(199\d|20[0-3]\d)"
_NOISE_LINE = re.compile(r"download|accessed|arxiv:|retrieved|printed on|licen[cs]e", re.I)


def publication_year(first_page: str, xmp: str, doi: str | None) -> tuple[int | None, str | None]:
    """Год публикации по убыванию надёжности источника. Каждый источник помечается."""
    ok = lambda y: y is not None and 1990 <= int(y) <= MAX_YEAR
    lines = [l for l in first_page.splitlines() if not _NOISE_LINE.search(l)]
    text = "\n".join(lines)
    # 1) явная дата публикации: «Published: January 6, 2025», «Published 23 March 2024»
    m = re.search(rf"Published(?: online)?:?\s+(?:[\w.,]+\s+){{0,3}}{_Y}\b", text)
    if m and ok(m.group(1)):
        return int(m.group(1)), "published_line"
    # 2) XMP prism:publicationDate / prism:coverDate
    m = re.search(rf"<prism:(?:publicationDate|coverDate)[^>]*>[^<]*?{_Y}", xmp or "")
    if m and ok(m.group(1)):
        return int(m.group(1)), "xmp_publication_date"
    # 3) строка цитирования «Journal 2022, 6, 2100909» / «Research 2024;7:Article»
    m = re.search(rf"[A-Za-z.]\s+{_Y}\s*[,;]\s*\d+\s*[,;:(]", text)
    if m and ok(m.group(1)):
        return int(m.group(1)), "citation_line"
    # 4) год в DOI: 10.18653/2026.findings-…, 10.1016/j.eswa.2026.…
    m = re.search(rf"[/.]{_Y}\.", doi or "")
    if m and ok(m.group(1)):
        return int(m.group(1)), "doi"
    # 4b) отметка arXiv на полях: «2605.14488v1 [cs.AI] 14 May 2026» (у сканов без «arXiv:»)
    m = re.search(rf"\b(\d{{2}})(\d{{2}})\.\d{{4,5}}v\S*\s*\[[\w.\- ]+\]\s*\d{{1,2}}\s+[A-Z][a-z]{{2,}}\s+{_Y}\b",
                  first_page)
    if m and ok(m.group(3)) and int(m.group(3)) == 2000 + int(m.group(1)):
        return int(m.group(3)), "arxiv_stamp"
    m = re.search(rf"\b\d{{1,2}}\s+[A-Z][a-z]{{2,}}\s+{_Y}\s*\[[\w.\- ]+\]\s*(\d{{2}})(\d{{2}})\.\d{{4,5}}v", first_page)
    if m and ok(m.group(1)) and int(m.group(1)) == 2000 + int(m.group(2)):
        return int(m.group(1)), "arxiv_stamp"
    # 5) номер arXiv yymm.nnnnn (дата версии на полях не годится)
    m = re.search(r"arXiv:(\d{2})(\d{2})\.\d{4,5}", first_page)
    if m and ok(2000 + int(m.group(1))):
        return 2000 + int(m.group(1)), "arxiv_id"
    # 6) максимальный год на первой странице без «шумных» строк (колонтитул площадки)
    years = [int(y) for y in re.findall(rf"\b{_Y}\b", text) if ok(y)]
    return (max(years), "page1_max") if years else (None, None)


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
