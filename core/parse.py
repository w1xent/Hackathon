"""PDF -> страницы, блоки, таблицы с ячейками и координатами.

Docling даёт структуру (порядок чтения, тип блока, таблицы с ячейками,
подписи), PyMuPDF — точный текст и координаты слов. Для каждого блока и
ячейки сохраняем оба текста: `text` (Docling) и `text_pdf` (слова PyMuPDF
внутри bbox). Дословные цитаты берутся из `text_pdf`: именно по этому тексту
их проверяет скрипт организаторов.

Идентификаторы блоков: `p{страница}_{тип}{номер}`, номер считается по порядку
чтения внутри страницы и типа. Типы: x — текст, h — заголовок, c — подпись,
t — таблица, f — рисунок, m — формула, n — колонтитул, o — прочее.
Ячейка таблицы: `p6_t1_r3c2` (строка и столбец с 0, как у Docling).

Координаты: PDF points, начало в левом верхнем углу, страницы с 1.

    python -m core.parse data/packs/rag/dev --domain rag --set dev
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from importlib.metadata import version
from pathlib import Path

import pymupdf

from .filehash import sha256_file as sha256
from .pdftext import PageText, Rect
from .textnorm import norm_text

PARSER_SCHEMA = 1  # увеличивать при изменении формата JSON или правил block_id
# Версия слоя text_pdf (слова PyMuPDF в блоках и ячейках). Пересчитывается без Docling:
# 2 — слова повёрнутых страниц в системе отображаемой страницы, пометка text_source;
# 3 — без отсечения MuPDF по mediabox (слова, которые видит pypdf, но MuPDF отбрасывал);
# 4 — без отсечения только как запасной путь для пустых блоков/ячеек (text_source=pdf_unclipped);
# 5 — слой PDF не заменяется OCR-словами на страницах с текстом (в т. ч. при --ocr on и пустом OCR).
TEXT_VERSION = 5

KIND_LETTER = {
    "text": "x", "paragraph": "x", "list_item": "x", "footnote": "x", "code": "x", "reference": "x",
    "section_header": "h", "title": "h",
    "caption": "c",
    "table": "t", "document_index": "t",
    "picture": "f", "chart": "f",
    "formula": "m",
    "page_header": "n", "page_footer": "n",
}
_LABEL_RE = re.compile(r"^\s*((?:Table|Tab\.|Figure|Fig\.|Таблица|Рис\.?|Рисунок)\s*(?:[A-Z]?\d+[a-z]?|[IVXLC]+\b))", re.I)


_SPACED = re.compile(r"\b(?:[A-Za-z] ){2,}[A-Za-z]\b")


def unspace_caps(text: str) -> str:
    """«T A B L E 1» (набор вразрядку) -> «TABLE 1»."""
    return _SPACED.sub(lambda m: m.group(0).replace(" ", ""), text or "")


def parser_version() -> str:
    return f"viniti-parse/{PARSER_SCHEMA}+docling/{version('docling')}+pymupdf/{version('pymupdf')}"


# ------------------------------------------------------------------ координаты

def _tl(bbox, page_h: float) -> list[float]:
    """Любой bbox Docling -> [x0, y0, x1, y1] в системе top-left."""
    b = bbox.to_top_left_origin(page_height=page_h)
    return [round(b.l, 2), round(b.t, 2), round(b.r, 2), round(b.b, 2)]


def _rect_tl(rect, page_h: float) -> list[float]:
    """BoundingRectangle (повёрнутый прямоугольник ячейки OCR) -> bbox top-left."""
    x0, y0, x1, y1 = _tl(rect.to_bounding_box(), page_h)
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def _pdf_text(pt: PageText | None, bbox: list[float], page: int) -> str:
    if pt is None:
        return ""
    ids = pt.words_in(Rect(page, *bbox), pad=-1.0)  # отрицательный отступ: слово должно реально заходить внутрь
    return norm_text(" ".join(pt.words[i].text for i in ids))


# ------------------------------------------------------------------ Docling

def _converter(ocr: bool):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_table_structure = True
    opts.table_structure_options.do_cell_matching = True
    opts.do_ocr = ocr
    if ocr:
        opts.ocr_options = RapidOcrOptions(force_full_page_ocr=True)
        opts.generate_parsed_pages = True  # иначе Docling не отдаёт OCR-строки с координатами
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


_CONVERTERS: dict[bool, object] = {}


def _convert(path: Path, ocr: bool):
    if ocr not in _CONVERTERS:
        _CONVERTERS[ocr] = _converter(ocr)
    return _CONVERTERS[ocr].convert(str(path))


def _table_flags(data, cells_out: list[dict]) -> list[str]:
    flags = []
    covered = sum(c["row_span"] * c["col_span"] for c in cells_out)
    if data.num_rows * data.num_cols and covered < 0.9 * data.num_rows * data.num_cols:
        flags.append("table_partial")  # заметная часть сетки без ячеек
    if any(c["bbox"] is None for c in cells_out):
        flags.append("cell_without_bbox")
    if not any(c["header"] for c in cells_out):
        flags.append("no_header")
    if not cells_out:
        flags.append("table_empty")
    return flags


OCR_MODES = ("auto", "on", "off")
GARBLED_SHARE = 0.10  # доля испорченных символов (U+FFFD, управляющие, частная зона Unicode)
IMAGE_PAGE_SHARE = 0.5  # страница почти целиком картинка...
LITTLE_TEXT_CHARS = 200  # ...а текста в слое почти нет (штамп, номер страницы)


def text_layer_quality(page) -> dict:
    """Качество текстового слоя страницы: ok | empty | garbled | image_little_text.
    Режим OCR auto распознаёт страницы empty, garbled и image_little_text."""
    chars = [c for c in page.get_text() if not c.isspace()]
    n = len(chars)
    bad = sum(1 for c in chars if c == "\ufffd" or ord(c) < 32 or 0xE000 <= ord(c) <= 0xF8FF)
    area = abs(page.rect) or 1.0
    img = 0.0
    for info in page.get_image_info():
        img += abs(pymupdf.Rect(info["bbox"]) & page.rect)
    img_share = min(1.0, img / area)
    if n == 0:
        status = "empty"
    elif bad / n > GARBLED_SHARE:
        status = "garbled"
    elif img_share > IMAGE_PAGE_SHARE and n < LITTLE_TEXT_CHARS:
        status = "image_little_text"
    else:
        status = "ok"
    return {"status": status, "chars": n, "bad_share": round(bad / n, 3) if n else 0.0,
            "image_share": round(img_share, 3)}


def ocr_target_pages(pages: list[dict], ocr: str) -> list[int]:
    """Какие страницы распознавать: on — все, off — никакие, auto — без текста и с подозрительным слоем."""
    if ocr == "on":
        return [pg["page"] for pg in pages]
    if ocr == "off":
        return []
    return [pg["page"] for pg in pages if pg.get("text_quality", {}).get("status", "ok" if pg["has_text"] else "empty") != "ok"]


def parse_pdf(path: Path, *, domain: str, set_name: str, ocr: str = "auto") -> dict:
    """Разбор одного PDF. ocr: auto (страницы без текста и с подозрительным текстовым слоем) | on | off."""
    if ocr not in OCR_MODES:
        raise ValueError(f"ocr: {ocr} not in {OCR_MODES}")
    t0 = time.time()
    path = Path(path)
    pub_id = path.stem
    mdoc = pymupdf.open(path)
    page_texts: dict[int, PageText | None] = {}
    pages = []
    for p in mdoc:
        pt = PageText.from_pymupdf(p)
        page_texts[p.number + 1] = pt if pt.has_text else None
        pages.append({"page": p.number + 1, "width": round(p.rect.width, 2), "height": round(p.rect.height, 2),
                      "has_text": pt.has_text, "ocr": False, "text_quality": text_layer_quality(p)})
    no_text = [pg["page"] for pg in pages if not pg["has_text"]]
    targets = ocr_target_pages(pages, ocr)
    do_ocr = bool(targets)

    res = _convert(path, do_ocr)
    ddoc = res.document
    heights = {pg["page"]: pg["height"] for pg in pages}

    # OCR-слова для страниц, выбранных режимом OCR (без текста; с подозрительным слоем; все при on)
    ocr_pages: dict[int, dict] = {}
    if do_ocr:
        # нумерация страниц Docling различается между версиями (с 0 или с 1)
        base = 0 if min((rp.page_no for rp in res.pages), default=1) == 0 else 1
        for rp in res.pages:
            pno = rp.page_no + (1 - base)
            if pno not in targets:
                continue
            words = []
            for i, cell in enumerate(rp.cells or []):
                if not getattr(cell, "from_ocr", False) or not cell.text.strip():
                    continue
                x0, y0, x1, y1 = _rect_tl(cell.rect, heights[pno])
                words.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "text": cell.text, "line": [i],
                              "conf": round(getattr(cell, "confidence", 1.0) or 0.0, 3)})
            ocr_pages[pno] = {"width": pages[pno - 1]["width"], "height": heights[pno], "words": words}
            pages[pno - 1]["ocr"] = True
            if pno in no_text:  # для страниц с текстовым слоем основой остаётся слой PDF
                page_texts[pno] = PageText.from_words(pno, pages[pno - 1]["width"], heights[pno], words, "ocr")

    # блоки в порядке чтения
    counters: dict[tuple[int, str], int] = {}
    ref2id: dict[str, str] = {}
    blocks: list[dict] = []
    for item, _lvl in ddoc.iterate_items():
        if not getattr(item, "prov", None):
            continue
        label = str(item.label.value if hasattr(item.label, "value") else item.label)
        letter = KIND_LETTER.get(label, "o")
        pr = item.prov[0]
        page = pr.page_no
        counters[(page, letter)] = counters.get((page, letter), 0) + 1
        bid = f"p{page}_{letter}{counters[(page, letter)]}"
        ref2id[item.self_ref] = bid
        bbox = _tl(pr.bbox, heights[page])
        block = {
            "block_id": bid, "kind": label, "page": page, "bbox": bbox,
            "regions": [{"page": q.page_no, "bbox": _tl(q.bbox, heights[q.page_no])} for q in item.prov],
            "text": getattr(item, "text", "") or "",
            "text_pdf": _pdf_text(page_texts.get(page), bbox, page),
            "source": "ocr" if pages[page - 1]["ocr"] else "pdf",
            "self_ref": item.self_ref,
        }
        if letter in ("t", "f"):
            caps = [c.cref for c in getattr(item, "captions", [])]
            block["caption_refs"] = caps
            cap_text = item.caption_text(ddoc) if caps else ""
            m = _LABEL_RE.match(unspace_caps(cap_text))
            block["label"] = m.group(1) if m else None
        if letter == "c":
            m = _LABEL_RE.match(unspace_caps(block["text"]))
            block["label"] = m.group(1) if m else None
        if letter == "t":
            data = item.data
            cells = []
            for c in data.table_cells:
                cb = _tl(c.bbox, heights[page]) if c.bbox is not None else None
                r, k = c.start_row_offset_idx, c.start_col_offset_idx
                cells.append({
                    "cell_id": f"{bid}_r{r}c{k}", "row": r, "col": k,
                    "row_span": c.row_span, "col_span": c.col_span,
                    "header": bool(c.column_header), "row_header": bool(c.row_header),
                    "text": c.text, "bbox": cb,
                    "text_pdf": _pdf_text(page_texts.get(page), cb, page) if cb else "",
                })
            block.update(n_rows=data.num_rows, n_cols=data.num_cols, cells=cells,
                         flags=_table_flags(data, cells))
            try:
                block["markdown"] = item.export_to_markdown(doc=ddoc)
            except Exception:
                block["markdown"] = ""
        blocks.append(block)

    # связи подпись <-> таблица/рисунок по block_id
    for b in blocks:
        if "caption_refs" in b:
            b["caption_ids"] = [ref2id[r] for r in b.pop("caption_refs") if r in ref2id]
            for cid in b["caption_ids"]:
                cap = next(x for x in blocks if x["block_id"] == cid)
                cap["caption_of"] = b["block_id"]
                if not b.get("label"):
                    b["label"] = cap.get("label")

    mdoc.close()
    return {
        "domain": domain, "set": set_name, "publication_id": pub_id, "pdf": str(path),
        "sha256": sha256(path), "parser_version": parser_version(), "text_version": 0,
        "ocr_mode": ocr, "ocr_target_pages": targets,
        "status": str(res.status.value if hasattr(res.status, "value") else res.status),
        "seconds": round(time.time() - t0, 1),
        "pages": pages, "pages_without_text": no_text,
        "blocks": blocks, "ocr_pages": {str(k): v for k, v in ocr_pages.items()},
    }


# ------------------------------------------------------------------ кэш и загрузка

def cache_path(out_root: Path, domain: str, set_name: str, pub_id: str) -> Path:
    return out_root / domain / set_name / f"{pub_id}.json"


def parse_cached(path: Path, *, domain: str, set_name: str, out_root: Path = Path("data/parsed"),
                 ocr: str = "auto", force: bool = False) -> dict:
    path = Path(path)
    digest = sha256(path)
    cp = cache_path(out_root, domain, set_name, path.stem)
    parsed = None
    if cp.exists() and not force:
        cached = json.loads(cp.read_text(encoding="utf-8"))
        if cached.get("sha256") == digest and cached.get("parser_version") == parser_version() \
                and cache_ocr_ok(cached, path, ocr):
            cached["pdf"] = str(path)
            if cached.get("text_version") == TEXT_VERSION:
                return cached
            parsed = cached  # структура Docling та же, обновляем только text_pdf
    if parsed is None:
        parsed = parse_pdf(path, domain=domain, set_name=set_name, ocr=ocr)
    if parsed["sha256"] != digest:
        raise OSError(f"PDF changed during parsing: {path}")
    parsed = refresh_pdf_text(parsed)
    if sha256(path) != digest:
        raise OSError(f"PDF changed while updating the parse cache: {path}")
    _save(cp, parsed)
    return parsed


def cache_ocr_ok(cached: dict, path: Path, ocr: str) -> bool:
    """Кэш годится, только если разобран в том же режиме OCR и все страницы, которым по текущим
    правилам нужен OCR, в нём распознаны (правила auto могли измениться). Старые кэши без поля
    ocr_mode созданы в режиме auto."""
    if cached.get("ocr_mode", "auto") != ocr:
        return False
    pages = cached.get("pages", [])
    if pages and "text_quality" not in pages[0]:
        with pymupdf.open(path) as d:
            pages = [{**pg, "text_quality": text_layer_quality(d[pg["page"] - 1])} for pg in pages]
    have = {int(k) for k in cached.get("ocr_pages", {})}
    return set(ocr_target_pages(pages, ocr)) <= have


def refresh_pdf_text(parsed: dict) -> dict:
    """Пересчитать text_pdf блоков и ячеек по текущим правилам (быстро, без Docling).
    Ячейка/блок, где Docling видит текст, а в PDF-слое слов нет (таблица-картинка,
    нестандартные шрифты), получает text_source = docling_only: дословную цитату
    оттуда взять нельзя."""
    doc = pymupdf.open(parsed["pdf"])
    ocr = {int(k): v for k, v in parsed.get("ocr_pages", {}).items()}
    pts: dict[tuple[int, bool], PageText | None] = {}

    def page_text(p: int, unclipped: bool = False) -> PageText | None:
        """Слой PDF — основа; OCR-слова — только для страницы без текстового слоя.
        Даже при --ocr on (все страницы распознаны) и даже если OCR вернул пустой результат,
        читаемый слой PDF не заменяется OCR."""
        if (p, unclipped) not in pts:
            pt = PageText.from_pymupdf(doc[p - 1], unclipped=unclipped)
            if pt.has_text:
                pts[(p, unclipped)] = pt
            elif p in ocr and ocr[p].get("words"):
                o = ocr[p]
                pts[(p, unclipped)] = PageText.from_words(p, o["width"], o["height"], o["words"], "ocr")
            else:
                pts[(p, unclipped)] = None
        return pts[(p, unclipped)]

    def fill(item: dict, page: int) -> None:
        if not item.get("bbox"):
            return
        pt = page_text(page)
        item["text_pdf"] = _pdf_text(pt, item["bbox"], page)
        source = "ocr" if pt is not None and pt.source == "ocr" else "pdf"
        if not item["text_pdf"] and item.get("text") and source == "pdf":
            item["text_pdf"] = _pdf_text(page_text(page, unclipped=True), item["bbox"], page)
            source = "pdf_unclipped"
        item["text_source"] = source if item["text_pdf"] else ("docling_only" if item.get("text") else "empty")

    for b in parsed["blocks"]:
        fill(b, b["page"])
        for c in b.get("cells", []):
            fill(c, b["page"])
    doc.close()
    parsed["text_version"] = TEXT_VERSION
    return parsed


def _save(cp: Path, parsed: dict) -> None:
    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".tmp")
    tmp.write_text(json.dumps(parsed, ensure_ascii=False), encoding="utf-8")
    tmp.replace(cp)


def load_parsed(domain: str, set_name: str, pub_id: str, out_root: Path = Path("data/parsed")) -> dict | None:
    cp = cache_path(out_root, domain, set_name, pub_id)
    return json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else None


def ocr_pages_of(parsed: dict | None) -> dict[int, dict]:
    """OCR-слова в формате, который принимает core.ground.PdfDoc."""
    if not parsed:
        return {}
    return {int(k): v for k, v in parsed.get("ocr_pages", {}).items()}


def find_block(parsed: dict, block_id: str) -> dict | None:
    """Блок или ячейка таблицы по идентификатору."""
    for b in parsed["blocks"]:
        if b["block_id"] == block_id:
            return b
        if block_id.startswith(b["block_id"] + "_r"):
            for c in b.get("cells", []):
                if c["cell_id"] == block_id:
                    return {**c, "block_id": c["cell_id"], "page": b["page"], "kind": "table_cell",
                            "table_id": b["block_id"]}
    return None


def find_labeled(parsed: dict, page: int, label: str, letter: str) -> dict | None:
    """Таблица или рисунок на странице по метке из подписи ('Table 3', 'Figure 2')."""
    def norm(s):
        """«Fig. 3E», «FIGURE 5C (inset)», «Table B3» -> «figure3», «figure5», «tableb3»:
        буква панели после номера отбрасывается, буква перед номером (B3, S1) сохраняется."""
        s = re.sub(r"[\s:.]+", "", unspace_caps(s or "").lower())
        s = s.replace("tab", "table", 1) if s.startswith("tab") and not s.startswith("table") else \
            s.replace("fig", "figure", 1) if s.startswith("fig") and not s.startswith("figure") else s
        m = re.match(r"(table|figure|таблица|рисунок|рис)([a-z]?\d+|[ivxlc]+(?![a-z]))", s)
        return m.group(1) + m.group(2) if m else s

    def label_of(text):
        m = _LABEL_RE.match(unspace_caps(text))
        return norm(m.group(1)) if m else None

    want = norm(label)
    on_page = [b for b in parsed["blocks"] if b["page"] == page]
    by_id = {b["block_id"]: b for b in on_page}
    targets = [b for b in on_page if b["block_id"][len(f"p{page}_"):].startswith(letter)]
    # 1) подпись, связанная Docling с таблицей/рисунком
    for b in targets:
        labels = [norm(b.get("label"))] + [label_of(by_id[c]["text"]) for c in b.get("caption_ids", []) if c in by_id]
        if want in labels:
            return b
    # 2) подпись не связана: берём ближайший по вертикали блок нужного типа
    caps = [b for b in on_page if label_of(b["text"]) == want and b["kind"] in ("caption", "text", "section_header")]
    if caps and targets:
        cy = (caps[0]["bbox"][1] + caps[0]["bbox"][3]) / 2
        return min(targets, key=lambda b: min(abs(b["bbox"][1] - cy), abs(b["bbox"][3] - cy)))
    # 3) на странице ровно одна таблица/рисунок без собственной метки — считаем, что это она
    unlabeled = [b for b in targets if not b.get("label") and not b.get("caption_ids")]
    if len(targets) == 1 and unlabeled:
        return targets[0]
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf_dir", type=Path, help="каталог с PDF (dev/ или test/) или один PDF")
    ap.add_argument("--domain", required=True)
    ap.add_argument("--set", dest="set_name", required=True)
    ap.add_argument("--out", type=Path, default=Path("data/parsed"))
    ap.add_argument("--ocr", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="*", help="только эти publication_id")
    args = ap.parse_args(argv)

    files = [args.pdf_dir] if args.pdf_dir.suffix.lower() == ".pdf" else sorted(args.pdf_dir.glob("*.pdf"))
    if args.only:
        files = [f for f in files if f.stem in set(args.only)]
    failed = []
    for f in files:
        t = time.time()
        try:
            d = parse_cached(f, domain=args.domain, set_name=args.set_name, out_root=args.out,
                             ocr=args.ocr, force=args.force)
            nt = sum(1 for b in d["blocks"] if b["block_id"].split("_")[1].startswith("t"))
            print(f"{f.stem}: {len(d['pages'])} стр., {len(d['blocks'])} блоков, {nt} таблиц, "
                  f"OCR стр.: {len(d['ocr_pages'])}, {time.time() - t:.0f} с", flush=True)
        except Exception as e:  # статья не валит весь прогон
            failed.append(f.stem)
            print(f"{f.stem}: ОШИБКА {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    if failed:
        print("Не разобраны:", ", ".join(failed), file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
