"""Пакетная привязка записей к PDF — точка подключения для конвейера.

Вход: JSONL, одна запись — одно значение (как строка results.csv) с полями
    publication_id, source_page, source_fragment, raw_value,
    необязательно: source_block_ids (ID блока или ячейки из разбора, через ; или списком),
    source_table, source_figure, context (список подписей: метрика, датасет, прибор...).
Выход: те же записи + `_ground` (результат core.ground) и, если фрагмента не было
или он не засчитывается чекером, `_suggested` (дословная цитата из core.quote).

    python -m core.batch records.jsonl out.jsonl --domain solar --set test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .filehash import sha256_file
from .ground import PdfDoc, ground, parse_locator
from .parse import find_block, find_labeled, load_parsed, ocr_pages_of
from .pdftext import Rect
from .quote import suggest_fragment


def pack_config(domain: str, root: Path = Path("domains")) -> dict:
    """Настройки комплекта (профиль проверяющего скрипта и т. п.) из domains/<domain>/pack.json."""
    p = root / domain / "pack.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"checker": "nfkc"}


def kind_of(rec: dict) -> str:
    if rec.get("source_table"):
        return "table"
    if rec.get("source_figure"):
        return "figure"
    return "text"


def _block_ids(rec: dict) -> list[str]:
    v = rec.get("source_block_ids") or []
    return [x.strip() for x in (v.split(";") if isinstance(v, str) else v) if x and x.strip()]


def resolve_region(parsed: dict | None, rec: dict, kind: str) -> tuple[Rect | None, str | None, dict | None]:
    """Область для привязки: (bbox, id блока, блок таблицы с ячейками или None).
    Порядок: явный source_block_ids (блок или ячейка) -> метка таблицы/рисунка на странице."""
    if not parsed:
        return None, None, None
    page = int(float(rec["source_page"]))
    for bid in _block_ids(rec):
        b = find_block(parsed, bid)
        if b and b.get("bbox") and b["page"] == page:
            table = find_block(parsed, b["table_id"]) if b.get("kind") == "table_cell" else \
                b if b.get("cells") else None
            return Rect(page, *b["bbox"]), bid, table
    label = rec.get("source_table") if kind == "table" else rec.get("source_figure") if kind == "figure" else None
    spec = parse_locator(rec.get("source_fragment") or "")
    labels = [x.strip() for x in (label or "").split(";") if x.strip()]
    if spec and spec["table"] not in labels:
        labels.append(spec["table"])
    letter = "f" if kind == "figure" and not spec else "t"
    for lab in labels:
        b = find_labeled(parsed, page, lab, letter)
        if b:
            return Rect(page, *b["bbox"]), b["block_id"], b if letter == "t" else None
    return None, None, None


_OCR_ENGINES = {"ocr", "tesseract", "tesseract_text"}


def source_payload(ground: dict, rec: dict) -> dict:
    """Источник записи в формате core.contracts.Source (ядро, SQLite sources.payload, UI)
    плюс поля роли 2, без которых нельзя отличить точную подсветку от приблизительной.

    Поля Source: page, fragment, block_id, bboxes, section, table, figure, method, status, detail.
    Расширение: checker_ok, engine, bbox_source, bbox_precision, bbox_exact, value_bboxes, region,
    reasons, fragment_source. Схема — docs/schemas/source_payload.schema.json."""
    g = ground or {}
    page = g.get("page") or (int(float(rec["source_page"])) if rec.get("source_page") else None)
    rects = [rect for rect in g.get("rects") or [] if rect.get("page", page) == page]
    value_rects = [rect for rect in g.get("value_rects") or [] if rect.get("page", page) == page]
    region = g.get("region")
    status = g.get("status") or "needs_review"
    engine = g.get("engine") or None
    method = ("visual" if status == "visual_only" or g.get("mode") == "visual" else
              "ocr" if engine in _OCR_ENGINES or g.get("mode") == "ocr" else "native")
    precision = g.get("bbox_precision") if rects else None
    block_ids = _block_ids(rec)
    box = lambda r: [r["x0"], r["y0"], r["x1"], r["y1"]]
    return {
        "page": page,
        # только проверенный ground текст; source_fragment записи (например, от LLM) сюда не подставляется
        "fragment": g.get("fragment") or None,
        "block_id": g.get("block_id") or g.get("region_block_id") or (block_ids[0] if block_ids else None),
        "bboxes": [box(r) for r in rects],
        "section": rec.get("source_section") or None,
        "table": rec.get("source_table") or None,
        "figure": rec.get("source_figure") or None,
        "method": method,
        "status": status,
        "detail": "; ".join(g.get("reasons") or []) or None,
        "field_name": rec.get("field_name") or None,
        # расширение роли 2
        "checker_ok": g.get("checker_ok"),
        "rapidocr_found": g.get("rapidocr_found"),
        "tesseract_found": g.get("tesseract_found"),
        "engine": engine,
        "bbox_source": g.get("bbox_source") if rects else None,
        "bbox_precision": precision,
        "bbox_exact": bool(rects) and precision not in (None, "approximate"),
        "value_bboxes": [box(r) for r in value_rects],
        "region": box(region) if region and region.get("page", page) == page else None,
        "reasons": list(g.get("reasons") or []),
        "fragment_source": g.get("fragment_source") or "record",
    }


class Grounder:
    """Привязка записей одного набора с кэшем PDF и разборов."""

    def __init__(self, domain: str, set_name: str, packs: Path = Path("data/packs"),
                 parsed_root: Path = Path("data/parsed"), checker: str | None = None,
                 pdf_dir: Path | None = None):
        self.domain, self.set_name = domain, set_name
        self.pdf_dir = Path(pdf_dir) if pdf_dir else packs / domain / set_name  # явный каталог PDF важнее
        self.parsed_root = parsed_root
        self.checker = checker or pack_config(domain).get("checker", "nfkc")
        self._docs: dict[str, PdfDoc] = {}
        self._parsed: dict[str, dict | None] = {}

    def parsed(self, pid: str) -> dict | None:
        if pid not in self._parsed:
            parsed = load_parsed(self.domain, self.set_name, pid, self.parsed_root)
            pdf = self.pdf_dir / f"{pid}.pdf"
            if parsed is not None and (not parsed.get("sha256") or not pdf.is_file()
                                       or parsed["sha256"] != sha256_file(pdf)):
                parsed = None
            self._parsed[pid] = parsed
        return self._parsed[pid]

    def doc(self, pid: str) -> PdfDoc:
        if pid not in self._docs:
            self._docs[pid] = PdfDoc(self.pdf_dir / f"{pid}.pdf", ocr_pages_of(self.parsed(pid)), checker=self.checker)
        return self._docs[pid]

    def ground_record(self, rec: dict, suggest: bool = True) -> dict:
        out = dict(rec)
        pid, page, raw = rec["publication_id"], rec.get("source_page"), rec.get("raw_value") or None
        if not page:
            out["_ground"] = {"status": "needs_review", "reasons": ["no_page"]}
            return out
        kind = kind_of(rec)
        hint, region_id, table = resolve_region(self.parsed(pid), rec, kind)
        frag = rec.get("source_fragment") or ""
        doc, p = self.doc(pid), int(float(page))
        if frag:
            g = ground(doc, p, frag, raw, kind=kind, hint=hint, table=table, context=rec.get("context"))
            # fragment — ровно тот текст, который проверял ground (для рисунка — его подпись);
            # выгружать можно только его и только при подтверждении чекером
            out["_ground"] = {**g.to_dict(), "region_block_id": region_id, "fragment": frag}
        else:
            out["_ground"] = {"status": "needs_review", "reasons": ["fragment_empty"], "region_block_id": region_id}
        g = out["_ground"]
        if suggest and raw and kind != "figure" and (not frag or g.get("checker_ok") is False):
            cell_hint = Rect(**g["value_rects"][0]) if g.get("value_where") == "cell" and g.get("value_rects") else hint
            s = suggest_fragment(doc, p, raw, hint=cell_hint)
            out["_suggested"] = s
            if not frag and s["status"] == "ok":
                # цитаты не было: привязываем по подобранной, исходная запись сохраняется как есть
                g2 = ground(doc, p, s["fragment"], raw, kind="text", hint=cell_hint)
                out["_ground"] = {**g2.to_dict(), "region_block_id": region_id, "fragment_source": "suggested",
                                  "fragment": s["fragment"]}
        return out

    def close(self) -> None:
        for d in self._docs.values():
            d.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inp", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--set", dest="set_name", required=True)
    ap.add_argument("--checker", choices=["nfkc", "alnum"], help="по умолчанию из domains/<domain>/pack.json")
    ap.add_argument("--no-suggest", action="store_true")
    args = ap.parse_args(argv)
    gr = Grounder(args.domain, args.set_name, checker=args.checker)
    from collections import Counter

    st: Counter = Counter()
    with args.inp.open(encoding="utf-8") as fi, args.out.open("w", encoding="utf-8") as fo:
        for line in fi:
            if not line.strip():
                continue
            rec = gr.ground_record(json.loads(line), suggest=not args.no_suggest)
            st[rec["_ground"].get("status")] += 1
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
    gr.close()
    n = sum(st.values())
    print(f"записей {n}: " + ", ".join(f"{k} {v} ({v / max(1, n):.1%})" for k, v in st.most_common())
          + f" -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
